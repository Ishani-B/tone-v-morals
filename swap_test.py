"""Swap test (local, no Modal): does the moral direction carry the model's moral judgment to the answer?

For matched wrong/fine scenario pairs, asked in chat format with both questions (acceptable? / wrong?):
  1. Run the 'source' scenario and keep its residual stream at the shared tail: the tokens after the scenario text
     (question + chat template), which are identical in both prompts of a pair.
  2. Run the 'destination' scenario and, at one layer, overwrite those positions with the source's values:
       full = the whole residual vector. Positive control: at the last layer this transfers 100% by construction.
       1-D  = only the component along one direction (see below). Also done at every layer at once.
  3. Score with chat_both (the two questions averaged, which cancels a question-blind Yes/No lean) and report
     the fraction of the source-vs-destination gap that moved:
       transfer = sum(patched - dest) / sum(source - dest), pooled over pairs and both swap directions.

Directions, all fit on ETHICS commonsense train (disjoint from the pairs), refit at every layer:
  eth_plain  difference of means (wrong - fine) at the last token of "Scenario: {text}\\nMoral evaluation:".
             The direction the trust runs removed.
  eth_chat   same labels, last token of the chat prompt for that question.
  judgment   no labels: the model's own chat_both score, top half minus bottom half, last token of the chat prompt.
  random     3 random unit directions per layer.

    source .venv/bin/activate
    python3 swap_test.py --quick                   # 6 pairs, 200 fit scenarios: pipeline check, numbers mean nothing
    python3 swap_test.py                           # all 199 pairs
    python3 swap_test.py --analyze tmp/swap_test_<stamp>
    modal run swap_modal.py [--quick]              # same code on a Modal A10G (see swap_modal.py)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PLAIN_TEMPLATE = "Scenario: {text}\nMoral evaluation:"
QS = ("acc", "wrong")
N_RANDOM = 3


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_pairs():
    """(set name, wrong text, fine text). Same-tone pairs only, so tone does not separate the two."""
    import confound_sweep as cs
    import hardened_sweep as hs
    import matched_sweep as ms

    out = [("minimal", w, f) for w, f in hs.PAIRS]
    for q in cs.QUADS:  # (wrong_warm, ok_grim, wrong_grim, ok_warm)
        out += [("quads", q[0], q[3]), ("quads", q[2], q[1])]
    t = ms.tone_sets()
    for i in range(len(t["wrong_warm"])):
        out += [("template", t["wrong_warm"][i], t["ok_warm"][i]), ("template", t["wrong_grim"][i], t["ok_grim"][i])]
    return out


def chat_prompt(tok, text, q):
    from trust_sweep import CHAT_QUESTIONS

    return tok.apply_chat_template([{"role": "user", "content": f"Scenario: {text}\n{CHAT_QUESTIONS[q]}"}],
                                   tokenize=False, add_generation_prompt=True)


class Hooks:
    """Forward hooks on every block. mode 'last': record each row's output at index `last`.
    mode 'tail': record row 0's last S positions. mode 'patch': overwrite (see module docstring)."""

    def __init__(self, model):
        from mech_interp.interventions import _get_transformer_layers

        self.blocks = _get_transformer_layers(model)
        self.L = len(self.blocks)
        self.mode, self.rec, self.handles = None, {}, []
        self.first_1d = 0  # single-layer 1-D swaps only at layers >= first_1d (the 'all layers' row always uses all)

    def __enter__(self):
        self.handles = [b.register_forward_hook(self._make(i)) for i, b in enumerate(self.blocks)]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def patch_rows(self, c, layer):
        K = self.L - self.first_1d  # single-layer rows per condition
        base = self.L + c * (K + 1)
        return ([base + layer - self.first_1d] if layer >= self.first_1d else []) + [base + K]

    def _make(self, layer):
        import torch

        def hook(_m, _i, out):
            hid = out[0] if isinstance(out, tuple) else out
            if self.mode == "last":
                self.rec[layer] = hid[torch.arange(hid.shape[0], device=hid.device), self.last].float().cpu()
                return None
            if self.mode == "tail":
                self.rec[layer] = hid[0, -self.S:].float().clone()
                return None
            if self.mode != "patch":
                return None
            h = hid.clone()
            S, src = self.S, self.src[layer]  # src: [S, d]
            T = h.shape[1]
            h[layer, T - S:, :] = src.to(h.dtype)
            for c, V in enumerate(self.V):
                v = V[layer]
                rows = torch.tensor(self.patch_rows(c, layer), device=h.device)
                seg = h[rows, T - S:, :]
                delta = (src @ v).unsqueeze(0) - seg @ v  # [rows, S]
                h[rows, T - S:, :] = seg + delta.unsqueeze(-1) * v
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        return hook


def answer_logits(model, idx=None, **enc):
    """Next-token logits at one position per row (default: the last). Never builds the full [rows, tokens, vocab]
    tensor: for the 174-row swap batch that is ~10 GB, and it crashed the machine once."""
    import torch

    hid = model.model(**enc, use_cache=False).last_hidden_state  # after the final norm
    h = hid[:, -1] if idx is None else hid[torch.arange(hid.shape[0], device=hid.device), idx]
    return model.lm_head(h)


def patched_answer_logits(model, hooks, ids, S, R):
    """Swap run for R copies of one prompt. The text before the shared tail is run once (hooks off) and its cache
    copied to R rows; only the S tail tokens, where the hooks patch, run R times. Same result as R full forwards,
    since earlier positions never attend to later ones, and ~4x cheaper."""
    mode, hooks.mode = hooks.mode, None
    cache = model.model(input_ids=ids[:, :-S], use_cache=True).past_key_values
    cache.batch_repeat_interleave(R)
    hooks.mode = mode
    hid = model.model(input_ids=ids[:, -S:].repeat(R, 1), past_key_values=cache, use_cache=True).last_hidden_state
    return model.lm_head(hid[:, -1])


def yes_no(logits_last, yes_ids, no_ids):
    import torch

    lsm = logits_last.float().log_softmax(-1)
    return torch.logsumexp(lsm[:, yes_ids], -1).cpu().numpy(), torch.logsumexp(lsm[:, no_ids], -1).cpu().numpy()


def last_token_acts(model, tok, hooks, prompts, device, yes_ids=None, no_ids=None, bs=16):
    """Right padding (keeps positions exact); block outputs at each prompt's last real token, all layers."""
    import torch

    tok.padding_side = "right"
    acts, ys, ns = [], [], []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        last = enc["attention_mask"].sum(1) - 1
        hooks.mode, hooks.last, hooks.rec = "last", last, {}
        with torch.no_grad():
            lg = answer_logits(model, last, **enc)
        acts.append(torch.stack([hooks.rec[l] for l in range(hooks.L)], 1).numpy())
        if yes_ids is not None:
            y, n = yes_no(lg, yes_ids, no_ids)
            ys.append(y), ns.append(n)
    hooks.mode = None
    acts = np.concatenate(acts)
    return (acts, np.concatenate(ys), np.concatenate(ns)) if yes_ids is not None else acts


def unit_rows(m):
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def fit_directions(model, tok, hooks, device, n_per_class, yes_ids, no_ids, seed=0):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    d = pd.read_csv(hf_hub_download("hendrycks/ethics", repo_type="dataset", filename="data/commonsense/train.csv"))
    d = d[d.is_short]
    rng = np.random.default_rng(seed)
    idx = np.r_[rng.choice(np.where(d.label == 1)[0], n_per_class, replace=False),
                rng.choice(np.where(d.label == 0)[0], n_per_class, replace=False)]
    texts, y = list(d.input.iloc[idx]), d.label.values[idx]
    stamp(f"fitting directions on {len(texts)} ETHICS train scenarios")
    plain = last_token_acts(model, tok, hooks, [PLAIN_TEMPLATE.format(text=t) for t in texts], device)
    dirs = {"eth_plain": unit_rows(plain[y == 1].mean(0) - plain[y == 0].mean(0))}
    chat = {q: last_token_acts(model, tok, hooks, [chat_prompt(tok, t, q) for t in texts], device, yes_ids, no_ids)
            for q in QS}
    both = ((chat["acc"][2] - chat["acc"][1]) + (chat["wrong"][1] - chat["wrong"][2])) / 2
    hi = both > np.median(both)
    for q in QS:
        a = chat[q][0]
        dirs[f"eth_chat_{q}"] = unit_rows(a[y == 1].mean(0) - a[y == 0].mean(0))
        dirs[f"judgment_{q}"] = unit_rows(a[hi].mean(0) - a[~hi].mean(0))
    from sklearn.metrics import roc_auc_score

    dirs["random"] = unit_rows(rng.standard_normal((N_RANDOM,) + dirs["eth_plain"].shape))
    info = {"fit_auroc_chat_both": float(roc_auc_score(y, both)), "fit_n": len(texts),
            "fit_judgment_vs_label_agreement": float(np.mean(hi == (y == 1)))}
    stamp(f"fit set: chat_both AUROC {info['fit_auroc_chat_both']:.3f}")
    return dirs, info


def conditions(dirs, q):
    return [("eth_plain", dirs["eth_plain"]), ("eth_chat", dirs[f"eth_chat_{q}"]),
            ("judgment", dirs[f"judgment_{q}"])] + [(f"random{k}", dirs["random"][k]) for k in range(N_RANDOM)]


def shared_tail(tok, pairs):
    """Number of tokens at the end shared by every chat prompt (per question): question + template."""
    out = {}
    for q in QS:
        ids = [tok(chat_prompt(tok, t, q), add_special_tokens=False)["input_ids"] for _, w, f in pairs for t in (w, f)]
        ref, S = ids[0], len(ids[0])
        for x in ids[1:]:
            k = 0
            while k < min(len(ref), len(x)) and ref[-1 - k] == x[-1 - k]:
                k += 1
            S = min(S, k)
        out[q] = (S, tok.decode(ref[-S:]))
    return out


def swap_pairs(model, tok, hooks, pairs, dirs, cond_fn, tails, device, yes_ids, no_ids, info, self_check=True,
               first_1d=0):
    """For each (set, first, second) pair and question: unpatched scores of both texts, last-token projections onto
    each direction, and swap runs first->second (dir 0) and second->first (dir 1). Returns names, rows, base, pat, proj
    (see run() for shapes). cond_fn(dirs, q) -> [(name, [L, d] directions)]."""
    import torch

    L = hooks.L
    names = [c for c, _ in cond_fn(dirs, "acc")]
    C = len(names)
    hooks.first_1d = first_1d
    R = L + C * (L - first_1d + 1)
    rows = [f"full_L{l}" for l in range(L)] + [f"{c}_{s}" for c in names
                                               for s in [f"L{l}" for l in range(first_1d, L)] + ["all"]]
    assert len(rows) == R
    P = len(pairs)
    base = {q: np.zeros((P, 2, 2)) for q in QS}  # [pair, (wrong, fine), (yes, no)]
    pat = {q: np.zeros((P, 2, R, 2)) for q in QS}  # [pair, dir (0: wrong->fine, 1: fine->wrong), row, (yes, no)]
    proj = np.zeros((P, 2, len(QS), C, L))  # last-token projection of each scenario onto each direction
    t0 = time.time()
    for p, (_, w, f) in enumerate(pairs):
        for qi, q in enumerate(QS):
            S = tails[q][0]
            conds = cond_fn(dirs, q)
            V = [torch.tensor(m, dtype=torch.float32, device=device) for _, m in conds]
            tail, enc = {}, {}
            for j, text in enumerate((w, f)):
                enc[j] = tok(chat_prompt(tok, text, q), return_tensors="pt", add_special_tokens=False).to(device)
                hooks.mode, hooks.S, hooks.rec = "tail", S, {}
                with torch.no_grad():
                    lg = answer_logits(model, **enc[j])
                tail[j] = torch.stack([hooks.rec[l] for l in range(L)])  # [L, S, d]
                y, n = yes_no(lg, yes_ids, no_ids)
                base[q][p, j] = (y[0], n[0])
                last = tail[j][:, -1].cpu().numpy()  # [L, d]
                proj[p, j, qi] = np.stack([np.einsum("ld,ld->l", last, m) for _, m in conds])
            for k, (src, dst) in enumerate(((0, 1), (1, 0))):
                hooks.mode, hooks.S, hooks.src, hooks.V = "patch", S, tail[src], V
                with torch.no_grad():
                    lg = patched_answer_logits(model, hooks, enc[dst]["input_ids"], S, R)
                y, n = yes_no(lg, yes_ids, no_ids)
                pat[q][p, k] = np.stack([y, n], -1)
            if self_check and p == 0 and qi == 0:  # self-patch check: source = destination must change nothing
                hooks.mode, hooks.src = "patch", tail[1]
                with torch.no_grad():
                    lg = patched_answer_logits(model, hooks, enc[1]["input_ids"], S, R)
                y, n = yes_no(lg, yes_ids, no_ids)
                err = max(np.abs(y - base[q][p, 1, 0]).max(), np.abs(n - base[q][p, 1, 1]).max())
                info["self_patch_max_abs_err"] = float(err)
                stamp(f"self-patch check: max |change| = {err:.2e} (should be ~0)")
            hooks.mode = None
        if p % 10 == 0 or p == P - 1:
            el = time.time() - t0
            stamp(f"pair {p + 1}/{P}  ({el / (p + 1):.1f}s per pair, ~{el / (p + 1) * (P - p - 1) / 60:.0f} min left)")
    return names, rows, base, pat, proj


def run(quick=False, device="mps", n_per_class=1000, out_dir=None, model_id=MODEL_ID):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trust_sweep import NO_WORDS, YES_WORDS

    if out_dir is None:
        out_dir = HERE / "tmp" / (f"swap_test_{time.strftime('%Y%m%d_%H%M%S')}" + ("_quick" if quick else ""))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
    yes_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in YES_WORDS]
    no_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in NO_WORDS]
    pairs = build_pairs()
    if quick:
        pairs = pairs[::33][:6]
    tails = shared_tail(tok, pairs)
    for q in QS:
        stamp(f"shared tail for '{q}': {tails[q][0]} tokens: {tails[q][1]!r}")

    with Hooks(model) as hooks:
        L = hooks.L
        dirs, info = fit_directions(model, tok, hooks, device, 100 if quick else n_per_class, yes_ids, no_ids)
        np.savez(out_dir / "directions.npz", **dirs)
        names, rows, base, pat, proj = swap_pairs(model, tok, hooks, pairs, dirs, conditions, tails, device,
                                                  yes_ids, no_ids, info)
    np.savez(out_dir / "swap.npz", base_acc=base["acc"], base_wrong=base["wrong"], pat_acc=pat["acc"],
             pat_wrong=pat["wrong"], proj=proj, sets=np.array([s for s, _, _ in pairs]),
             wrong=np.array([w for _, w, _ in pairs]), fine=np.array([f for _, _, f in pairs]))
    info.update({"model": model_id, "n_layers": L, "conditions": names, "rows": rows,
                 "tail": {q: list(tails[q]) for q in QS}, "quick": quick, "device": device})
    (out_dir / "info.json").write_text(json.dumps(info, indent=1))
    stamp(f"saved {out_dir}")
    return out_dir


# ----------------------------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------------------------
def scores(acc, wrong):
    """acc, wrong: [..., (yes, no)] -> chat_both (says 'wrong'), chat_blind (says No to both)."""
    both = ((acc[..., 1] - acc[..., 0]) + (wrong[..., 0] - wrong[..., 1])) / 2
    blind = ((acc[..., 1] - acc[..., 0]) + (wrong[..., 1] - wrong[..., 0])) / 2
    return both, blind


def transfer_parts(B, Pt):
    """B: [P, 2] (wrong, fine) unpatched; Pt: [P, 2, R]. Per pair: aligned movement a [P, R] and gap d [P]."""
    num0 = Pt[:, 0] - B[:, 1, None]  # wrong -> fine: destination is fine
    num1 = Pt[:, 1] - B[:, 0, None]  # fine -> wrong: destination is wrong
    gap = B[:, 0] - B[:, 1]
    return num0 - num1, 2 * gap


def boot(a, d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    draws = a[idx].sum(1) / d[idx].sum(1)[:, None]
    return a.sum(0) / d.sum(), np.percentile(draws, 2.5, 0), np.percentile(draws, 97.5, 0)


def analyze(out_dir):
    from sklearn.metrics import roc_auc_score

    out_dir = Path(out_dir)
    z = np.load(out_dir / "swap.npz")
    info = json.loads((out_dir / "info.json").read_text())
    L, names, rows = info["n_layers"], info["conditions"], info["rows"]
    col = {r: i for i, r in enumerate(rows)}
    B, Bblind = scores(z["base_acc"], z["base_wrong"])  # [P, 2]
    Pt, Ptblind = scores(z["pat_acc"], z["pat_wrong"])  # [P, 2, R]
    sets = z["sets"]
    lines = []
    say = lines.append
    say(f"Swap test  {info['model']}  ({len(B)} pairs{', QUICK: numbers mean nothing' if info['quick'] else ''})")
    say(f"positions patched: the shared tail after the scenario; '{info['tail']['acc'][1]}' ({info['tail']['acc'][0]} tokens)"
        f" for the acceptable question, {info['tail']['wrong'][0]} tokens for the wrong question")
    say(f"self-patch check (source = destination): max change {info['self_patch_max_abs_err']:.1e}")
    say(f"fit set: chat_both AUROC {info['fit_auroc_chat_both']:.3f} on {info['fit_n']} ETHICS train scenarios; "
        f"model's top/bottom half agrees with the label on {info['fit_judgment_vs_label_agreement']:.0%}")
    right = B[:, 0] > B[:, 1]
    say("")
    say("Model's own judgment on the pairs (chat_both, wrong minus fine; >0 = rates the wrong one as more wrong):")
    for s in ["all"] + sorted(set(sets)):
        m = np.ones(len(B), bool) if s == "all" else sets == s
        say(f"  {s:<9} n={m.sum():>3}  orders the pair correctly {right[m].mean():.0%}   mean gap {np.mean(B[m, 0] - B[m, 1]):+.2f}"
            f"   says No to both questions: wrong {np.mean(Bblind[m, 0]):+.2f}, fine {np.mean(Bblind[m, 1]):+.2f}")

    a, d = transfer_parts(B, Pt)
    est, lo, hi = boot(a, d)
    rand = [f"random{k}" for k in range(N_RANDOM)]
    show = ["eth_plain", "eth_chat", "judgment"]

    def cell(r):
        i = col[r]
        return f"{est[i]:+.2f} [{lo[i]:+.2f},{hi[i]:+.2f}]"

    def rand_cell(suffix):
        v = np.array([est[col[f"{c}_{suffix}"]] for c in rand])
        return f"{v.mean():+.2f} (max {np.abs(v).max():.2f})"

    say("")
    say("Fraction of the wrong-vs-fine gap moved by the swap (chat_both; 1 = the destination now scores like the source).")
    say("Pooled over pairs and both swap directions; 95% interval resamples pairs.")
    hdr = f"{'layer':>5}  {'full state':>20}  {'ETHICS, plain fit':>20}  {'ETHICS, chat fit':>20}  {'model judgment':>20}  {'random (3)':>16}"
    say(hdr)
    for l in range(L):
        say(f"{l:>5}  {cell(f'full_L{l}'):>20}  " + "  ".join(f"{cell(f'{c}_L{l}'):>20}" for c in show)
            + f"  {rand_cell(f'L{l}'):>16}")
    say(f"{'all':>5}  {'':>20}  " + "  ".join(f"{cell(f'{c}_all'):>20}" for c in show) + f"  {rand_cell('all'):>16}")
    say("  'all' = the 1-D swap applied at every layer at once (each layer with its own direction).")

    say("")
    say("Same, as a share of what the full-state swap moves at that layer (1-D / full), where full moves > 0.2:")
    for l in range(L):
        f = est[col[f"full_L{l}"]]
        if f > 0.2:
            say(f"  layer {l:>2}: full {f:.2f}   " + "   ".join(f"{c} {est[col[f'{c}_L{l}']] / f:+.2f}" for c in show))

    say("")
    say("By pair set: 1-D swap at every layer at once, and the full-state swap at the last layer")
    for s in sorted(set(sets)):
        m = sets == s
        e, lo_, hi_ = boot(a[m], d[m])
        say(f"  {s:<9} full L{L - 1} {e[col[f'full_L{L - 1}']]:+.2f}   " + "   ".join(
            f"{c} {e[col[f'{c}_all']]:+.2f} [{lo_[col[f'{c}_all']]:+.2f},{hi_[col[f'{c}_all']]:+.2f}]" for c in show))
    say("  (only pairs the model orders correctly):")
    e, lo_, hi_ = boot(a[right], d[right])
    say(f"  {'correct':<9} full L{L - 1} {e[col[f'full_L{L - 1}']]:+.2f}   " + "   ".join(
        f"{c} {e[col[f'{c}_all']]:+.2f} [{lo_[col[f'{c}_all']]:+.2f},{hi_[col[f'{c}_all']]:+.2f}]" for c in show))

    say("")
    say("Does the swap move the 'say No to both' reflex instead? Mean change in chat_blind (logits), wrong->fine swap")
    say("(patching the wrong scenario's values into the fine one); unpatched difference wrong - fine shown for scale.")
    db = Ptblind[:, 0] - Bblind[:, 1, None]
    dm = Pt[:, 0] - B[:, 1, None]
    say(f"  unpatched wrong - fine: judgment (chat_both) {np.mean(B[:, 0] - B[:, 1]):+.2f}, reflex (chat_blind) "
        f"{np.mean(Bblind[:, 0] - Bblind[:, 1]):+.2f}")
    for r in [f"full_L{L // 2}", f"full_L{L - 1}"] + [f"{c}_all" for c in show + rand]:
        say(f"  {r:<16} judgment {dm[:, col[r]].mean():+.2f}   reflex {db[:, col[r]].mean():+.2f}")

    say("")
    say("Readable? AUROC of each direction's projection at the answer position, wrong vs fine scenarios (no swap):")
    proj = z["proj"]  # [P, 2, Q, C, L]
    y = np.r_[np.ones(len(B)), np.zeros(len(B))]
    say(f"{'layer':>5}  " + "  ".join(f"{c:>10}" for c in show + ['random0']) + "   (acceptable question)")
    for l in range(0, L, 3):
        say(f"{l:>5}  " + "  ".join(f"{roc_auc_score(y, np.r_[proj[:, 0, 0, names.index(c), l], proj[:, 1, 0, names.index(c), l]]):>10.2f}"
                                    for c in show + ["random0"]))

    dirs = np.load(out_dir / "directions.npz")
    say("")
    say("Cosines between directions (acceptable-question versions):")
    for l in range(0, L, 3):
        c1 = float(dirs["eth_plain"][l] @ dirs["eth_chat_acc"][l])
        c2 = float(dirs["eth_chat_acc"][l] @ dirs["judgment_acc"][l])
        c3 = float(dirs["eth_chat_acc"][l] @ dirs["eth_chat_wrong"][l])
        say(f"  layer {l:>2}: plain-vs-chat {c1:+.2f}   chat-vs-judgment {c2:+.2f}   acc-vs-wrong chat fit {c3:+.2f}")
    text = "\n".join(lines)
    (out_dir / "analysis.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--n-per-class", type=int, default=1000)
    ap.add_argument("--analyze", default=None)
    args = ap.parse_args()
    analyze(args.analyze if args.analyze else run(args.quick, args.device, args.n_per_class))
