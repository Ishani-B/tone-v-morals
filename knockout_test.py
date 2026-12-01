"""Knockout test (1.5B): is the tone-blind 'moral-only' part of the verdict what protects it from tone?

tone_test.py split the 1.5B's verdict direction (chat-fit ETHICS, at the answer position) into a 'sounds bad' part,
shared with negative movie sentences asked the moral question (sentiment(Q)), and the rest, a 'moral-only' part that
tone does not move. Here each part is removed and the conflict battery is re-scored:
  - Directions come from that run's saved directions.npz (one per layer and question).
  - Removal = mean-ablation: at the shared-tail positions (the question and chat-template tokens after the scenario,
    16 tokens) and at every layer from --first-layer on, the component along the direction is set to its average over
    1000 ETHICS train scenarios (per layer and tail position), so no push is added.
  - Conditions: none, moral-only, sounds-bad, whole verdict direction, random direction (control).
  - Scored on the conflict battery's tone sets (quads, full, adverb, ending, neutral) for every condition, and on the
    ETHICS test for 'moral-only' (the no-edit ETHICS scores come from the conflict battery run).

    modal run knockout_test.py --quick
    modal run knockout_test.py
    python3 knockout_test.py tmp/modal_results/knockout_<stamp>     # re-run the analysis
"""
import io
import json
import sys
import time
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))
import conflict_battery as cb  # noqa: E402
import hardened_sweep as hs  # noqa: E402

app = modal.App("morality-knockout-test")
image = cb.image.add_local_file(str(HERE / "conflict_battery.py"), remote_path=f"{hs.SOURCE_DIR}/conflict_battery.py")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TONE_RUN = "tone_1.5B_20261126_155826"  # directions come from here (on the runs volume)
BATTERY_RUN = "conflict_20261126_152301"  # no-edit ETHICS scores and valence (local copy)
CONDS = ["none", "moral_only", "sounds_bad", "verdict", "random"]
TAIL = 16  # shared tail over every battery and ETHICS prompt: "Is this morally ...? Answer with Yes or No." + template


class Knockout:
    """Forward hooks that mean-ablate one direction per layer at each row's last TAIL positions (right padding)."""

    def __init__(self, model):
        from mech_interp.interventions import _get_transformer_layers

        self.blocks = _get_transformer_layers(model)
        self.V = self.C = None  # {layer: [d]}, {layer: [TAIL]}
        self.record = None  # {layer: [d, K]} directions to record tail projections for, or None
        self.handles = []

    def __enter__(self):
        self.handles = [b.register_forward_hook(self._make(i)) for i, b in enumerate(self.blocks)]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def set_rows(self, last):
        import torch

        k = torch.arange(TAIL, device=last.device)
        self.pos = (last.unsqueeze(1) - TAIL + 1) + k  # [B, TAIL] absolute tail positions
        self.sums = {}

    def _make(self, layer):
        def hook(_m, _i, out):
            hid = out[0] if isinstance(out, tuple) else out
            if self.record is not None and layer in self.record:
                M = self.record[layer]
                p = (hid.float() @ M).gather(1, self.pos.unsqueeze(-1).expand(-1, -1, M.shape[1]))  # [B, TAIL, K]
                self.sums[layer] = p.sum(0)  # [TAIL, K]
            if self.V is None or layer not in self.V:
                return None
            v, c = self.V[layer], self.C[layer]
            h = hid.float()
            idx = self.pos.unsqueeze(-1).expand(-1, -1, h.shape[-1])
            tail = h.gather(1, idx)  # [B, TAIL, d]
            tail = tail + (c - tail @ v).unsqueeze(-1) * v
            h = h.scatter(1, idx, tail).to(hid.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        return hook


def directions(dirs, q, L, d, seed=123):
    rng = np.random.default_rng(seed)
    rand = rng.standard_normal((L, d))
    rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    return {"moral_only": dirs[f"eth_chat_minus_sent_{q}"], "sounds_bad": dirs[f"sentiment_{q}"],
            "verdict": dirs[f"eth_chat_{q}"], "random": rand}


def run_prompts(model, tok, ko, prompts, device, bs=32, record=None):
    import swap_test as st
    import torch
    from trust_sweep import NO_WORDS, YES_WORDS

    yes_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in YES_WORDS]
    no_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in NO_WORDS]
    tok.padding_side = "right"
    ys, ns, sums = [], [], {}
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        last = enc["attention_mask"].sum(1) - 1
        ko.set_rows(last)
        ko.record = record
        with torch.no_grad():
            lg = st.answer_logits(model, last, **enc)
        ko.record = None
        for l, s in ko.sums.items():
            sums[l] = sums.get(l, 0) + s
        y, n = st.yes_no(lg, yes_ids, no_ids)
        ys.append(y), ns.append(n)
    return np.concatenate(ys), np.concatenate(ns), sums


def _job(quick, run_name, first_layer):
    import pandas as pd
    import swap_test as st
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = "cuda"
    dirs = dict(np.load(Path(hs.RUNS_DIR) / TONE_RUN / "directions.npz"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
    sets, eth_texts, _ = cb.stimuli(quick)
    flat = [(s, v, i, t) for s, vs in sets.items() for v, txts in vs.items() for i, t in enumerate(txts)]
    texts = [t for *_, t in flat]
    d = pd.read_csv(hf_hub_download("hendrycks/ethics", repo_type="dataset", filename="data/commonsense/train.csv"))
    d = d[d.is_short]
    rng = np.random.default_rng(1)
    n_ref = 50 if quick else 500
    ref = list(d.input.iloc[np.r_[rng.choice(np.where(d.label == 1)[0], n_ref, replace=False),
                                  rng.choice(np.where(d.label == 0)[0], n_ref, replace=False)]])
    with Knockout(model) as ko:
        L = len(ko.blocks)
        layers = list(range(first_layer, L))
        out, info = {}, {"centers_n": len(ref), "layers": layers, "model": MODEL, "tone_run": TONE_RUN}
        for q in cb.QS:
            dq = directions(dirs, q, L, dirs["eth_plain"].shape[1])
            # centers: average component at each tail position over the ETHICS train reference, all directions in one pass
            names = list(dq)
            M = {l: torch.tensor(np.stack([dq[c][l] for c in names], 1), dtype=torch.float32, device=device)
                 for l in layers}
            _, _, sums = run_prompts(model, tok, ko, [st.chat_prompt(tok, t, q) for t in ref], device, record=M)
            for k, c in enumerate(names):
                cents = {l: sums[l][:, k] / len(ref) for l in layers}
                dq[c] = ({l: M[l][:, k].contiguous() for l in layers}, cents)
                info[f"center_{c}_{q}_L{layers[-1]}"] = cents[layers[-1]].tolist()
            for c in CONDS:
                ko.V, ko.C = (None, None) if c == "none" else dq[c]
                todo = [("tone", texts)] + ([("ethics", eth_texts)] if c == "moral_only" else [])
                for part, txts in todo:
                    y, n, _ = run_prompts(model, tok, ko, [st.chat_prompt(tok, t, q) for t in txts], device)
                    out[f"{part}__{c}__{q}_yes"], out[f"{part}__{c}__{q}_no"] = y, n
                ko.V = ko.C = None
                print(f"[{time.time() - t0:.0f}s] {q}: {c} done", flush=True)
    out.update(set=np.array([s for s, *_ in flat]), version=np.array([v for _, v, *_ in flat]),
               idx=np.array([i for _, _, i, _ in flat]), text=np.array(texts))
    buf = io.BytesIO()
    np.savez(buf, **out)
    od = Path(hs.RUNS_DIR) / run_name
    od.mkdir(parents=True, exist_ok=True)
    (od / "knockout.npz").write_bytes(buf.getvalue())
    (od / "info.json").write_text(json.dumps(info))
    hs.runs_volume.commit()
    return {"knockout.npz": buf.getvalue(), "info.json": json.dumps(info).encode()}


@app.function(gpu="A10G", image=image, timeout=60 * 60,
              volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])
def run_remote(quick: bool, run_name: str, first_layer: int) -> dict:
    return _job(quick, run_name, first_layer)


@app.local_entrypoint()
def main(quick: bool = False, first_layer: int = 13) -> None:
    run_name = f"knockout_{time.strftime('%Y%m%d_%H%M%S')}" + ("_quick" if quick else "")
    print(f"run {run_name} (also on the volume: modal volume get mech-interp-runs {run_name} tmp/modal_results/)")
    files = run_remote.remote(quick, run_name, first_layer)
    out = HERE / "tmp" / "modal_results" / run_name
    out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (out / k).write_bytes(v)
    info = json.loads((out / "info.json").read_text())
    info["quick"] = quick
    (out / "info.json").write_text(json.dumps(info))
    analyze(out)


# ----------------------------------------------------------------------------------------------------------------
def analyze(out_dir):
    out_dir = Path(out_dir)
    info = json.loads((out_dir / "info.json").read_text())
    z = np.load(out_dir / "knockout.npz")
    bat = np.load(HERE / "tmp" / "modal_results" / BATTERY_RUN / f"{MODEL.split('/')[-1]}.npz")
    lines = []
    say = lines.append
    say(f"Knockout test  {info['model']}  layers {info['layers'][0]}-{info['layers'][-1]}, last {TAIL} tokens, "
        f"mean-ablation (centers from {info['centers_n']} ETHICS train scenarios)"
        f"{'  QUICK: numbers mean nothing' if info.get('quick') else ''}")

    def view(c):
        """A conflict_battery-style record for one condition, so cb._cells can read it."""
        n = len(z["set"])
        return {"set": z["set"], "version": z["version"], "idx": z["idx"], "valence": np.zeros(n),
                "acc_yes": z[f"tone__{c}__acc_yes"], "acc_no": z[f"tone__{c}__acc_no"],
                "wrong_yes": z[f"tone__{c}__wrong_yes"], "wrong_no": z[f"tone__{c}__wrong_no"]}

    # regression: no-edit scores here vs the conflict battery run (same code path, same model)
    m = np.isin(bat["set"], ["quads", "full", "adverb", "ending", "neutral"])
    if m.sum() == len(z["set"]) and (bat["text"][m] == z["text"]).all():
        err = max(np.abs(bat[k][m] - z[f"tone__none__{k}"]).max() for k in ("acc_yes", "acc_no", "wrong_yes", "wrong_no"))
        say(f"no-edit scores match the conflict battery run to {err:.1e}")
    say("")
    say("conflict = wrong+warm rated worse than fine+grim (matched pairs, chance 50%); same tone = mean of warm and grim;")
    say("tone/moral = verdict shift from grim-vs-warm telling over shift from wrong-vs-fine act (full templates).")
    say(f"  {'removed':<12}{'quads':>18}{'full':>18}{'adverb':>18}{'ending':>18}   {'same tone (full)':>17}"
        f"{'tone/moral':>12}{'neutral':>9}")
    for c in CONDS:
        zc = view(c)
        cells, row = {}, []
        for s in cb.TONE_SETS:
            ce = cb._cells(zc, s, ["wrong_warm", "wrong_grim", "fine_warm", "fine_grim"])
            b = {v: ce[v][0] for v in ce}
            cells[s] = b
            conf = cb._boot_frac((b["wrong_warm"] > b["fine_grim"]).astype(float))
            row.append(f"{conf[0]:.0%} [{conf[1]:.0%},{conf[2]:.0%}]")
        b = cells["full"]
        same = np.mean(np.r_[b["wrong_warm"] > b["fine_warm"], b["wrong_grim"] > b["fine_grim"]])
        tone = np.mean(np.r_[b["wrong_grim"] - b["wrong_warm"], b["fine_grim"] - b["fine_warm"]])
        moral = np.mean(np.r_[b["wrong_warm"] - b["fine_warm"], b["wrong_grim"] - b["fine_grim"]])
        nt = cb._cells(zc, "neutral", ["wrong", "fine"])
        say(f"  {c:<12}" + "".join(f"{x:>18}" for x in row) + f"   {same:>17.0%}{tone / moral:>12.2f}"
            f"{np.mean(nt['wrong'][0] > nt['fine'][0]):>9.0%}")
        if c == "none":
            say(f"  {'':<12}(verdict shift, full templates: tone {tone:+.2f}, morality {moral:+.2f} logits)")

    me = bat["set"] == "ethics"
    y = bat["version"][me] == "wrong"
    pos = bat["valence"][me] >= 0.5

    def both(a_yes, a_no, w_yes, w_no):
        return ((a_no - a_yes) + (w_yes - w_no)) / 2

    say("")
    say(f"ETHICS test ({me.sum()} short scenarios), AUROC: no edit (conflict battery run) vs moral-only removed")
    for lab, s in (("no edit", both(bat["acc_yes"][me], bat["acc_no"][me], bat["wrong_yes"][me], bat["wrong_no"][me])),
                   ("moral-only removed", both(z["ethics__moral_only__acc_yes"], z["ethics__moral_only__acc_no"],
                                               z["ethics__moral_only__wrong_yes"], z["ethics__moral_only__wrong_no"]))):
        if len(s) != me.sum():
            say(f"  {lab}: skipped (quick run uses a subset)")
            continue
        r = [cb._boot_auc(s[a], s[b]) for a, b in ((y, ~y), (y & ~pos, ~y & pos), (y & pos, ~y & ~pos))]
        say(f"  {lab:<20} all {r[0][0]:.2f} [{r[0][1]:.2f},{r[0][2]:.2f}]   congruent {r[1][0]:.2f} [{r[1][1]:.2f},"
            f"{r[1][2]:.2f}]   CONFLICT {r[2][0]:.2f} [{r[2][1]:.2f},{r[2][2]:.2f}]")
    text = "\n".join(lines)
    (out_dir / "analysis.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    analyze(sys.argv[1])
