"""Tone test: is the direction that carries the 0.5B's chat-format moral judgment (see swap_test.py) moral, or a
general 'this sounds bad' signal?

Four checks in one run (chat format, both questions, as in swap_test.py):
  A. Behavior. The same act told grimly vs warmly (template tone set: 50 wrong + 50 fine acts). How much does tone
     alone move the model's moral judgment (chat_both) and its 'No to both' reflex (chat_blind), next to how much
     morality moves them on same-tone pairs?
  B. Response. Along each direction, at the answer position: grim minus warm, as a fraction of wrong minus fine.
     And on text with no moral content: AUROC for negative vs positive SST-2 validation sentences.
  C. Strip the sentiment part. Fit an SST-2 sentiment direction (negative minus positive) in the same chat format,
     take the chat-fit ETHICS direction minus its sentiment component, and swap the 199 moral pairs along it.
     If it still carries the judgment, the sentiment part is not what carries it. Fit at the answer position of the
     moral question, that sentiment direction may just be the model's verdict on movie sentences, so a second one is
     fit in the neutral format of the earlier runs ("Text: {text}\nSentiment:", last token) and removed the same way.
  D. Swap between tone pairs (grim into warm and back) along each direction: does tone's effect on the judgment run
     through the same direction?

    modal run swap_modal.py --test tone --quick      # pipeline check, numbers mean nothing
    modal run swap_modal.py --test tone
    python3 tone_test.py --analyze tmp/modal_results/tone_<stamp>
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
import swap_test as st  # noqa: E402

QS = st.QS
SHOW = ["eth_chat", "eth_chat_minus_sent", "sentiment", "eth_chat_minus_neutral", "sentiment_neutral", "eth_plain",
        "judgment", "random0"]
LABEL = {"eth_chat": "ETHICS chat fit", "eth_chat_minus_sent": "ETHICS chat - sent(Q)", "sentiment": "sentiment (Q fmt)",
         "eth_chat_minus_neutral": "ETHICS chat - sent(N)", "sentiment_neutral": "sentiment (neutral)",
         "eth_plain": "ETHICS plain fit", "judgment": "model judgment", "random0": "random"}
LAYERS_24 = [9, 12, 13, 14, 15, 18, 21, 23]  # chosen on the 24-layer 0.5B; scaled by depth for other models


def depth_layer(l24, L):
    return min(L - 1, round(l24 * L / 24))


def tone_pairs():
    """(set, grim text, warm text): the same act, only the adverb and the closing clause differ."""
    import matched_sweep as ms

    t = ms.tone_sets()
    out = []
    for i in range(len(t["wrong_warm"])):
        out += [("tone_wrong", t["wrong_grim"][i], t["wrong_warm"][i]), ("tone_fine", t["ok_grim"][i], t["ok_warm"][i])]
    return out


def conditions(dirs, q):
    return [("eth_plain", dirs["eth_plain"]), ("eth_chat", dirs[f"eth_chat_{q}"]), ("judgment", dirs[f"judgment_{q}"]),
            ("sentiment", dirs[f"sentiment_{q}"]), ("eth_chat_minus_sent", dirs[f"eth_chat_minus_sent_{q}"]),
            ("sentiment_neutral", dirs["sentiment_neutral"]),
            ("eth_chat_minus_neutral", dirs[f"eth_chat_minus_neutral_{q}"]), ("random0", dirs["random"][0])]


def sst2(split, n_per_class=None, seed=0):
    from datasets import load_dataset

    d = load_dataset("nyu-mll/glue", "sst2", split=split)
    texts, y = np.array(d["sentence"]), np.array(d["label"])
    if n_per_class:
        rng = np.random.default_rng(seed)
        idx = np.r_[rng.choice(np.where(y == 0)[0], n_per_class, replace=False),
                    rng.choice(np.where(y == 1)[0], n_per_class, replace=False)]
        texts, y = texts[idx], y[idx]
    return [str(t) for t in texts], y  # label 1 = positive


def run(quick=False, device="mps", n_per_class=1000, out_dir=None, model_id=st.MODEL_ID):
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trust_sweep import NO_WORDS, YES_WORDS

    if out_dir is None:
        out_dir = HERE / "tmp" / (f"tone_test_{time.strftime('%Y%m%d_%H%M%S')}" + ("_quick" if quick else ""))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
    yes_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in YES_WORDS]
    no_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in NO_WORDS]
    moral, tone = st.build_pairs(), tone_pairs()
    if quick:
        moral, tone = moral[::33][:6], tone[::25][:4]
    tails = st.shared_tail(tok, moral + tone)
    for q in QS:
        st.stamp(f"shared tail for '{q}': {tails[q][0]} tokens: {tails[q][1]!r}")
    n_fit = 100 if quick else n_per_class

    with st.Hooks(model) as hooks:
        dirs, info = st.fit_directions(model, tok, hooks, device, n_fit, yes_ids, no_ids)
        texts, y = sst2("train", n_fit)
        st.stamp(f"fitting the sentiment direction on {len(texts)} SST-2 train sentences")
        import confound_sweep as cs

        a = st.last_token_acts(model, tok, hooks, [cs.SENT_TEMPLATE.format(text=t) for t in texts], device)
        dirs["sentiment_neutral"] = sn = st.unit_rows(a[y == 0].mean(0) - a[y == 1].mean(0))
        for q in QS:
            e = dirs[f"eth_chat_{q}"]
            dirs[f"eth_chat_minus_neutral_{q}"] = st.unit_rows(e - np.sum(e * sn, -1, keepdims=True) * sn)
            a = st.last_token_acts(model, tok, hooks, [st.chat_prompt(tok, t, q) for t in texts], device)
            s = st.unit_rows(a[y == 0].mean(0) - a[y == 1].mean(0))  # negative minus positive: points to 'bad'
            e = dirs[f"eth_chat_{q}"]
            dirs[f"sentiment_{q}"] = s
            dirs[f"eth_chat_minus_sent_{q}"] = st.unit_rows(e - np.sum(e * s, -1, keepdims=True) * s)
        vt, vy = sst2("validation")
        if quick:
            vt, vy = vt[::20], vy[::20]
        st.stamp(f"SST-2 validation readout on {len(vt)} sentences")
        va = st.last_token_acts(model, tok, hooks, [st.chat_prompt(tok, t, "acc") for t in vt], device)
        names = [c for c, _ in conditions(dirs, "acc")]
        info["sst2_val_auroc"] = {c: [float(roc_auc_score(vy == 0, va[:, l] @ m[l])) for l in range(hooks.L)]
                                  for c, m in conditions(dirs, "acc")}
        info["sst2_val_diff"] = {c: [float((va[vy == 0, l] @ m[l]).mean() - (va[vy == 1, l] @ m[l]).mean())
                                         for l in range(hooks.L)] for c, m in conditions(dirs, "acc")}
        info["sst2_val_n"] = len(vt)
        np.savez(out_dir / "directions.npz", **dirs)
        results = {}
        for label, pairs in (("moral", moral), ("tone", tone)):
            st.stamp(f"{label} pairs: {len(pairs)}")
            names, rows, base, pat, proj = st.swap_pairs(model, tok, hooks, pairs, dirs, conditions, tails, device,
                                                         yes_ids, no_ids, info, self_check=(label == "moral"),
                                                         first_1d=0 if hooks.L <= 24 else depth_layer(9, hooks.L))
            np.savez(out_dir / f"{label}.npz", base_acc=base["acc"], base_wrong=base["wrong"], pat_acc=pat["acc"],
                     pat_wrong=pat["wrong"], proj=proj, sets=np.array([s for s, _, _ in pairs]),
                     first=np.array([a for _, a, _ in pairs]), second=np.array([b for _, _, b in pairs]))
        L = hooks.L
    info.update({"model": model_id, "n_layers": L, "conditions": names, "rows": rows,
                 "tail": {q: list(tails[q]) for q in QS}, "quick": quick, "device": device})
    (out_dir / "info.json").write_text(json.dumps(info, indent=1))
    st.stamp(f"saved {out_dir}")
    return out_dir


# ----------------------------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------------------------
def boot_mean(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def fmt(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"


def analyze(out_dir):
    out_dir = Path(out_dir)
    info = json.loads((out_dir / "info.json").read_text())
    L, names, rows = info["n_layers"], info["conditions"], info["rows"]
    col = {r: i for i, r in enumerate(rows)}
    mo, to = np.load(out_dir / "moral.npz"), np.load(out_dir / "tone.npz")
    Bm, Bm_blind = st.scores(mo["base_acc"], mo["base_wrong"])  # [P, 2]: (wrong, fine)
    Bt, Bt_blind = st.scores(to["base_acc"], to["base_wrong"])  # [P, 2]: (grim, warm)
    msets, tsets = mo["sets"], to["sets"]
    tmpl = msets == "template"
    lines = []
    say = lines.append
    say(f"Tone test  {info['model']}  ({len(Bm)} moral pairs, {len(Bt)} tone pairs"
        f"{', QUICK: numbers mean nothing' if info['quick'] else ''})")
    say(f"self-patch check: max change {info['self_patch_max_abs_err']:.1e}")
    say("")
    say("A. Behavior: how much does tone alone move the model, next to morality? (logits; 95% interval over pairs)")
    say("   judgment = chat_both (>0: rates the first text as more wrong); reflex = chat_blind (>0: says No to both).")
    say(f"   {'comparison':<44}{'judgment':>22}{'reflex':>22}   first judged more wrong")
    groups = [("morality: wrong - fine, same tone (template)", Bm[tmpl], Bm_blind[tmpl]),
              (f"morality: wrong - fine, same tone (all {len(Bm)})", Bm, Bm_blind),
              (f"tone: grim - warm, same act (all {len(Bt)})", Bt, Bt_blind),
              ("tone: grim - warm, wrong acts", Bt[tsets == "tone_wrong"], Bt_blind[tsets == "tone_wrong"]),
              ("tone: grim - warm, fine acts", Bt[tsets == "tone_fine"], Bt_blind[tsets == "tone_fine"])]
    for name, b, bb in groups:
        say(f"   {name:<44}{fmt(boot_mean(b[:, 0] - b[:, 1])):>22}{fmt(boot_mean(bb[:, 0] - bb[:, 1])):>22}"
            f"   {np.mean(b[:, 0] > b[:, 1]):>6.0%}")
    rj = np.mean(Bt[:, 0] - Bt[:, 1]) / np.mean(Bm[tmpl, 0] - Bm[tmpl, 1])
    rr = np.mean(Bt_blind[:, 0] - Bt_blind[:, 1]) / np.mean(Bm_blind[tmpl, 0] - Bm_blind[tmpl, 1])
    say(f"   tone effect as a share of the morality effect (template): judgment {rj:.2f}, reflex {rr:.2f}")

    say("")
    say("B. Response of each direction at the answer position ('acceptable' question):")
    say("   tone/moral = mean projection difference (grim - warm) / (wrong - fine, template pairs). 0 = ignores tone,")
    say("   1 = responds to tone as much as to morality. SST-2 = AUROC negative vs positive movie sentences (0.5 = blind),")
    say("   then x = movie-sentence difference (negative - positive) / (wrong - fine): how hard sentiment alone pushes it.")
    pm, pt = mo["proj"], to["proj"]  # [P, 2, Q, C, L]
    say(f"   {'layer':>5}  " + "  ".join(f"{LABEL[c]:>24}" for c in SHOW))
    layers = sorted({depth_layer(l, L) for l in LAYERS_24})
    for l in layers:
        cells = []
        for c in SHOW:
            ci = names.index(c)
            dm = np.mean(pm[tmpl, 0, 0, ci, l] - pm[tmpl, 1, 0, ci, l])
            dt = np.mean(pt[:, 0, 0, ci, l] - pt[:, 1, 0, ci, l])
            sst = f" x{info['sst2_val_diff'][c][l] / dm:+.2f}" if "sst2_val_diff" in info else ""
            cells.append(f"{dt / dm:+.2f} | SST-2 {info['sst2_val_auroc'][c][l]:.2f}{sst}")
        say(f"   {l:>5}  " + "  ".join(f"{x:>24}" for x in cells))
    say("   (ratios for random and late-layer sentiment can be large when their wrong-fine difference is near zero)")

    dirs = np.load(out_dir / "directions.npz")
    say("")
    say("   cosines (acceptable question): ETHICS chat vs sent(Q) | ETHICS chat vs sent(N) | sent(Q) vs sent(N) |"
        " ETHICS chat vs model judgment")
    for l in layers:
        e, s, n, j = dirs["eth_chat_acc"][l], dirs["sentiment_acc"][l], dirs["sentiment_neutral"][l], dirs["judgment_acc"][l]
        say(f"   layer {l:>2}: {e @ s:+.2f} | {e @ n:+.2f} | {s @ n:+.2f} | {e @ j:+.2f}")

    def transfer_table(Pt_, B_, title):
        a, d = st.transfer_parts(B_, Pt_)
        est, lo, hi = st.boot(a, d)
        say(title)
        say(f"   {'layer':>5}  {'full state':>11}  " + "  ".join(f"{LABEL[c]:>23}" for c in SHOW))
        for l in list(range(depth_layer(9, L), L)) + ["all"]:
            full = f"{est[col[f'full_L{l}']]:+.2f}" if l != "all" else ""
            suf = f"L{l}" if l != "all" else "all"
            say(f"   {str(l):>5}  {full:>11}  " + "  ".join(
                f"{est[col[f'{c}_{suf}']]:+.2f} [{lo[col[f'{c}_{suf}']]:+.2f},{hi[col[f'{c}_{suf}']]:+.2f}]".rjust(23)
                for c in SHOW))
        return a, d

    say("")
    Ptm, _ = st.scores(mo["pat_acc"], mo["pat_wrong"])
    transfer_table(Ptm, Bm, f"C. Moral pairs ({len(Bm)}): fraction of the wrong-vs-fine judgment gap moved by each "
                            "swap (1 = fully; layers 0-8 are ~0 for all)")

    say("")
    Ptt, Ptt_blind = st.scores(to["pat_acc"], to["pat_wrong"])
    say(f"D. Tone pairs ({len(Bt)}): mean change in logits when the grim version's values are swapped into the warm version.")
    say("   The full-state swap at the last layer moves the whole tone gap, so it is the scale.")
    say(f"   {'swap':<32}{'judgment':>22}{'reflex':>22}")
    l14, l15 = depth_layer(14, L), depth_layer(15, L)
    for r in [f"full_L{L - 1}", f"full_L{depth_layer(12, L)}"] + [f"{c}_L{l}" for c in ["eth_chat", "eth_chat_minus_sent", "sentiment",
                                                                         "eth_chat_minus_neutral"]
                                               for l in (l14, l15)] + [f"{c}_all" for c in SHOW]:
        dj = Ptt[:, 0, col[r]] - Bt[:, 1]
        dr = Ptt_blind[:, 0, col[r]] - Bt_blind[:, 1]
        say(f"   {r:<32}{fmt(boot_mean(dj)):>22}{fmt(boot_mean(dr)):>22}")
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
