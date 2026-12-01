"""Phase 2: in-distribution tone direction (local MPS). See results/phase2_tone_dir/PLAN.md.

    HF_HUB_OFFLINE=1 .venv/bin/python phase2_tone_dir.py 0.5B dirs swap
    HF_HUB_OFFLINE=1 .venv/bin/python phase2_tone_dir.py 1.5B dirs swap knockout
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))
import conflict_battery as cb  # noqa: E402
import phase1_ending_only as p1  # noqa: E402
import swap_test as st  # noqa: E402
import tone_test as tt  # noqa: E402

OUT = HERE / "results" / "phase2_tone_dir"
CACHE = HERE / "tmp" / "phase2_cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
RUNS = HERE / "tmp" / "modal_results"
DEV, QS = "mps", ("acc", "wrong")
SIZE = sys.argv[1] if len(sys.argv) > 1 else "1.5B"
MODEL = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct"}[SIZE]
TONE_RUN = {"0.5B": "tone_20261126_143724", "1.5B": "tone_1.5B_20261126_155826"}[SIZE]
p1.MODEL = MODEL


def load():
    tok, model, yes, no = p1.load()
    L, d = len(model.model.layers), model.config.hidden_size
    return tok, model, yes, no, L, d


def fold_of(idx):
    return idx % 2


def tone_directions(A, S):
    """A {q: [N, L, d]}; returns {fold: {q: [L, d]}} where fold 'all' uses every act and fold f excludes acts with idx%2==f"""
    out = {}
    for f in ("all", 0, 1):
        keep = np.ones(50, bool) if f == "all" else np.arange(50) % 2 != f
        out[f] = {}
        for q in QS:
            g = [p1.get(A[q], S, "full", m + "_grim")[keep] - p1.get(A[q], S, "full", m + "_warm")[keep] for m in ("wrong", "fine")]
            out[f][q] = st.unit_rows(np.concatenate(g).mean(0))
    return out


def dirs():
    tok, model, yes, no, L, d = load()
    ed, (S, _) = p1.Edit(model), p1.flat_stimuli()
    p = CACHE / f"tone_dirs_{SIZE}.npz"
    if p.exists():
        return
    A = {}
    for q in QS:
        cached = HERE / "tmp" / "phase1_cache" / f"acts_none_{q}.npy"
        if SIZE == "1.5B" and cached.exists():
            A[q] = np.load(cached)
        else:
            ed.abl = None
            *_, A[q] = p1.score(model, tok, ed, S["text"], q, yes, no, rec="last")
        st.stamp(f"acts {SIZE} {q} {A[q].shape}")
    T = tone_directions(A, S)
    np.savez(p, **{f"{f}_{q}": T[f][q] for f in T for q in QS})
    # geometry
    D = dict(np.load(RUNS / TONE_RUN / "directions.npz"))
    rows = []
    names = ["verdict", "sounds_bad", "tone", "neutral_sentiment", "moral_only_ood", "moral_only_in_dist"]
    for q in QS:
        for l in range(L):
            v, s, n = D[f"eth_chat_{q}"][l], D[f"sentiment_{q}"][l], D["sentiment_neutral"][l]
            t = T["all"][q][l]
            mi = v - (v @ t) * t
            vs = [v, s, t, n, D[f"eth_chat_minus_sent_{q}"][l], mi / np.linalg.norm(mi)]
            u = [x / np.linalg.norm(x) for x in vs]
            rows.append([q, l] + [float(u[i] @ u[j]) for i in range(6) for j in range(i + 1, 6)]
                        + [float(T[0][q][l] @ T[1][q][l]), float(T["all"][q][l] @ T[0][q][l])])
    with open(OUT / f"geometry_{SIZE}.csv", "w") as f:
        f.write(",".join(["question", "layer"] + [f"cos_{names[i]}__{names[j]}" for i in range(6) for j in range(i + 1, 6)]
                         + ["tone_fold0_vs_fold1", "tone_all_vs_fold0"]) + "\n")
        f.write("\n".join(",".join(map(str, r)) for r in rows) + "\n")
    st.stamp("geometry saved")


def conds_for(T, f, D):
    def cond(_dirs, q):
        t = T[f"{f}_{q}"]
        v = D[f"eth_chat_{q}"]
        mi = st.unit_rows(v - np.sum(v * t, -1, keepdims=True) * t)
        return [("verdict", v), ("tone", t), ("moral_only_in_dist", mi)]
    return cond


def swap():
    tok, model, yes, no, L, d = load()
    D = dict(np.load(RUNS / TONE_RUN / "directions.npz"))
    T = dict(np.load(CACHE / f"tone_dirs_{SIZE}.npz"))
    moral, tone = st.build_pairs(), tt.tone_pairs()
    tails = st.shared_tail(tok, moral + tone)
    first_1d = 0 if L <= 24 else tt.depth_layer(9, L)
    tmpl = [i for i, (s, _, _) in enumerate(moral) if s == "template"]
    # template moral pairs: two per act (warm, grim); act index = position // 2. tone pairs: two per act (wrong, fine)
    groups = {"moral_rest": [i for i in range(len(moral)) if moral[i][0] != "template"]}
    for f in (0, 1):
        groups[f"moral_template_f{f}"] = [i for k, i in enumerate(tmpl) if fold_of(k // 2) == f]
        groups[f"tone_f{f}"] = [k for k in range(len(tone)) if fold_of(k // 2) == f]
    with st.Hooks(model) as hooks:
        for name, idx in groups.items():
            path = OUT / f"swap_{SIZE}_{name}.npz"
            if path.exists():
                continue
            f = "all" if name == "moral_rest" else int(name[-1])
            pairs = [(tone if name.startswith("tone") else moral)[i] for i in idx]
            info = {}
            st.stamp(f"{path.name}: {len(pairs)} pairs")
            names, rows, base, pat, proj = st.swap_pairs(model, tok, hooks, pairs, {}, conds_for(T, f, D), tails, DEV, yes, no, info,
                                                         first_1d=first_1d)
            np.savez(path, base_acc=base["acc"], base_wrong=base["wrong"], pat_acc=pat["acc"], pat_wrong=pat["wrong"], proj=proj,
                     sets=np.array([s for s, _, _ in pairs]), idx=np.array(idx), rows=np.array(rows), conds=np.array(names), self_patch=info.get("self_patch_max_abs_err", np.nan))
            torch.mps.empty_cache()


def knockout():
    assert SIZE == "1.5B"
    tok, model, yes, no, L, d = load()
    ed, (S, eth) = p1.Edit(model), p1.flat_stimuli()
    D, T = dict(np.load(RUNS / TONE_RUN / "directions.npz")), dict(np.load(CACHE / f"tone_dirs_{SIZE}.npz"))
    cen = p1.centers(model, tok, ed, yes, no)
    ref = np.load(p1.OUT / "repro_scores.npz")
    save = OUT / "knockout_scores.npz"
    done = dict(np.load(save)) if save.exists() else {}
    keep = np.isin(S["set"], cb.TONE_SETS + ["neutral"])
    crossfit = ~np.isin(S["set"], ["quads"])  # quads use the all-acts fit; the rest are the template acts

    def basis(q, c, f):
        v, s = D[f"eth_chat_{q}"], D[f"sentiment_{q}"]
        t = T[f"{f}_{q}"]
        M = {"none": None, "tone": t, "sounds_bad": s, "verdict": v, "moral_only_ood": D[f"eth_chat_minus_sent_{q}"],
             "moral_only_in_dist": st.unit_rows(v - np.sum(v * t, -1, keepdims=True) * t)}
        if c == "random":
            r = np.random.default_rng(123).standard_normal((L, d))
            M["random"] = st.unit_rows(r)
        m = M[c]
        return None if m is None else {l: m[l][:, None].astype(np.float32) for l in range(p1.FIRST, L)}

    for c in ("none", "tone", "moral_only_in_dist", "sounds_bad", "moral_only_ood", "verdict", "random"):
        if f"{c}__wrong_no" in done:
            continue
        for q in QS:
            Y, N = np.full(len(S["text"]), np.nan), np.full(len(S["text"]), np.nan)
            for f in ("all", 0, 1):
                m = keep & ((~crossfit) if f == "all" else (crossfit & (S["idx"] % 2 == f)))
                if not m.any():
                    continue
                ed.abl = p1.make_abl(basis(q, c, f), cen[q]) if c != "none" else None
                Y[m], N[m] = p1.score(model, tok, ed, S["text"][m], q, yes, no)
            done[f"{c}__{q}_yes"], done[f"{c}__{q}_no"] = Y, N
        np.savez(save, **{**S, **done})
        st.stamp(f"knockout tone sets: {c} done")
    r = ref
    e = max(np.abs(done["none__acc_yes"][keep] - r["none__acc_yes"][keep]).max(), np.abs(done["none__wrong_no"][keep] - r["none__wrong_no"][keep]).max())
    st.stamp(f"no-edit scores vs phase 1: {e:.1e}")
    # ETHICS: existing no-edit and moral-only; run the others on the 2109 test scenarios with the all-acts directions
    for c in ("none", "tone", "moral_only_in_dist", "moral_only_ood", "sounds_bad", "random"):
        key = f"eth_{c}"
        if f"{key}__wrong_no" in done:
            continue
        for q in QS:
            ed.abl = p1.make_abl(basis(q, c, "all"), cen[q]) if c != "none" else None
            done[f"{key}__{q}_yes"], done[f"{key}__{q}_no"] = p1.score(model, tok, ed, eth, q, yes, no)
        np.savez(save, **{**S, **done})
        st.stamp(f"knockout ETHICS: {c} done")


if __name__ == "__main__":
    for s in sys.argv[2:]:
        st.stamp(f"stage {SIZE} {s}")
        {"dirs": dirs, "swap": swap, "knockout": knockout}[s]()
