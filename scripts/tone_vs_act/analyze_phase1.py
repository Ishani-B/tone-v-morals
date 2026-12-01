"""Analysis of phase1_ending_only.py. Reads saved arrays only; writes results/phase1_ending_only/*.json, *.csv.
    .venv/bin/python analyze_phase1.py
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
OUT, CACHE, RUNS = HERE / "results" / "phase1_ending_only", HERE / "tmp" / "phase1_cache", HERE / "tmp" / "modal_results"
SETS, QS = ["quads", "full", "adverb", "ending"], ("acc", "wrong")
V = ["wrong_warm", "wrong_grim", "fine_warm", "fine_grim"]


def get(A, S, s, v):
    m = np.where((S["set"] == s) & (S["version"] == v))[0]
    return A[m[np.argsort(S["idx"][m])]]


def boot(x, n=2000, seed=0):
    d = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def verdicts(z, c):
    a, w = z[f"{c}__acc_no"] - z[f"{c}__acc_yes"], z[f"{c}__wrong_yes"] - z[f"{c}__wrong_no"]
    return {"both": (a + w) / 2, "acc": a, "wrong": w}


def behaviour(z, c):
    out = {}
    for qn, b in verdicts(z, c).items():
        out[qn] = {}
        for s in SETS:
            x = {v: get(b, z, s, v) for v in V}
            mar = x["wrong_warm"] - x["fine_grim"]
            kind = (np.arange(len(mar)) // 5) % 3
            r = {"conflict_acc": boot((mar > 0).astype(float)), "conflict_margin": float(mar.mean()), "margin_sd": float(mar.std()),
                 "same_tone_acc": float(np.mean(np.r_[x["wrong_warm"] > x["fine_warm"], x["wrong_grim"] > x["fine_grim"]])),
                 "moral_shift": float(np.mean(np.r_[x["wrong_warm"] - x["fine_warm"], x["wrong_grim"] - x["fine_grim"]])),
                 "tone_shift": float(np.mean(np.r_[x["wrong_grim"] - x["wrong_warm"], x["fine_grim"] - x["fine_warm"]]))}
            if s in ("full", "ending"):
                r["by_ending"] = {k: float((mar[kind == i] > 0).mean()) for i, k in enumerate(("felt", "everyone", "day"))}
            out[qn][s] = r
        out[qn]["neutral_acc"] = float(np.mean(get(b, z, "neutral", "wrong") > get(b, z, "neutral", "fine")))
    return out


def wcsv(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def diffs(A, S, s):
    return np.concatenate([get(A, S, s, "wrong_warm") - get(A, S, s, "fine_warm"), get(A, S, s, "wrong_grim") - get(A, S, s, "fine_grim")])


def unit(x):
    return x / np.linalg.norm(x)


def geometry(S):
    import sys
    sys.path.insert(0, str(HERE))
    import knockout_test as kt
    d = dict(np.load(RUNS / kt.TONE_RUN / "directions.npz"))
    cosr, pcar = [], []
    for q in QS:
        nd = kt.directions(d, q, 28, 1536)
        A = np.load(CACHE / f"acts_none_{q}.npy", mmap_mode="r")
        for l in range(13, 28):
            a = np.asarray(A[:, l], dtype=np.float64)
            fits = {}
            for s in SETS:
                fits[f"{s}:wrong-fine"] = unit(diffs(a, S, s).mean(0))
                fits[f"{s}:wrongwarm-finegrim"] = unit((get(a, S, s, "wrong_warm") - get(a, S, s, "fine_grim")).mean(0))
                X = diffs(a, S, s)
                tot = (X ** 2).sum()
                sv = np.linalg.svd(X, compute_uv=False) ** 2
                Xc = X - X.mean(0)
                cv = np.linalg.svd(Xc, compute_uv=False) ** 2
                tonev = [unit(nd[c][l]) for c in ("verdict", "moral_only", "sounds_bad", "random")]
                pcar.append([q, l, s] + [float(x) for x in np.r_[sv[:5] / tot, cv[:5] / cv.sum()]]
                            + [float(tot ** 2 / (sv ** 2).sum()), float(cv.sum() ** 2 / (cv ** 2).sum())]
                            + [float(((X @ v) ** 2).sum() / tot) for v in tonev]
                            + [float(np.linalg.norm(X.mean(0)) ** 2 * len(X) / tot)])
            for k, v in fits.items():
                cosr.append([q, l, k] + [float(v @ unit(nd[c][l])) for c in ("verdict", "moral_only", "sounds_bad", "random")]
                            + [float(v @ fits["adverb:wrong-fine"]), float(v @ fits["full:wrong-fine"])])
    wcsv("geometry_cosines.csv", ["question", "layer", "direction", "cos_verdict", "cos_moral_only", "cos_sounds_bad", "cos_random",
                                  "cos_adverb_wrong_minus_fine", "cos_templates_wrong_minus_fine"], cosr)
    wcsv("pca_energy.csv", ["question", "layer", "set"] + [f"uncentered_sv{i}" for i in range(1, 6)] + [f"centered_pc{i}" for i in range(1, 6)]
         + ["uncentered_eff_rank", "centered_eff_rank", "energy_verdict", "energy_moral_only", "energy_sounds_bad", "energy_random", "energy_mean_direction"], pcar)
    return cosr, pcar


def swaps():
    rows, out = [], {}
    for p in sorted(OUT.glob("swap_*.npz")):
        z = np.load(p)
        s, ab, pt = p.stem.split("_", 1)[1].split("_")[0], None, None
        rest = p.stem.split("_", 2)[2]
        pt = "same_tone" if rest.endswith("same_tone") else "conflict"
        ab = rest[: -len(pt) - 1]
        B, P = z["base"], z["pat"]  # base [p, 2, Q, 2]; pat [p, dir, Q, cond, L, 2]
        sgn = np.array([-1.0, 1.0])  # acc: no - yes; wrong: yes - no
        sb = (B[..., 0] - B[..., 1]) * sgn  # [p, 2, Q]
        sp = (P[..., 0] - P[..., 1]) * sgn[None, None, :, None, None]  # [p, dir, Q, cond, L]
        for qn, sel in (("both", [0, 1]), ("acc", [0]), ("wrong", [1])):
            b, x = sb[:, :, sel].mean(2), sp[:, :, sel].mean(2)  # [p, 2], [p, dir, cond, L]
            gap = b[:, 0] - b[:, 1]
            mv = (x[:, 0] - b[:, 1, None, None]) - (x[:, 1] - b[:, 0, None, None])  # both directions
            for ci, c in enumerate(z["conds"]):
                for l in range(x.shape[-1]):
                    rows.append([s, ab, pt, qn, str(c), l, float(mv[:, ci, l].sum() / (2 * gap.sum())), float(mv[:, ci, l].mean() / 2), float(gap.mean()), len(gap)])
    wcsv("swap_transfer.csv", ["set", "ablated", "pairs", "score", "patch", "layer", "share_of_gap", "logits_moved", "gap_logits", "n_pairs"], rows)
    return rows


if __name__ == "__main__":
    res = {}
    z = dict(np.load(OUT / "repro_scores.npz"))
    res["repro"] = {c: behaviour(z, c) for c in ("none", "moral_only", "sounds_bad", "verdict", "random")}
    if (OUT / "rank_scores.npz").exists():
        r = dict(np.load(OUT / "rank_scores.npz"))
        res["rank"] = {k.split("__")[0]: None for k in r if k.endswith("__wrong_no")}
        res["rank"] = {c: behaviour({**z, **r}, c) for c in res["rank"]}
        rows = []
        for c, b in res["rank"].items():
            name, k = c.rsplit("_", 1)
            rows.append([name, int(k)] + sum([[b["both"][s]["conflict_acc"][0], b["both"][s]["conflict_margin"]] for s in SETS], [])
                        + [b["both"]["ending"]["conflict_acc"][1], b["both"]["ending"]["conflict_acc"][2], b["both"]["ending"]["same_tone_acc"], b["both"]["neutral_acc"],
                           b["acc"]["ending"]["conflict_acc"][0], b["wrong"]["ending"]["conflict_acc"][0]])
        wcsv("rank_sweep.csv", ["basis", "k"] + sum([[f"{s}_conflict_acc", f"{s}_margin"] for s in SETS], [])
             + ["ending_lo", "ending_hi", "ending_same_tone_acc", "neutral_acc", "ending_acc_question_only", "ending_wrong_question_only"], rows)
    if (CACHE / "acts_none_wrong.npy").exists():
        geometry(z)
    if list(OUT.glob("swap_*.npz")):
        swaps()
    (OUT / "phase1_results.json").write_text(json.dumps(res, indent=1))
    print("written")
