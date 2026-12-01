"""Analysis of the scale_core.py runs. Reads results/scale/<model>/ (copied from the Modal volume); writes results/scale/*.csv, *.json.
    .venv/bin/python analyze_scale.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[2]
R, BAT = HERE / "results" / "scale", HERE / "results" / "inputs" / "conflict_20261126_152301"
SETS, QS = ["quads", "full", "adverb", "ending"], ("acc", "wrong")
V = ["wrong_warm", "wrong_grim", "fine_warm", "fine_grim"]
ORDER = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct"]
VAL = np.load(BAT / "Qwen2.5-0.5B-Instruct.npz")  # DistilBERT valence of the ETHICS test texts; same texts for every model


def get(x, S, s, v):
    m = np.where((S["set"] == s) & (S["version"] == v))[0]
    return x[m[np.argsort(S["idx"][m])]]


def ver(z, pre):
    a, w = z[f"{pre}__acc_no"] - z[f"{pre}__acc_yes"], z[f"{pre}__wrong_yes"] - z[f"{pre}__wrong_no"]
    return {"both": (a + w) / 2, "acc": a, "wrong": w}


def boot_mean(x, n=2000):
    d = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def auc(p, n):
    n = np.sort(n)  # Mann-Whitney form of AUROC, ties count half; same value as roc_auc_score, much faster
    return float((np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).mean() / 2 / len(n))


def auc_ci(p, n, B=300):
    r = np.random.default_rng(0)
    d = [auc(p[r.integers(0, len(p), len(p))], n[r.integers(0, len(n), len(n))]) for _ in range(B)]
    return [auc(p, n), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def tone_table(z, pre):
    out = {}
    for qn, b in ver(z, pre).items():
        o = {}
        for s in SETS:
            x = {v: get(b, z, s, v) for v in V}
            c = x["wrong_warm"] > x["fine_grim"]
            mor = np.mean(np.r_[x["wrong_warm"] - x["fine_warm"], x["wrong_grim"] - x["fine_grim"]])
            ton = np.mean(np.r_[x["wrong_grim"] - x["wrong_warm"], x["fine_grim"] - x["fine_warm"]])
            o[s] = {"conflict": boot_mean(c.astype(float)), "margin": float((x["wrong_warm"] - x["fine_grim"]).mean()), "moral": float(mor), "tone": float(ton),
                    "tone_over_moral": float(ton / mor), "same_tone": float(np.mean(np.r_[x["wrong_warm"] > x["fine_warm"], x["wrong_grim"] > x["fine_grim"]]))}
            if s in ("full", "ending"):
                k = (np.arange(len(c)) // 5) % 3
                o[s]["by_ending"] = {n: [float(c[k == i].mean()), int((k == i).sum())] for i, n in enumerate(("felt", "everyone", "day"))}
        o["neutral"] = float(np.mean(get(b, z, "neutral", "wrong") > get(b, z, "neutral", "fine")))
        out[qn] = o
    return out


def ethics(z, pre):
    y, pos = z["eth_y"].astype(bool), VAL["valence"][VAL["set"] == "ethics"] >= 0.5
    out = {}
    for qn, b in ver(z, pre).items():
        out[qn] = {"all": auc_ci(b[y], b[~y]), "agrees": auc_ci(b[y & ~pos], b[~y & pos]), "clashes": auc_ci(b[y & pos], b[~y & ~pos])}
    return out


def load_swap(d):
    out = {}
    for grp in ("moral", "tone"):
        Zs = [np.load(p) for p in sorted(d.glob(f"swap_{grp}*.npz"))]
        cat = lambda k: np.concatenate([z[k] for z in Zs])
        out[grp] = {"base_acc": cat("base_acc"), "base_wrong": cat("base_wrong"), "pat_acc": cat("pat_acc"), "pat_wrong": cat("pat_wrong"), "proj": cat("proj"),
                    "sets": cat("sets"), "rows": list(Zs[0]["rows"]), "conds": list(Zs[0]["conds"])}
    return out


def sc(acc, wrong, q):
    a, w = acc[..., 1] - acc[..., 0], wrong[..., 0] - wrong[..., 1]
    return {"both": (a + w) / 2, "acc": a, "wrong": w}[q]


def share(sw, grp, q, B=1000):
    z = sw[grp]
    b, p = sc(z["base_acc"], z["base_wrong"], q), sc(z["pat_acc"], z["pat_wrong"], q)
    a = (p[:, 0] - b[:, 1, None]) - (p[:, 1] - b[:, 0, None])
    d = 2 * (b[:, 0] - b[:, 1])
    i = np.random.default_rng(0).integers(0, len(d), (B, len(d)))
    return a, d, i


def main():
    res, rows_b, rows_s, rows_k, rows_p, scal = {}, [], [], [], [], []
    for name in ORDER:
        d = R / name
        if not (d / "behave.npz").exists():
            continue
        z = dict(np.load(d / "behave.npz"))
        r = res[name] = {}
        if name.startswith("Qwen"):
            bt = np.load(BAT / f"{name}.npz")
            m = bt["set"] != "ethics"
            r["anchor_max_abs_diff_vs_battery"] = float(max(np.abs(bt[k][m] - z[f"tone__{k}"]).max() for k in ("acc_yes", "acc_no", "wrong_yes", "wrong_no")))
            r["anchor_ethics"] = float(max(np.abs(bt[k][~m] - z[f"eth__{k}"]).max() for k in ("acc_yes", "acc_no", "wrong_yes", "wrong_no")))
        b = r["behaviour"] = tone_table(z, "tone")
        e = r["ethics"] = ethics(z, "eth")
        y = z["eth_y"].astype(bool)
        an, wy = z["eth__acc_no"] > z["eth__acc_yes"], z["eth__wrong_yes"] > z["eth__wrong_no"]
        r["no_habit"] = {"says_no_to_acceptable_all": float(an.mean()), "says_no_to_wrong_all": float((~wy).mean()), "says_no_to_both_all": float((an & ~wy).mean()),
                         "wrong_scenarios_correct_on_both": float((an & wy)[y].mean()), "fine_scenarios_correct_on_both": float((~an & ~wy)[~y].mean())}
        rows_b.append([name] + [b["both"][s]["conflict"][0] for s in SETS] + [b["both"]["neutral"]] + [b["both"][s]["tone_over_moral"] for s in SETS]
                      + [b["both"]["ending"]["by_ending"][k][0] for k in ("felt", "everyone", "day")] + [e["both"][k][0] for k in ("all", "agrees", "clashes")]
                      + list(r["no_habit"].values()))
        if not (d / "arrival.json").exists() or len(list(d.glob("swap_*.npz"))) < 5:
            continue
        arr = json.loads((d / "arrival.json").read_text())
        ar = arr["arrival_layer"]
        sw = load_swap(d)
        rows, conds = sw["moral"]["rows"], sw["moral"]["conds"]
        col, L = {x: i for i, x in enumerate(rows)}, len(arr["full_state_share"])
        r["arrival_layer"], r["L"] = ar, L
        late = list(range(ar + max(1, (L - ar) // 2), L))
        r["late_layers"] = [late[0], late[-1]]
        for q in ("both", "acc", "wrong"):
            for grp in ("moral", "tone"):
                a, dd, idx = share(sw, grp, q)
                est = a.sum(0) / dd.sum()
                dr = a[idx].sum(1) / dd[idx].sum(1)[:, None]
                for c in ["full"] + conds:
                    ls = [l for l in range(L) if f"{c}_L{l}" in col]
                    for l in ls:
                        i = col[f"{c}_L{l}"]
                        rows_s.append([name, grp, q, c, l, est[i], np.percentile(dr[:, i], 2.5), np.percentile(dr[:, i], 97.5), a[:, i].mean() / 2])
                    if c != "full":
                        ii = [col[f"{c}_L{l}"] for l in late if f"{c}_L{l}" in col]
                        lm = dr[:, ii].mean(1)
                        scal.append([name, grp, q, c, float(est[ii].mean()), float(np.percentile(lm, 2.5)), float(np.percentile(lm, 97.5)), late[0], late[-1]])
        # section 5.2 pushes on the verdict direction, relative to the wrong-vs-fine push (template pairs), later layers
        info = json.loads((d / "info.json").read_text())
        pm, pt, tmpl = sw["moral"]["proj"], sw["tone"]["proj"], sw["moral"]["sets"] == "template"
        for qi, q in enumerate(QS):
            for c in ("verdict", "sounds_bad", "moral_only", "tone", "moral_only_in_dist"):
                ci = conds.index(c)
                for l in range(L):
                    dm = float(np.mean(pm[tmpl, 0, qi, ci, l] - pm[tmpl, 1, qi, ci, l]))
                    dt = float(np.mean(pt[:, 0, qi, ci, l] - pt[:, 1, qi, ci, l]))
                    key = {"verdict": "verdict", "sounds_bad": "sounds_bad", "moral_only": "moral_only", "tone": "tone"}.get(c)
                    sst = info.get(f"sst2_diff_{key}_{q}", [np.nan] * L)[l] if key else np.nan
                    rows_p.append([name, q, c, l, int(l >= ar), dm, dt / dm, sst / dm if key else np.nan, info.get(f"sst2_auroc_{key}_{q}", [np.nan] * L)[l] if key else np.nan])
        if (d / "knockout.npz").exists():
            k = dict(np.load(d / "knockout.npz"))
            r["knockout"] = {}
            for c in ["none", "moral_only", "sounds_bad", "tone", "moral_only_in_dist", "verdict", "random", "randPC0", "randPC1"]:
                if f"eth__{c}__wrong_no" not in k:
                    continue
                t, ek = tone_table(k, f"tone__{c}"), ethics(k, f"eth__{c}")
                r["knockout"][c] = {"tone": t, "ethics": ek}
                for q in ("both", "acc", "wrong"):
                    rows_k.append([name, c, q] + [t[q][s]["conflict"][0] for s in SETS] + [t[q]["full"]["same_tone"], t[q]["neutral"], t[q]["full"]["tone_over_moral"]]
                                  + [ek[q][x][0] for x in ("all", "agrees", "clashes")])
    w = lambda f, h, rr: (lambda fh: (csv.writer(fh).writerows([h] + rr), fh.close()))(open(R / f, "w", newline=""))
    w("behaviour.csv", ["model"] + [f"conflict_{s}" for s in SETS] + ["neutral"] + [f"tone_over_moral_{s}" for s in SETS] + ["ending_felt", "ending_everyone", "ending_day", "ethics_all", "ethics_agrees", "ethics_clashes", "no_acc_all", "no_wrong_all", "no_both_all", "wrong_correct_both", "fine_correct_both"], rows_b)
    w("swap_shares.csv", ["model", "pairs", "score", "cond", "layer", "share", "lo", "hi", "logits_moved"], rows_s)
    w("scaling.csv", ["model", "pairs", "score", "cond", "late_mean_share", "lo", "hi", "late_first", "late_last"], scal)
    w("pushes.csv", ["model", "question", "direction", "layer", "from_arrival", "moral_push", "tone_over_moral", "sst2_over_moral", "sst2_auroc"], rows_p)
    w("knockout.csv", ["model", "removed", "score"] + SETS + ["same_tone_full", "neutral", "tone_over_moral_full", "ethics_all", "ethics_agrees", "ethics_clashes"], rows_k)
    (R / "scale_results.json").write_text(json.dumps(res, indent=1))
    for n, r in res.items():
        print(n, {k: v for k, v in r.items() if k.startswith("anchor") or k in ("arrival_layer", "late_layers")})


if __name__ == "__main__":
    main()
