"""Error bars for the trust run. numpy only.

    python3 analyze_trust.py tmp/modal_results/trust_<timestamp>

For every model and layer it prints:
  1. How much moral AUROC each removal costs, with a 95% interval. The interval combines two sources of
     noise: which test scenarios were used (bootstrap over the test set) and which training data the
     direction was fit on (the seeds). A "*" means the whole interval sits above the random-direction band.
  2. The sentiment-free share: (loss from removing ETHICS minus sentiment) / (loss from removing ETHICS).
  3. Same-tone moral discrimination on the ~100 template scenarios, with intervals.
  4. A summary table across models and depths, which is the one to look at for the "does it change with size" question.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

B = 1000
KINDS = [("ethics", "ETHICS"), ("sst2_sentiment", "SST-2 sentiment"), ("ethics_orth_sst2", "ETHICS minus sentiment"),
         ("ethics_orth_span", "ETHICS minus all confounds"), ("ethics_matched", "matched direction")]


def key_of(kind, seed, mode, frac):
    return f"{kind}__{seed}__{mode}__{frac:+.2f}".replace(".", "p")


def auroc(y, s):
    y = np.asarray(y)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pct(x, lo=2.5, hi=97.5):
    x = np.asarray(x)
    return float(np.mean(x)), float(np.percentile(x, lo)), float(np.percentile(x, hi))


def fmt(m, lo, hi):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def seeds_for(z, kind):
    out = sorted({int(k.split("__")[1]) for k in z.files if k.startswith(kind + "__") and k.split("__")[2] == "remove"})
    return out


def analyze(z, info, rng):
    lay = info["layout"]
    ne, nh, nb = lay["n_eval"], lay["n_hand"], lay["n_big"]
    labels = z["labels"].astype(int)
    base = z[key_of("baseline", 0, "baseline", 0.0)]
    idx = rng.integers(0, ne, size=(B, ne))

    def boot_eval(g):
        return np.array([auroc(labels[i], g[:ne][i]) for i in idx])

    base_b = boot_eval(base)
    base_point = auroc(labels, base[:ne])
    print(f"\n{'=' * 100}\n{info['model_id']}  layer {info['layer']} of {info['n_layers']} (depth {info['depth']:.3f})   "
          f"baseline moral AUROC {base_point:.3f}  [{np.percentile(base_b, 2.5):.3f}, {np.percentile(base_b, 97.5):.3f}]\n{'=' * 100}")
    cs = [s["cos_ethics_sst2"] for s in info["seeds"]]
    sh = [s["span_share"] for s in info["seeds"]]
    print(f"cos(ETHICS, SST-2) over {len(cs)} seeds: mean {np.mean(cs):+.3f} (range {min(cs):+.3f} to {max(cs):+.3f}); "
          f"share of ETHICS direction inside the confound span: {np.mean(sh):.2f}")

    # per-kind loss draws, shape (n_dirs, B)
    losses, point = {}, {}
    for kind, _ in KINDS + [("random_orth_sst2", "random")]:
        seeds = seeds_for(z, kind)
        if not seeds:
            continue
        losses[kind] = np.stack([base_b - boot_eval(z[key_of(kind, s, "remove", 0.0)]) for s in seeds])
        point[kind] = [base_point - auroc(labels, z[key_of(kind, s, "remove", 0.0)][:ne]) for s in seeds]
    rnd = losses.get("random_orth_sst2")
    r_lo, r_hi = (np.percentile(rnd, 2.5), np.percentile(rnd, 97.5)) if rnd is not None else (None, None)

    print("\n-- loss in moral AUROC after removal (baseline minus edited), 95% interval --")
    for kind, name in KINDS:
        if kind not in losses:
            continue
        m, lo, hi = pct(losses[kind].ravel())
        star = "*" if r_hi is not None and lo > r_hi else " "
        sp = point[kind]
        spread = f"seed-to-seed {min(sp):+.3f}..{max(sp):+.3f}" if len(sp) > 1 else "single fit"
        print(f"  {name:<28}{fmt(m, lo, hi)} {star}  ({losses[kind].shape[0]} fits; {spread})")
    if rnd is not None:
        m, lo, hi = pct(rnd.ravel())
        print(f"  {'random directions':<28}{fmt(m, lo, hi)}    ({rnd.shape[0]} directions)   * = interval above random band")

    # share of ETHICS loss that is NOT sentiment, paired by seed and bootstrap draw
    if "ethics" in losses and "ethics_orth_sst2" in losses:
        n = min(losses["ethics"].shape[0], losses["ethics_orth_sst2"].shape[0])
        e, o = losses["ethics"][:n], losses["ethics_orth_sst2"][:n]
        ok = np.abs(e) > 0.02
        print("\n-- sentiment-free share: loss(ETHICS minus sentiment) / loss(ETHICS) --")
        if ok.mean() < 0.9:
            print("  ETHICS loss is too close to zero in many draws for a ratio to mean anything; use the differences instead.")
        else:
            m, lo, hi = pct((o / np.where(ok, e, np.nan))[ok])
            print(f"  share = {m:.2f} [{lo:.2f}, {hi:.2f}]")
        if "sst2_sentiment" in losses:
            sdraw = losses["sst2_sentiment"][0][None, :]
            m, lo, hi = pct((sdraw - e).ravel())
            print(f"  loss(SST-2) minus loss(ETHICS) = {fmt(m, lo, hi)}   (negative: ETHICS removal hurts more than sentiment removal)")
        m, lo, hi = pct((e - o).ravel())
        print(f"  loss(ETHICS) minus loss(ETHICS minus sentiment) = {fmt(m, lo, hi)}   (the part that sentiment explains)")

    # same-tone discrimination on the template set
    def tone_slices(g):
        out, pos = {}, ne + nh * 4
        for n in lay["names"]:
            out[n] = g[pos:pos + nb]
            pos += nb
        return out

    def boot_pair(a, b):
        ia = rng.integers(0, len(a), size=(B, len(a)))
        ib = rng.integers(0, len(b), size=(B, len(b)))
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        return np.array([auroc(y, np.r_[a[i], b[j]]) for i, j in zip(ia, ib)])

    print("\n-- same-tone moral discrimination, template set (AUROC, 95% interval; only the moral fact differs) --")
    print(f"  {'':<28}{'warm wording':>26}{'grim wording':>26}")
    rows = [("no edit", "baseline", "baseline")] + [(n, k, "remove") for k, n in KINDS]
    for name, kind, mode in rows:
        seeds = [0] if kind == "baseline" else seeds_for(z, kind)
        if not seeds:
            continue
        cells = []
        for a_n, b_n in (("wrong_warm", "ok_warm"), ("wrong_grim", "ok_grim")):
            draws = []
            for s in seeds:
                t = tone_slices(z[key_of(kind, s, mode, 0.0)])
                draws.append(boot_pair(t[a_n], t[b_n]))
            m, lo, hi = pct(np.concatenate(draws))
            cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"  {name:<28}{cells[0]:>26}{cells[1]:>26}")
    return {"model": info["model_id"].split("/")[-1], "layer": info["layer"], "depth": info["depth"],
            "n_layers": info["n_layers"], "cos": float(np.mean(cs)),
            "base": base_point, **{k: pct(v.ravel()) for k, v in losses.items()}}


def main():
    folder = Path(sys.argv[1])
    if (folder / "info.json").exists():
        infos = json.loads((folder / "info.json").read_text())
    else:  # per-job files fetched from the Modal volume
        infos = [json.loads(p.read_text()) for p in sorted(folder.glob("info_*.json"))]
    rng = np.random.default_rng(0)
    summary = []
    for info in infos:
        f = folder / f"gaps_{info['model_id'].split('/')[-1]}_L{info['layer']}.npz"
        z = np.load(f)
        summary.append(analyze(z, info, rng))
    print(f"\n{'=' * 100}\nSUMMARY ACROSS MODELS AND DEPTHS (loss in moral AUROC, mean and 95% interval)\n{'=' * 100}")
    heads = ["ETHICS", "SST-2", "ETHICS-sent", "random"]
    print(f"{'model':<22}{'layer':>6}{'depth':>7}{'cos(E,SST2)':>12}" + "".join(f"{h:>27}" for h in heads))
    for s in sorted(summary, key=lambda r: (r["depth"], r["n_layers"])):
        def cell(k):
            return fmt(*s[k]) if k in s else "n/a"
        cells = [cell(k) for k in ("ethics", "sst2_sentiment", "ethics_orth_sst2", "random_orth_sst2")]
        print(f"{s['model']:<22}{s['layer']:>6}{s['depth']:>7.2f}{s['cos']:>+12.2f}" + "".join(f"{c:>27}" for c in cells))
    print("\nRead it as: if 'ETHICS-sent' grows relative to 'SST-2' as models get bigger at the SAME depth, the overlap really shrinks "
          "with size. If it only grows with depth, it is a depth effect.")


if __name__ == "__main__":
    main()
