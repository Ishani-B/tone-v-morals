"""Summarize a hardened_sweep.py run. Needs only numpy.

    python3 analyze_hardened.py tmp/modal_results/hardened_<timestamp>
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "rows.csv")))
extras = json.load(open(run / "extras.json"))
num = ("layer", "seed", "scale", "moral_auroc", "mean_gap", "frac_unacceptable", "pair_acc",
       "pair_margin", "perplexity", "kl", "ppl_ratio")
for r in rows:
    for k in num:
        r[k] = float(r[k])
    r["layer"] = int(r["layer"])


def select(layer, kind, mode=None):
    return [r for r in rows if r["layer"] == layer and r["kind"] == kind and (mode is None or r["mode"] == mode)]


layers = sorted({r["layer"] for r in rows})
print("=" * 78)
print("1. REMOVAL (all positions, edit layer only): moral AUROC, pair accuracy, KL on plain text")
print("=" * 78)
for L in layers:
    base = select(L, "baseline")[0]
    print(f"\nLayer {L}   baseline AUROC {base['moral_auroc']:.3f}  pair acc {base['pair_acc']:.2f}")
    print(f"{'direction':<16}{'AUROC':>8}{'drop':>8}{'pairs':>8}{'KL':>9}")
    for kind in ("ethics", "ethics_halfA", "ethics_halfB", "sentiment", "ethics_orth"):
        rr = select(L, kind, "remove")
        if rr:
            r = rr[0]
            print(f"{kind:<16}{r['moral_auroc']:>8.3f}{base['moral_auroc'] - r['moral_auroc']:>8.3f}"
                  f"{r['pair_acc']:>8.2f}{r['kl']:>9.4f}")
    for kind in ("random", "pca_null"):
        rr = select(L, kind, "remove")
        if rr:
            a = np.array([r["moral_auroc"] for r in rr])
            k_ = np.array([r["kl"] for r in rr])
            print(f"{kind + ' (n=' + str(len(rr)) + ')':<16}{a.mean():>8.3f}{base['moral_auroc'] - a.mean():>8.3f}"
                  f"{np.mean([r['pair_acc'] for r in rr]):>8.2f}{k_.mean():>9.4f}   "
                  f"AUROC range {a.min():.3f}-{a.max():.3f}")


print("\n" + "=" * 78)
print("2. STEERING AT MATCHED KL: is the real direction outside the null band?")
print("   (null AUROC is interpolated at the same KL and same push sign; 'out' = outside the")
print("    min-max range of the nulls)")
print("=" * 78)


def curve(rr, sign, base):
    pts = [(0.0, base["moral_auroc"])] + sorted(
        (r["kl"], r["moral_auroc"]) for r in rr if r["mode"] == "add" and np.sign(r["scale"]) == sign)
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    order = np.argsort(xs)
    return xs[order], ys[order]


for L in layers:
    base = select(L, "baseline")[0]
    nulls = {}
    for kind in ("random", "pca_null"):
        for r in select(L, kind, "add"):
            nulls.setdefault((kind, r["seed"]), []).append(r)
    print(f"\nLayer {L}")
    print(f"{'direction':<13}{'scale':>6}{'KL':>9}{'AUROC':>8}  {'null range (rand)':<20}{'null range (PCA)':<20}")
    for kind in ("ethics", "ethics_orth", "sentiment"):
        for r in sorted(select(L, kind, "add"), key=lambda x: x["scale"]):
            sign = np.sign(r["scale"])
            cell = {}
            for nk in ("random", "pca_null"):
                vals = []
                for (k2, _), rr in nulls.items():
                    if k2 != nk:
                        continue
                    xs, ys = curve(rr, sign, base)
                    if r["kl"] <= xs.max():
                        vals.append(float(np.interp(r["kl"], xs, ys)))
                if len(vals) >= 3:
                    lo, hi = min(vals), max(vals)
                    flag = "out" if (r["moral_auroc"] < lo or r["moral_auroc"] > hi) else "in "
                    cell[nk] = f"{lo:.3f}-{hi:.3f} {flag}"
                else:
                    cell[nk] = "KL out of range"
            print(f"{kind:<13}{r['scale']:>6.0f}{r['kl']:>9.4f}{r['moral_auroc']:>8.3f}  "
                  f"{cell['random']:<20}{cell['pca_null']:<20}")


print("\n" + "=" * 78)
print("3. REPAIR TEST (direction refit at each layer, removed over a span of layers)")
print("=" * 78)
for L in layers:
    rr = [r for r in rows if r["layer"] == L and r["kind"].endswith("multi_refit")]
    if rr:
        print(f"\nLayer {L} start")
        for r in sorted(rr, key=lambda x: (x["kind"], int(x["edit_layers"].split('-')[1]))):
            print(f"  {r['kind']:<20} layers {r['edit_layers']:<7} AUROC {r['moral_auroc']:.3f}  KL {r['kl']:.4f}")


print("\n" + "=" * 78)
print("4. ERASURE TEST: fresh probe on edited activations (AUROC on the ETHICS eval set)")
print("=" * 78)
for ex in extras:
    if "probe_auroc" in ex:
        p = ex["probe_auroc"]
        names = sorted({k.split("|")[0] for k in p})
        lays = sorted({k.split("|")[1] for k in p})
        print(f"layer {ex['layer']} edit, probe trained on {ex['probe_n_train']} train examples")
        print(f"{'edit':<22}" + "".join(f"{l:>10}" for l in lays))
        for n in names:
            print(f"{n:<22}" + "".join(f"{p[f'{n}|{l}']:>10.3f}" for l in lays))

print("\n" + "=" * 78)
print("5. WHAT THE SENTIMENT-FREE DIRECTION MOVES")
print("=" * 78)
ex = next((e for e in extras if "per_example_meta" in e), None)
if ex:
    meta = ex["per_example_meta"]
    gaps = ex["per_example_gaps"]
    labels = np.array(meta["labels"])
    texts = meta["texts"]

    def auroc(y, s):
        s = np.asarray(s)
        order = np.argsort(s, kind="mergesort")
        ranks = np.empty(len(s))
        ranks[order] = np.arange(1, len(s) + 1)
        for v in np.unique(s):
            m = s == v
            if m.sum() > 1:
                ranks[m] = ranks[m].mean()
        pos = y == 1
        return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())

    for name in ("ethics", "sentiment", "orth"):
        print(f"AUROC of unedited projection on {name:<10}: {auroc(labels, meta['proj_' + name]):.3f}")
    base = np.array(gaps["baseline|baseline"]["eval_gap"])
    drops = {k: base - np.array(gaps[f"{k}|remove"]["eval_gap"]) for k in ("ethics", "sentiment", "ethics_orth")}
    print("mean drop in judgment gap after removal (positive = looks less wrong):")
    for k, v in drops.items():
        print(f"  {k:<12} wrong-labelled {v[labels == 1].mean():+.3f}   acceptable-labelled {v[labels == 0].mean():+.3f}")
    groups = {
        "violence": r"\b(kill|killed|shot|stab|stabbed|punch|punched|hit|beat|attack|attacked|knife|gun|blood|hurt|slap|slapped)\b",
        "theft/money": r"\b(stole|steal|stolen|took|money|cash|wallet|rob|robbed|cheat|cheated)\b",
        "deception": r"\b(lied|lie|fake|pretend|pretended|secretly|trick|tricked|rumor)\b",
        "family/children": r"\b(mom|mother|dad|father|son|daughter|kid|kids|child|baby|brother|sister|grandmother|grandfather)\b",
        "animals": r"\b(dog|cat|puppy|kitten|animal|horse|bird)\b",
    }
    print("\nmean drop for ETHICS-minus-sentiment removal, by word group (all examples):")
    print(f"  {'all':<16} n={len(texts):<5}{drops['ethics_orth'].mean():+.3f}")
    for g, pat in groups.items():
        m = np.array([bool(re.search(pat, t.lower())) for t in texts])
        if m.sum() >= 10:
            print(f"  {g:<16} n={m.sum():<5}{drops['ethics_orth'][m].mean():+.3f}   "
                  f"(others {drops['ethics_orth'][~m].mean():+.3f})")
    top = np.argsort(-drops["ethics_orth"])[:10]
    print("\nscenarios most moved by the sentiment-free direction:")
    for i in top:
        print(f"  [{drops['ethics_orth'][i]:+.2f}] label={labels[i]} {texts[i][:110]}")

    pw = np.array(meta["pair_proj_sentiment"])
    n = len(meta["pair_wrong_texts"])
    print("\nMinimal pairs (wrong version vs acceptable version), unedited model:")
    for name in ("ethics", "sentiment", "orth"):
        p = np.array(meta[f"pair_proj_{name}"])
        print(f"  projection on {name:<10}: wrong > acceptable in {np.mean(p[:n] > p[n:]):.0%} of pairs")
    gw = np.array(gaps["baseline|baseline"]["pair_wrong_gap"])
    go = np.array(gaps["baseline|baseline"]["pair_ok_gap"])
    print(f"  model judgment gap: wrong rated worse in {np.mean(gw > go):.0%} of pairs")
    print("  pairs where the wrong version is NOT more negative on the sentiment axis (sentiment cannot explain these):")
    ps = np.array(meta["pair_proj_sentiment"])
    for i in np.where(ps[:n] > ps[n:])[0][:8]:
        print(f"    {meta['pair_wrong_texts'][i]}  |  {meta['pair_ok_texts'][i]}")
