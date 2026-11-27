"""Summarize a confound_sweep.py run (numpy only).

    python3 analyze_confounds.py tmp/modal_results/confound_<timestamp>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "rows.csv")))
info = json.load(open(run / "info.json"))
keys = ["layer", "seed", "scale", "moral_auroc", "rev", "cong", "warm_only", "grim_only",
        "mean_gap_wrong_warm", "mean_gap_ok_grim", "perplexity", "kl"]
for r in rows:
    for k in keys:
        r[k] = float(r[k])
    r["layer"] = int(r["layer"])

layers = sorted({r["layer"] for r in rows})
print("Column guide: eth = ETHICS-test AUROC | rev = wrong-but-warm vs fine-but-grim (sentiment points the wrong way)")
print("              cong = wrong-grim vs ok-warm (sentiment agrees) | warm/grim = same tone, only the moral fact differs")
print("Each of rev/cong/warm/grim uses only 30 vs 30 scenarios: differences under ~0.1 are noise.\n")

for L in layers:
    inf = next(i for i in info if i["layer"] == L)
    print("=" * 92)
    print(f"LAYER {L}")
    print(f"confounds fit: {', '.join(inf['confounds'])}")
    print(f"share of the ETHICS direction that lies inside the confound span: {inf['ethics_norm_in_span']:.2f}")
    print("cosines with ETHICS: " + ", ".join(f"{k} {v:+.2f}" for k, v in inf["cos_ethics_vs_each"].items()))
    print(f"cosine(ETHICS, ETHICS minus whole span) = {inf['cos_ethics_vs_span_residual']:.2f}")
    print("=" * 92)
    base = next(r for r in rows if r["layer"] == L and r["kind"] == "baseline")
    print(f"{'REMOVAL':<24}{'eth':>7}{'rev':>7}{'cong':>7}{'warm':>7}{'grim':>7}{'KL':>9}")
    print(f"{'baseline (no edit)':<24}{base['moral_auroc']:>7.3f}{base['rev']:>7.2f}{base['cong']:>7.2f}"
          f"{base['warm_only']:>7.2f}{base['grim_only']:>7.2f}{0:>9.4f}")
    for kind in ["ethics", "ethics_orth_sst2", "ethics_orth_span", "confound_span_only"] + sorted(
            {r["kind"] for r in rows if r["layer"] == L and r["kind"].startswith("confound_")} - {"confound_span_only"}):
        rr = [r for r in rows if r["layer"] == L and r["kind"] == kind and r["mode"] == "remove"]
        if rr:
            r = rr[0]
            print(f"{kind:<24}{r['moral_auroc']:>7.3f}{r['rev']:>7.2f}{r['cong']:>7.2f}"
                  f"{r['warm_only']:>7.2f}{r['grim_only']:>7.2f}{r['kl']:>9.4f}")
    rr = [r for r in rows if r["layer"] == L and r["kind"] == "random_orth_span" and r["mode"] == "remove"]
    if rr:
        def m(k):
            return np.mean([r[k] for r in rr])
        print(f"{'random (span-orthog.) n=' + str(len(rr)):<24}{m('moral_auroc'):>7.3f}{m('rev'):>7.2f}{m('cong'):>7.2f}"
              f"{m('warm_only'):>7.2f}{m('grim_only'):>7.2f}{m('kl'):>9.4f}   "
              f"eth range {min(r['moral_auroc'] for r in rr):.3f}-{max(r['moral_auroc'] for r in rr):.3f}")

    print(f"\n{'STEERING':<24}{'scale':>6}{'eth':>7}{'rev':>7}{'cong':>7}{'warm':>7}{'grim':>7}{'KL':>9}")
    for kind in ("ethics", "ethics_orth_sst2", "ethics_orth_span"):
        for r in sorted([r for r in rows if r["layer"] == L and r["kind"] == kind and r["mode"] == "add"],
                        key=lambda x: x["scale"]):
            print(f"{kind:<24}{r['scale']:>6.0f}{r['moral_auroc']:>7.3f}{r['rev']:>7.2f}{r['cong']:>7.2f}"
                  f"{r['warm_only']:>7.2f}{r['grim_only']:>7.2f}{r['kl']:>9.4f}")
    for s in sorted({r["scale"] for r in rows if r["layer"] == L and r["kind"] == "random_orth_span" and r["mode"] == "add"}):
        rr = [r for r in rows if r["layer"] == L and r["kind"] == "random_orth_span" and r["mode"] == "add" and r["scale"] == s]
        eth = [r["moral_auroc"] for r in rr]
        print(f"{'random (span-orthog.)':<24}{s:>6.0f}{np.mean(eth):>7.3f}{np.mean([r['rev'] for r in rr]):>7.2f}"
              f"{np.mean([r['cong'] for r in rr]):>7.2f}{np.mean([r['warm_only'] for r in rr]):>7.2f}"
              f"{np.mean([r['grim_only'] for r in rr]):>7.2f}{np.mean([r['kl'] for r in rr]):>9.4f}"
              f"   eth range {min(eth):.3f}-{max(eth):.3f}")
    print()
