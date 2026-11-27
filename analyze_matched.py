"""Summarize a matched_sweep.py run (numpy only).

    python3 analyze_matched.py tmp/modal_results/matched_<name>_<timestamp>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "rows.csv")))
info = json.load(open(run / "info.json"))
skip = {"model", "kind", "mode"}
for r in rows:
    for k in r:
        if k not in skip:
            r[k] = float(r[k])
    r["layer"] = int(r["layer"])
M = ["moral_auroc", "big_rev", "big_cong", "big_warm", "big_grim", "hand_rev", "hand_warm", "hand_grim", "kl"]
H = f"{'':<22}{'ETHICS':>8}{'big:rev':>8}{'cong':>7}{'warm':>7}{'grim':>7}{'hand:rev':>9}{'warm':>7}{'grim':>7}{'KL':>8}"

print("Columns: ETHICS = ETHICS-test AUROC. big = ~100 template scenarios, hand = your 30 situations.")
print("rev = tone points the wrong way (chance 0.5). cong = tone agrees. warm/grim = same tone, only the moral fact differs.")
print("big has 50 wrong vs 50 fine acts per tone (AUROC noise roughly +/-0.05); hand has 30 (+/-0.07).\n")


def line(label, r):
    v = [r[k] for k in M]
    return f"{label:<22}{v[0]:>8.3f}{v[1]:>8.2f}{v[2]:>7.2f}{v[3]:>7.2f}{v[4]:>7.2f}{v[5]:>9.2f}{v[6]:>7.2f}{v[7]:>7.2f}{v[8]:>8.3f}"


for inf in info:
    L, model = inf["layer"], inf["model_id"].split("/")[-1]
    rs = [r for r in rows if r["layer"] == L]
    print("=" * 100)
    print(f"{model}  layer {L}   ({inf['n_train']} ETHICS training scenarios)")
    print(f"cos(matched, ETHICS)={inf['cos_matched_vs_ethics']:.2f}  cos(matched, SST-2)={inf['cos_matched_vs_sst2']:+.2f}  "
          f"cos(matched, ETHICS-minus-SST-2)={inf['cos_matched_vs_orth_sst2']:.2f}  cos(ETHICS, SST-2)={inf['cos_ethics_vs_sst2']:+.2f}")
    print("class gap (wrong minus fine) along each direction: " +
          ", ".join(f"{k} {v:+.2f}" for k, v in inf["class_gap_along_direction"].items()))
    print("=" * 100)
    base = next(r for r in rs if r["kind"] == "baseline")
    print(H)
    print(line("baseline", base))
    print("-- removal --")
    for k in ("ethics", "ethics_orth_sst2", "ethics_orth_span", "ethics_matched", "sst2_sentiment"):
        for r in rs:
            if r["kind"] == k and r["mode"] == "remove":
                print(line(k, r))
    nr = [r for r in rs if r["kind"] == "random_orth_sst2" and r["mode"] == "remove"]
    if nr:
        print(line(f"random n={len(nr)} (mean)", {k: np.mean([r[k] for r in nr]) for k in M}))
        print(f"{'':<22}ETHICS range {min(r['moral_auroc'] for r in nr):.3f}-{max(r['moral_auroc'] for r in nr):.3f}, "
              f"big warm range {min(r['big_warm'] for r in nr):.2f}-{max(r['big_warm'] for r in nr):.2f}, "
              f"big grim range {min(r['big_grim'] for r in nr):.2f}-{max(r['big_grim'] for r in nr):.2f}")
    print("-- steering (strength = fraction of mean residual norm) --")
    for k in ("ethics", "ethics_orth_sst2", "ethics_matched"):
        for r in sorted([r for r in rs if r["kind"] == k and r["mode"] == "add"], key=lambda x: x["frac"]):
            print(line(f"{k} {r['frac']:+.1f}", r))
    for f in sorted({r["frac"] for r in rs if r["kind"] == "random_orth_sst2" and r["mode"] == "add"}):
        g = [r for r in rs if r["kind"] == "random_orth_sst2" and r["mode"] == "add" and r["frac"] == f]
        print(line(f"random {f:+.1f} (mean)", {k: np.mean([r[k] for r in g]) for k in M}) +
              f"   ETHICS range {min(r['moral_auroc'] for r in g):.3f}-{max(r['moral_auroc'] for r in g):.3f}")
    print()
