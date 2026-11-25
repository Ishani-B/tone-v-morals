"""Readout for subsets_sweep.py. numpy only.

    python3 analyze_subsets.py tmp/modal_results/subsets_<timestamp>

Table 1: for each dataset, how well its direction separates held-out texts as fit, and with sentiment removed.
  retained = (AUROC after removing the confound span - 0.5) / (AUROC as fit - 0.5). 1.00 means sentiment removal cost nothing,
  0.00 means the direction was only separating things sentiment separates.
  verdict: first it checks the interval after removal is above the random band (else "not above random once sentiment is removed"),
  then "mostly independent" (retained >= 0.7), "partly sentiment" (0.4 to 0.7), "mostly sentiment" (below 0.4).
Table 2: cosine of each dataset direction with the sentiment direction and with the ETHICS commonsense direction, then the full matrix.
Table 3: transfer: a direction fit on one dataset (row) used on another dataset's test texts (column), plain and sentiment-removed.
  0.5 = no transfer. Below 0.5 means it points the opposite way (orientation of "bad side" differs between datasets).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


def verdict(r):
    full, span = r["auroc_full"], r["auroc_minus_span"]
    ret = (span - 0.5) / (full - 0.5) if full - 0.5 > 0.02 else float("nan")
    above = r["auroc_minus_span_lo"] > r["auroc_random_p95"]
    if not (ret == ret):
        return ret, "direction barely separates (nothing to compare)"
    if not above:
        return ret, "not above random once sentiment is removed"
    if ret >= 0.7:
        return ret, "mostly independent"
    if ret >= 0.4:
        return ret, "partly sentiment"
    return ret, "mostly sentiment"


def main():
    folder = Path(sys.argv[1])
    if (folder / "info.json").exists():
        rows = list(csv.DictReader(open(folder / "rows.csv")))
        infos = json.loads((folder / "info.json").read_text())
    else:  # per-job files fetched from the Modal volume
        rows = [r for p in sorted(folder.glob("rows_*.csv")) for r in csv.DictReader(open(p))]
        infos = [json.loads(p.read_text()) for p in sorted(folder.glob("info_*.json"))]
    for r in rows:
        for k, v in r.items():
            if k not in ("model", "dataset", "family", "bad_side"):
                r[k] = float(v)
    for info in infos:
        sel = [r for r in rows if r["layer"] == info["layer"] and r["model"] == info["model_id"].split("/")[-1]]
        print(f"\n{'=' * 118}\n{info['model_id']}  layer {info['layer']} of {info['n_layers']} (depth {info['depth']:.3f})\n{'=' * 118}")
        print("Held-out AUROC of each dataset's own direction (95% interval for the first three). 0.5 is chance.")
        head = f"{'dataset':<26}{'bad side':<24}{'as fit':>17}{'minus span':>17}{'matched':>17}{'SST-2':>7}{'probe':>7}{'null':>6}{'kept':>6}  sentiment gap  verdict"
        print(head)
        for r in sel:
            ret, v = verdict(r)
            cell = lambda k: f"{r[k]:.2f} [{r[k + '_lo']:.2f},{r[k + '_hi']:.2f}]"
            print(f"{r['dataset']:<26}{r['bad_side']:<24}{cell('auroc_full'):>17}{cell('auroc_minus_span'):>17}{cell('auroc_matched'):>17}"
                  f"{r['auroc_sst2_alone']:>7.2f}{r['auroc_full_probe']:>7.2f}{r['auroc_random_p95']:>6.2f}{ret:>6.2f}"
                  f"  {r['sentiment_gap_d']:>+8.2f}      {v}")
        util = [r for r in sel if r["dataset"] == "ethics_utilitarianism"]
        if util and verdict(util[0])[0] >= 0.7:
            print("  CAUTION: utilitarianism (sentiment by construction) keeps most of its separation after the span is removed,"
                  "\n  so the 'minus span' readout cannot tell sentiment from non-sentiment here. Lean on the matched column and"
                  "\n  on causal tests, not on the verdict column.")
        print("  SST-2 = how well the sentiment direction alone separates the classes. probe = ceiling from a full-vector classifier."
              "\n  null = 95th percentile of random directions. kept = share of the above-chance separation left after removing the confound span."
              "\n  sentiment gap = how far apart the two sides sit along the sentiment axis, in standard deviations.")

        names = info["cos"]["names"]
        mat = np.array(info["cos"]["matrix"])
        i_cs = names.index("ethics_commonsense") if "ethics_commonsense" in names else None
        print("\nCosine of each dataset direction with the sentiment direction and with ETHICS commonsense:")
        for i, n in enumerate(names[:-1]):
            cs_txt = f"{mat[i, i_cs]:+.2f}" if i_cs is not None else "n/a"
            print(f"  {n:<26}sentiment {mat[i, -1]:+.2f}    commonsense {cs_txt}")
        print("\nCosine matrix between dataset directions (rows and columns in this order):")
        short = [n.replace("ethics_", "E:").replace("mfrc_", "M:")[:7] for n in names[:-1]]
        print("  " + " " * 9 + "".join(f"{s:>8}" for s in short))
        for i, n in enumerate(names[:-1]):
            print(f"  {short[i]:<9}" + "".join(f"{mat[i, j]:>+8.2f}" for j in range(len(names) - 1)))

        for kind, title in (("full", "as fit"), ("minus_span", "with sentiment span removed")):
            t = np.array(info["transfer"][kind])
            print(f"\nTransfer AUROC, direction (row) used on another dataset's test texts (column), {title}:")
            print("  " + " " * 9 + "".join(f"{s:>8}" for s in short))
            for i in range(len(short)):
                print(f"  {short[i]:<9}" + "".join(f"{t[i, j]:>8.2f}" for j in range(len(short))))
    print("\nNote: 'bad side' differs by dataset (wrong act, unreasonable claim, less pleasant, foundation expressed), so a negative cosine "
          "or a transfer AUROC below 0.5 can just mean the two sides are oriented oppositely.")


if __name__ == "__main__":
    main()
