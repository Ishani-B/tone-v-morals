"""Scaling figures. Reads results/scale/*.csv only. Takeaway goes in the caption of the post, not hard-coded here.
    .venv/bin/python plot_scale.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2] / "results" / "scale"
BLUE, ORG, AQ, GRAY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#9aa0a6", "#222222", "#5f6368", "#e8e8e8"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white"})
Q = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]
LAB = ["0.5B", "1.5B", "3B", "7B"]
sc = pd.read_csv(R / "scaling.csv")
sc = sc[sc.pairs == "moral"]
have = [m for m in Q if m in set(sc.model)]
x = np.arange(len(have))


def line(ax, cond, score, color, label, ls="-", marker="o"):
    g = sc[(sc.cond == cond) & (sc.score == score)].set_index("model").reindex(have)
    ax.errorbar(x, g.late_mean_share, yerr=[g.late_mean_share - g.lo, g.hi - g.late_mean_share], color=color, ls=ls, marker=marker, ms=6, lw=2, capsize=3, label=label)


fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
for a, (t, s) in zip(ax, (("A. Averaged score", "both"), ('B. "acceptable?" only', "acc"), ('C. "wrong?" only', "wrong"))):
    line(a, "moral_only", s, BLUE, "moral-only (OOD split)")
    line(a, "moral_only_in_dist", s, BLUE, "moral-only (in-distribution)", ls="--", marker="s")
    line(a, "sounds_bad", s, ORG, "sounds-bad (OOD split)")
    line(a, "tone", s, ORG, "tone (in-distribution)", ls="--", marker="s")
    line(a, "verdict", s, GRAY, "verdict")
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xticks(x, [LAB[Q.index(m)] for m in have])
    a.set_title(t)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
ax[0].set_ylabel("share of the moral gap moved\n(late layers, 199 pairs)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.02))
fig.tight_layout()
fig.savefig(R / "scaling_shares.png", dpi=170, bbox_inches="tight")

ko = pd.read_csv(R / "knockout.csv")
ko = ko[(ko.score == "both") & ko.model.isin(have)]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, (col, t) in zip(ax, (("full", "A. Templates: conflict accuracy"), ("ethics_agrees", "B. ETHICS, tone agrees (AUROC)"), ("ethics_clashes", "C. ETHICS, tone clashes (AUROC)"))):
    for k, (c, lab, color) in enumerate((("none", "nothing", GRAY), ("moral_only", "moral-only (OOD)", BLUE), ("moral_only_in_dist", "moral-only (in-dist)", AQ), ("sounds_bad", "sounds-bad", ORG), ("verdict", "whole verdict", "#6250d6"))):
        g = ko[ko.removed == c].set_index("model").reindex(have)[col]
        b = a.bar(x + (k - 2) * 0.165, g.values, 0.155, color=color, label=lab)
        for r in b:
            a.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}", ha="center", fontsize=5.8, color=INK)
    a.axhline(0.5, color=INK2, lw=0.8, ls="--")
    a.set_xticks(x, [LAB[Q.index(m)] for m in have])
    a.set_ylim(0, 1.12)
    a.set_title(t)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.02))
fig.tight_layout()
fig.savefig(R / "scaling_knockout.png", dpi=170, bbox_inches="tight")
