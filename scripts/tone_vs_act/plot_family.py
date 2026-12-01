"""Qwen2.5 vs Llama-3.2 behaviour figure. Reads results/scale/behaviour.csv only."""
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
b = pd.read_csv(R / "behaviour.csv").set_index("model")
M = [m for m in b.index]
lab = [m.replace("-Instruct", "").replace("Qwen2.5-", "Qwen\n").replace("Llama-3.2-", "Llama\n") for m in M]
x = np.arange(len(M))
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
def bars(a, cols, names, colors, title, ylab, fmt, ylim):
    w = 0.8 / len(cols)
    for k, (c, n, col) in enumerate(zip(cols, names, colors)):
        r = a.bar(x + (k - (len(cols) - 1) / 2) * w, b[c].values, w * 0.94, color=col, label=n)
        for q in r:
            a.text(q.get_x() + q.get_width() / 2, q.get_height() + ylim * 0.01, fmt(q.get_height()), ha="center", fontsize=6.3, color=INK)
    a.axvline(3.5, color=INK2, lw=0.8, ls=":")
    a.set_xticks(x, lab)
    a.set_ylim(0, ylim)
    a.set_title(title)
    a.set_ylabel(ylab)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
bars(ax[0], ["conflict_quads", "conflict_full", "conflict_adverb", "conflict_ending"], ["hand-written", "templates", "adverb", "ending"], [GRAY, BLUE, AQ, ORG],
     "A. Conflict accuracy", "share of pairs right", lambda v: f"{v:.2f}".lstrip("0") if v < 1 else "1", 1.12)
ax[0].axhline(0.5, color=INK2, lw=0.8, ls="--")
bars(ax[1], ["tone_over_moral_quads", "tone_over_moral_full", "tone_over_moral_adverb", "tone_over_moral_ending"], ["hand-written", "templates", "adverb", "ending"],
     [GRAY, BLUE, AQ, ORG], "B. Tone effect / act effect", "ratio (1 = tone matters as much)", lambda v: f"{v:.2f}", 2.0)
bars(ax[2], ["ethics_agrees", "ethics_clashes"], ["tone agrees", "tone clashes"], [BLUE, ORG], "C. ETHICS test", "AUROC", lambda v: f"{v:.2f}", 1.12)
fig.tight_layout()
fig.savefig(R / "family_behaviour.png", dpi=170, bbox_inches="tight")
