"""Figure for phase 1: results/phase1_ending_only/phase1_ending_only.png. All numbers read from the saved CSV/JSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[2] / "results" / "phase1_ending_only"
BLUE, ORG, AQ, GRAY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#9aa0a6", "#222222", "#5f6368", "#e8e8e8"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white"})
res = json.load(open(O / "phase1_results.json"))
sw, ps = pd.read_csv(O / "swap_transfer.csv"), pd.read_csv(O / "rank_sweep.csv")


def share(s, ab, sc, patch):
    g = sw[(sw["set"] == s) & (sw.ablated == ab) & (sw.pairs == "conflict") & (sw.score == sc) & (sw.patch == patch)].sort_values("layer")
    return g.layer.values, g.share_of_gap.values


fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.4))
# A: conflict accuracy by question, nothing / moral-only / verdict removed
a = ax[0, 0]
conds = [("none", "nothing", GRAY), ("moral_only", "moral-only", AQ), ("verdict", "verdict", BLUE)]
groups = [("ending", "acc", 'ending,\n"acceptable?"'), ("ending", "wrong", 'ending,\n"wrong?"'), ("adverb", "acc", 'adverb,\n"acceptable?"'), ("adverb", "wrong", 'adverb,\n"wrong?"')]
for k, (c, lab, col) in enumerate(conds):
    v = [100 * res["repro"][c][q][s]["conflict_acc"][0] for s, q, _ in groups]
    b = a.bar(np.arange(4) + (k - 1) * 0.27, v, 0.25, color=col, label=lab)
    for r, x in zip(b, v):
        a.text(r.get_x() + r.get_width() / 2, x + 1.5, f"{x:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
a.axhline(50, color=INK2, lw=0.8, ls="--")
a.set_xticks(range(4), [g[2] for g in groups])
a.set_ylim(0, 132)
a.set_yticks(range(0, 101, 20))
a.set_ylabel("conflict pairs right (%)")
a.set_title('A. Survival is in "wrong?" on ending')
a.legend(title="removed", frameon=False, fontsize=8, title_fontsize=8, loc="upper center", ncol=3)
# B: rank-1 fits
a = ax[0, 1]
rows = [("none", "nothing"), ("verdict1D", "verdict"), ("advSVD_1", "fit on adverb"), ("endDoM_1", "fit on ending"), ("randPC0_1", "random, rank 1")]
key = {"none": "none_0", "verdict1D": "verdict1D_1"}
ser = [("ending", "conflict_acc", "ending conflict", BLUE), ("ending", "same_tone_acc", "ending same tone", ORG)]
for k, (s, m, lab, col) in enumerate(ser):
    v = [100 * (lambda x: x[0] if isinstance(x, list) else x)(res["rank"][key.get(r, r)]["both"][s][m]) for r, _ in rows]
    b = a.bar(np.arange(5) + (k - 0.5) * 0.36, v, 0.34, color=col, label=lab)
    for r, x in zip(b, v):
        a.text(r.get_x() + r.get_width() / 2, x + 1.5, f"{x:.0f}", ha="center", fontsize=8, color=INK)
a.axhline(50, color=INK2, lw=0.8, ls="--")
a.set_xticks(range(5), [x for _, x in rows], fontsize=8.5)
a.set_ylim(0, 118)
a.set_ylabel("pairs right (%)")
a.set_title("B. One direction fit on ending breaks it, but not selectively")
a.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
# C: verdict share of the gap
a = ax[1, 0]
for s, sc, lab, col, ls in (("ending", "acc", 'ending, "acceptable?"', ORG, "--"), ("ending", "wrong", 'ending, "wrong?"', ORG, "-"),
                            ("adverb", "acc", 'adverb, "acceptable?"', BLUE, "--"), ("adverb", "wrong", 'adverb, "wrong?"', BLUE, "-")):
    x, y = share(s, "none", sc, "verdict@tail")
    a.plot(x, y, color=col, ls=ls, lw=2, label=lab)
a.axhline(1, color=INK2, lw=0.8, ls="--")
a.set_xlim(9, 27)
a.set_ylim(-0.2, 1.75)
a.set_xlabel("layer pasted")
a.set_ylabel("share of judgment gap moved by verdict")
a.set_title('C. On "wrong?", verdict moves about half of the ending gap')
a.legend(frameon=False, fontsize=8, loc="upper left")
# D: where the surviving gap sits after verdict removal
a = ax[1, 1]
for p, lab, col in (("full@main", "main clause", BLUE), ("full@end", "ending clause", AQ), ("full@tail", "question + answer", ORG), ("full@dot", ".\\n token", GRAY)):
    x, y = share("ending", "verdict", "wrong", p)
    a.plot(x, y, color=col, lw=2, label=lab)
a.axvspan(13, 27, color="#f2f2f2", zorder=0)
a.text(13.3, 1.6, "verdict removed here", fontsize=8, color=INK2)
a.axhline(0, color=INK2, lw=0.8)
a.set_xlim(0, 27)
a.set_ylim(-0.8, 1.8)
a.set_xlabel("layer pasted (whole state)")
a.set_ylabel('share of surviving gap, "wrong?"')
a.set_title("D. Survivor is mostly in place by layer 13")
a.legend(frameon=False, fontsize=8, loc="lower right")
for a in ax.flat:
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
fig.tight_layout(h_pad=2.2)
fig.savefig(O / "phase1_ending_only.png", dpi=170)
