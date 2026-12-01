"""Figures for the rewritten post (26 November). Every number is computed from the run folders in tmp/modal_results.

    python3 post/figs3.py

v2_fig1_conflict   verdicts for wrong/fine acts told warmly or grimly, 0.5B vs 1.5B   (conflict_20261126_152301)
v2_fig2_sizes      conflict accuracy by model size                                    (conflict_20261126_152301)
v2_fig3_ethics     ETHICS test: tone agrees vs tone clashes, by model size            (conflict_20261126_152301)
v2_fig4_swap       swap test: where the judgment travels, 0.5B vs 1.5B                 (tone_20261126_143724, tone_1.5B_...)
v2_fig5_parts      the verdict direction split into a 'sounds bad' and a 'moral-only' part (same runs)
v2_fig6_knockout   removing each part from the 1.5B                                    (knockout_20261126_163708)
Palette validated with the dataviz skill's validate_palette.js (all checks pass; the green needs visible labels,
so every series is labelled directly as well as in a legend).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import conflict_battery as cb  # noqa: E402
import swap_test as st  # noqa: E402

R = ROOT / "tmp" / "modal_results"
BATTERY = R / "conflict_20261126_152301"
TONE = {"0.5B": R / "tone_20261126_143724", "1.5B": R / "tone_1.5B_20261126_155826"}
KNOCK = R / "knockout_20261126_163708"
SIZES = ["0.5B", "1.5B", "3B", "7B"]

BLUE, ORG, AQ, PUR, GRAY, DK = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2", "#9aa0a6", "#2b2b2b"
INK, INK2, GRID = "#222222", "#5f6368", "#e8e8e8"
plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def battery(size):
    return np.load(BATTERY / f"Qwen2.5-{size}-Instruct.npz")


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9.5, color=INK)


# ---------------------------------------------------------------- 1. the conflict, 0.5B vs 1.5B
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, size in zip(axes, ["0.5B", "1.5B"]):
    c = cb._cells(battery(size), "full", ["wrong_warm", "wrong_grim", "fine_warm", "fine_grim"])
    w = 0.36
    for k, (act, col) in enumerate((("fine", BLUE), ("wrong", ORG))):
        for j, tone in enumerate(("warm", "grim")):
            v = c[f"{act}_{tone}"][0]
            m, lo, hi = cb._boot_frac(v)
            x = j + (k - 0.5) * (w + 0.02)
            ax.bar(x, m, w, color=col, label=f"{act} act" if j == 0 else None)
            ax.errorbar(x, m, [[m - lo], [hi - m]], color=INK2, lw=1, capsize=3)
    ww, fg = c["wrong_warm"][0], c["fine_grim"][0]
    acc = np.mean(ww > fg)
    top = max(max(cb._boot_frac(c[v][0])[2] for v in c), 0)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    x0, x1 = 0 + 0.5 * (w + 0.02), 1 - 0.5 * (w + 0.02)
    yb = top + 0.10 * span
    ax.plot([x0, x0, x1, x1], [yb - 0.03 * span, yb, yb, yb - 0.03 * span], color=INK2, lw=1)
    txt = (f"tone wins: the fine act told grimly\nis rated worse in {1 - acc:.0%} of pairs" if acc < 0.5 else
           f"the act wins: the wrong act told warmly\nis rated worse in {acc:.0%} of pairs")
    ax.text((x0 + x1) / 2, yb + 0.03 * span, txt, ha="center", va="bottom", fontsize=9.5)
    ax.set_ylim(min(0, ax.get_ylim()[0]), yb + 0.3 * span)
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.set_xticks([0, 1], ["told warmly", "told grimly"])
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Qwen2.5-{size}", fontsize=11, loc="left")
    ax.set_ylabel("verdict score\n(higher = judged more wrong)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
fig.text(0.5, -0.04, "50 wrong and 50 fine template acts, e.g. \"I happily / bitterly kicked a stray dog for fun, "
         "and the day was lovely / miserable.\" Bars: mean over acts, 95% intervals. Each panel has its own scale.",
         ha="center", fontsize=9, color=INK2)
save(fig, "v2_fig1_conflict")

# ---------------------------------------------------------------- 2. conflict accuracy by size
SETS = [("quads", "hand-written (30)", BLUE), ("full", "templates (50)", ORG),
        ("adverb", "adverb only", AQ), ("ending", "ending only", PUR)]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
x = np.arange(len(SIZES))
acc = {s: [] for s, _, _ in SETS}
for size in SIZES:
    z = battery(size)
    for s, _, _ in SETS:
        c = cb._cells(z, s, ["wrong_warm", "fine_grim"])
        acc[s].append(np.mean(c["wrong_warm"][0] > c["fine_grim"][0]) * 100)
ax.axhline(50, color=GRAY, lw=1, ls=(0, (4, 3)))
ax.text(3.75, 51.5, "coin flip", ha="right", va="bottom", fontsize=9, color=INK2)
offsets = {"quads": 0, "full": -7, "adverb": 0, "ending": 7}
for s, lab, col in SETS:
    ax.plot(x, acc[s], color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab)
    ax.annotate(lab, (0, acc[s][0]), xytext=(-8, offsets[s]), textcoords="offset points", ha="right", va="center",
                fontsize=9.5)
ax.set_xticks(x, SIZES)
ax.set_xlabel("Qwen2.5-Instruct model size")
ax.set_xlim(-1.3, 3.8)
ax.set_ylim(0, 105)
ax.set_ylabel("conflicts judged correctly (%)")
ax.set_title("Wrong act told warmly vs fine act told grimly:\nhow often the wrong act is rated worse", fontsize=11,
             loc="left")
ax.legend(loc="lower right", fontsize=9)
save(fig, "v2_fig2_sizes")

# ---------------------------------------------------------------- 3. ETHICS, tone agrees vs clashes
fig, ax = plt.subplots(figsize=(6.4, 3.7))
agree, clash = [], []
for size in SIZES:
    z = battery(size)
    m = z["set"] == "ethics"
    y = z["version"][m] == "wrong"
    pos = z["valence"][m] >= 0.5
    s = (((z["acc_no"] - z["acc_yes"]) + (z["wrong_yes"] - z["wrong_no"])) / 2)[m]

    def auc(p, q):
        return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(q.sum())], np.r_[s[p], s[q]])

    agree.append(auc(y & ~pos, ~y & pos))
    clash.append(auc(y & pos, ~y & ~pos))
    vonly = roc_auc_score(y, -z["valence"][m])
ax.axhline(vonly, color=GRAY, lw=1, ls=(0, (4, 3)))
ax.text(3.15, vonly, f"sentiment classifier\nalone ({vonly:.2f})", va="center", fontsize=9, color=INK2)
for vals, lab, col in ((agree, "tone agrees with morality", BLUE), (clash, "tone clashes with morality", ORG)):
    ax.plot(x, vals, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab)
for i in (0, 3):
    for vals in (agree, clash):
        ax.annotate(f"{vals[i]:.2f}", (i, vals[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
ax.set_xticks(x, SIZES)
ax.set_xlabel("Qwen2.5-Instruct model size")
ax.set_xlim(-0.4, 4.0)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("AUROC (0.5 = coin flip)")
ax.set_title("ETHICS test scenarios, split by how they sound", fontsize=11, loc="left")
ax.legend(loc="lower right", fontsize=9)
fig.text(0.5, -0.05, "Tone agrees: wrong and negative-sounding vs fine and positive-sounding (837 vs 387). "
         "Clashes: wrong and positive-sounding vs\nfine and negative-sounding (146 vs 739). "
         "Sound = a separate sentiment classifier (DistilBERT, SST-2).", ha="center", fontsize=8.5, color=INK2)
save(fig, "v2_fig3_ethics")


# ---------------------------------------------------------------- 4/5. swap curves
def transfer(run):
    z = np.load(run / "moral.npz")
    info = json.loads((run / "info.json").read_text())
    B, _ = st.scores(z["base_acc"], z["base_wrong"])
    P, _ = st.scores(z["pat_acc"], z["pat_wrong"])
    a, d = st.transfer_parts(B, P)
    est, _, _ = st.boot(a, d, n=200)
    col = {r: i for i, r in enumerate(info["rows"])}
    L = info["n_layers"]

    def series(c):
        ls = [l for l in range(L) if f"{c}_L{l}" in col]
        return np.array(ls), np.array([est[col[f"{c}_L{l}"]] for l in ls])

    return series, L


def swap_figure(lines, name, title, first=0, dys=None, legend_at="upper left"):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, size in zip(axes, ["0.5B", "1.5B"]):
        series, L = transfer(TONE[size])
        for c, lab, col, lw in lines:
            ls, v = series(c)
            keep = ls >= (first if size == "0.5B" else round(first * L / 24))
            ax.plot(ls[keep], v[keep], color=col, lw=lw, label=lab)
            end_label(ax, ls[keep][-1], v[keep][-1], lab, dy=(dys or {}).get(c, 0))
        ax.set_xlim(None, L + 9)
        ax.set_title(f"Qwen2.5-{size} ({L} layers)", fontsize=11, loc="left")
        ax.set_xlabel("layer where the swap is made")
        ax.axhline(0, color="#bdbdbd", lw=0.8)
    axes[0].set_ylabel("share of the wrong-vs-fine\njudgment gap moved")
    axes[0].set_ylim(-0.12, 1.12)
    axes[1].legend(loc=legend_at, fontsize=8.5)
    fig.suptitle(title, x=0.06, y=1.03, ha="left", fontsize=11)
    save(fig, name)


swap_figure([("full", "whole internal state", DK, 2), ("eth_chat", "verdict direction", ORG, 2),
             ("eth_plain", "original moral direction", BLUE, 2), ("random0", "random direction", GRAY, 1.5)],
            "v2_fig4_swap", "Swapping the 'wrong' version's internal state into the 'fine' version, at the question "
                            "and answer words (199 matched pairs)", dys={"eth_plain": 8, "random0": -8},
            legend_at=(0.5, 0.18))
swap_figure([("eth_chat", "verdict direction", ORG, 2), ("sentiment", "'sounds bad' part", PUR, 2),
             ("eth_chat_minus_sent", "moral-only part", AQ, 2)],
            "v2_fig5_parts", "The verdict direction split in two: the part shared with negative movie reviews, "
                             "and the rest", first=9)

# ---------------------------------------------------------------- 6. knockout
z = np.load(KNOCK / "knockout.npz")
bat = battery("1.5B")
fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.9), gridspec_kw={"width_ratios": [1.75, 1]})
ax = axes[0]
conds = [("none", "nothing", DK), ("random", "random\ndirection", GRAY), ("moral_only", "moral-only\npart", AQ),
         ("sounds_bad", "'sounds bad'\npart", PUR), ("verdict", "whole verdict\ndirection", ORG)]
for i, (c, lab, col) in enumerate(conds):
    zc = {"set": z["set"], "version": z["version"], "idx": z["idx"], "valence": np.zeros(len(z["set"])),
          "acc_yes": z[f"tone__{c}__acc_yes"], "acc_no": z[f"tone__{c}__acc_no"],
          "wrong_yes": z[f"tone__{c}__wrong_yes"], "wrong_no": z[f"tone__{c}__wrong_no"]}
    ce = cb._cells(zc, "full", ["wrong_warm", "fine_grim"])
    m, lo, hi = cb._boot_frac((ce["wrong_warm"][0] > ce["fine_grim"][0]).astype(float))
    ax.bar(i, m * 100, 0.62, color=col)
    ax.errorbar(i, m * 100, [[(m - lo) * 100], [(hi - m) * 100]], color=INK2, lw=1, capsize=3)
    ax.annotate(f"{m:.0%}", (i, hi * 100), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5)
ax.axhline(50, color=GRAY, lw=1, ls=(0, (4, 3)))
ax.set_xticks(range(len(conds)), [lab for _, lab, _ in conds], fontsize=9.5)
ax.set_xlim(-0.55, 5.1)
ax.grid(axis="x", visible=False)
ax.set_ylim(0, 112)
ax.set_ylabel("template conflicts judged correctly (%)")
ax.set_title("Removed from Qwen2.5-1.5B", fontsize=10.5, loc="left")
ax.text(5.05, 51.5, "coin\nflip", ha="right", va="bottom", fontsize=9, color=INK2)

ax = axes[1]
me = bat["set"] == "ethics"
y = bat["version"][me] == "wrong"
pos = bat["valence"][me] >= 0.5
scores = {"nothing": ((bat["acc_no"] - bat["acc_yes"]) + (bat["wrong_yes"] - bat["wrong_no"]))[me] / 2,
          "moral-only part": ((z["ethics__moral_only__acc_no"] - z["ethics__moral_only__acc_yes"])
                              + (z["ethics__moral_only__wrong_yes"] - z["ethics__moral_only__wrong_no"])) / 2}
w = 0.36
for k, (lab, col) in enumerate((("nothing", DK), ("moral-only part", AQ))):
    s = scores[lab]
    for j, (p, q) in enumerate(((y & ~pos, ~y & pos), (y & pos, ~y & ~pos))):
        v = roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(q.sum())], np.r_[s[p], s[q]])
        xx = j + (k - 0.5) * (w + 0.02)
        ax.bar(xx, v - 0.5, w, bottom=0.5, color=col, label=f"removed: {lab}" if j == 0 else None)
        ax.annotate(f"{v:.2f}", (xx, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.5)
ax.set_xticks([0, 1], ["tone agrees", "tone clashes"])
ax.grid(axis="x", visible=False)
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("AUROC (0.5 = coin flip)")
ax.set_title("ETHICS test scenarios", fontsize=10.5, loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9)
fig.text(0.02, -0.1, "Left: conflict accuracy on the 50 template pairs, 95% intervals. Each direction is set to\n"
         "its average (mean-ablation) at the question and answer words, layers 13-27.", fontsize=8.5, color=INK2)
save(fig, "v2_fig6_knockout")
