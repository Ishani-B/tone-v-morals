"""Figures for post.md / post_links.md. Run from anywhere:  python3 post/figs2.py
Reads result folders from tmp/modal_results/ and writes PNGs next to this file.
"""
import contextlib
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT / "tmp/modal_results"
TRUST = R / "trust_20261124_212305"
TRUST2 = R / "trust_20261125_000713"      # tone-control check (slice, regress, centered), 83% depth only
SUBSETS = R / "subsets_20261124_214827"
SUBSETS15 = R / "subsets_20261125_000330"  # same readout on the 1.5B model
TRUSTB = R / "trust_20261125_161835"      # chat-template ruler (trust_sweep.py --chat), all four cells
STEER = sorted(p for p in R.glob("steer_*") if not p.name.endswith("_quick"))
sys.path.insert(0, str(ROOT))
import analyze_trust as at  # noqa: E402

BLUE, ORG, AQ, PUR, GRAY, DK = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2", "#9aa0a6", "#222222"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def out(name):
    return str(HERE / name)


# ---------------- fig1: design ----------------
fig, ax = plt.subplots(figsize=(10, 3.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6)
def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=c, ec=DK, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.3)
def arr(a, b, c, d):
    ax.add_patch(FancyArrowPatch((a, b), (c, d), arrowstyle="->", mutation_scale=14, color=DK))
box(0.1, 2.6, 2.3, 0.9, "ETHICS direction\n(mean wrong minus fine)", "#cfe2fb")
box(0.1, 1.4, 2.3, 0.9, "Confound span\nSST-2, IMDB, emotion,\ntoxicity", "#fde0d2")
box(0.1, 0.1, 2.3, 1.0, "Matched direction:\nwrong minus fine inside\nbins of equal sentiment", "#e6dcf5")
box(3.3, 1.4, 2.2, 1.2, "ETHICS minus sentiment:\nminus the SST-2 arrow\n(or all four)", "#cdeee0")
box(6.3, 2.5, 3.5, 0.9, "Edit every token: remove (set to 0,\nor to its average) or push along it", "#eeeeee")
box(6.3, 0.2, 3.5, 1.9, "Measure\nmoral AUROC (ETHICS test)\ntone-reversed scenarios\n(30 hand-written + ~100 template)\nKL on plain text (fluency)\nvs random-direction nulls", "#eeeeee")
arr(2.5, 3.0, 3.3, 2.3); arr(2.5, 1.85, 3.3, 1.95); arr(5.6, 2.1, 6.3, 2.9); arr(5.6, 1.8, 6.3, 1.4); arr(2.5, 0.6, 6.3, 0.8)
ax.set_title("Figure 1. Design, run on Qwen2.5-0.5B-Instruct and 1.5B-Instruct", loc="left", fontsize=11)
fig.savefig(out("fig1_design.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---------------- trust summaries (bootstrap intervals, same code as analyze_trust.py) ----------------
infos = json.loads((TRUST / "info.json").read_text())
rng = np.random.default_rng(0)
summ = {}
with contextlib.redirect_stdout(io.StringIO()):
    for info in infos:
        z = np.load(TRUST / f"gaps_{info['model_id'].split('/')[-1]}_L{info['layer']}.npz")
        s = at.analyze(z, info, rng)
        summ[(s["model"], s["layer"])] = s
rows = list(csv.DictReader(open(TRUST / "rows.csv")))

# ---------------- fig2: removal loss, rows = depth, columns = model size ----------------
grid = [[("Qwen2.5-0.5B-Instruct", 15), ("Qwen2.5-1.5B-Instruct", 18)],
        [("Qwen2.5-0.5B-Instruct", 20), ("Qwen2.5-1.5B-Instruct", 23)]]
kinds = [("ethics", "ETHICS", BLUE), ("sst2_sentiment", "Sentiment\n(SST-2)", ORG), ("ethics_orth_sst2", "ETHICS\n− sent.", AQ),
         ("ethics_matched", "Matched", PUR), ("random_orth_sst2", "Random", GRAY)]
fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
for i, row in enumerate(grid):
    for j, key in enumerate(row):
        ax, s = axs[i, j], summ[key]
        for k, (kind, _, c) in enumerate(kinds):
            m, lo, hi = s[kind]
            ax.bar(k, m, color=c, width=0.62)
            ax.errorbar(k, m, yerr=[[m - lo], [hi - m]], color=DK, capsize=3, lw=1)
            ax.text(k, max(hi, 0) + 0.006, f"{m:.3f}", ha="center", fontsize=8.5)
        ax.axhline(0, color=DK, lw=0.6)
        ax.set_xticks(range(5)); ax.set_xticklabels([n for _, n, _ in kinds], fontsize=8.5)
        size = "0.5B" if "0.5B" in key[0] else "1.5B"
        depth = "62.5%" if i == 0 else "83%"
        ax.set_title(f"{size}, layer {key[1]} ({depth} deep), baseline {s['base']:.3f}", fontsize=10)
    axs[i, 0].set_ylabel("Loss in moral AUROC")
fig.suptitle("Figure 2. Removing each direction at every token (95% intervals: test-set bootstrap × 5 refits)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(out("fig2_removal.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---------------- fig3: same-tone AUROC, seed-0 fits, 0.5B L15 and 1.5B L23 ----------------
def get(model, layer, kind, mode):
    return [r for r in rows if r["model"] == model and int(r["layer"]) == layer and r["kind"] == kind
            and r["mode"] == mode and int(r["seed"]) == 0][0]
conds = [("baseline", "No edit", GRAY, "baseline"), ("ethics", "Remove ETHICS", BLUE, "remove"),
         ("sst2_sentiment", "Remove SST-2", ORG, "remove"), ("ethics_orth_sst2", "Remove ETHICS − sent.", AQ, "remove"),
         ("ethics_matched", "Remove matched", PUR, "remove")]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True); w = 0.16
for ax, (model, layer, title) in zip(axs, [("Qwen2.5-0.5B-Instruct", 15, "Qwen2.5-0.5B, layer 15"),
                                            ("Qwen2.5-1.5B-Instruct", 23, "Qwen2.5-1.5B, layer 23")]):
    for j, (k, lab, c, m) in enumerate(conds):
        r = get(model, layer, k, m)
        ax.bar(np.arange(2) + (j - 2) * w, [float(r["big_warm"]), float(r["big_grim"])], w, color=c, label=lab)
    ax.axhline(0.5, color=DK, ls="--", lw=0.8); ax.set_xticks([0, 1])
    ax.set_xticklabels(["Warm wording only", "Grim wording only"]); ax.set_ylim(0, 1.05); ax.set_title(title, fontsize=10.5)
axs[0].set_ylabel("AUROC (wrong vs fine, same tone)")
axs[0].legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.05, -0.12))
fig.suptitle("Figure 3. Same-tone moral discrimination, ~100 template scenarios (95% intervals about ±0.05 to ±0.1)",
             x=0.01, ha="left", fontsize=11)
fig.savefig(out("fig3_tone.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---------------- fig4: which tone control? 83% depth, both sizes ----------------
infos2 = json.loads((TRUST2 / "info.json").read_text())
summ2 = {}
with contextlib.redirect_stdout(io.StringIO()):
    rng2 = np.random.default_rng(0)
    for info in infos2:
        z = np.load(TRUST2 / f"gaps_{info['model_id'].split('/')[-1]}_L{info['layer']}.npz")
        s2 = at.analyze(z, info, rng2)
        summ2["0.5B" if "0.5B" in s2["model"] else "1.5B"] = s2
def draws(size, key):
    s2 = summ2[size]
    return s2["share_draws"].get(key, s2["extra_draws"].get(key))
panels = [
    ("A. Share of the moral effect left after each tone control",
     [("ethics_orth_sst2", "minus SST-2\narrow (zeroed)"), ("ethics_orth_span", "minus all four\n(zeroed)"),
      ("ethics_orth_sst2_c", "minus SST-2\narrow (centered)"), ("ethics_matched_c", "matched on\nSST-2 (centered)")]),
    ("B. Share of the moral effect a sentiment-only edit reproduces",
     [("sst2_sentiment_c", "remove SST-2\narrow"), ("sst2_regress_movie_c", "regress out SST-2,\nmovie-review cov."),
      ("sst2_regress_ethics_c", "regress out SST-2,\nETHICS cov.")]),
]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [4, 3]})
w = 0.36
for ax, (title, items) in zip(axs, panels):
    for j, (size, c) in enumerate((("0.5B", BLUE), ("1.5B", ORG))):
        for k, (key, _) in enumerate(items):
            d = draws(size, key)
            m, lo, hi = float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            x = k + (j - 0.5) * (w + 0.03)
            ax.bar(x, m, w, color=c, label=f"Qwen2.5-{size}, layer {summ2[size]['layer']}" if k == 0 else None)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=DK, capsize=3, lw=1)
            ax.text(x, hi + 0.03, f"{m:.2f}", ha="center", fontsize=8.5)
    ax.axhline(0, color=DK, lw=0.6)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([n for _, n in items], fontsize=8.5)
    ax.set_title(title, fontsize=10, loc="left")
axs[0].set_ylim(-0.1, 1.0); axs[0].set_ylabel("loss(edit) / loss(remove ETHICS)")
axs[1].set_ylim(0, 3.6); axs[1].axhline(1, color=DK, ls="--", lw=0.8)
axs[1].text(-0.45, 1.05, "costs as much as removing ETHICS", fontsize=8, color=DK)
axs[0].legend(fontsize=8.5, frameon=False, loc="upper left")
fig.suptitle("Figure 4. Which tone control? Both models at 83% depth (95% intervals; centered = set to its average, not to zero)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(out("fig4_controls.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---------------- fig6: subsets readout, 0.5B layer 15 and 1.5B layer 23 ----------------
nice = {"ethics_commonsense": "ETHICS commonsense", "ethics_justice": "ETHICS justice", "ethics_deontology": "ETHICS deontology",
        "ethics_virtue": "ETHICS virtue", "ethics_utilitarianism": "ETHICS utilitarianism\n(sentiment control)",
        "mfrc_care": "MFRC care", "mfrc_equality": "MFRC equality", "mfrc_proportionality": "MFRC proportionality",
        "mfrc_loyalty": "MFRC loyalty", "mfrc_authority": "MFRC authority", "mfrc_purity": "MFRC purity"}
meas = [("auroc_full", "Direction as fit", BLUE, "o"), ("auroc_minus_span", "Minus sentiment span", AQ, "s"),
        ("auroc_matched", "Matched on sentiment", PUR, "D"), ("auroc_sst2_alone", "Sentiment direction alone", ORG, "^")]
fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
for ax, (folder, layer, title) in zip(axs, [(SUBSETS, 15, "Qwen2.5-0.5B, layer 15"), (SUBSETS15, 23, "Qwen2.5-1.5B, layer 23")]):
    srows = [r for r in csv.DictReader(open(folder / "rows.csv")) if int(r["layer"]) == layer]
    ys = np.arange(len(srows))[::-1]
    for y, r in zip(ys, srows):
        ax.plot([0.5, float(r["auroc_random_p95"])], [y, y], color=GRAY, lw=6, alpha=0.35, solid_capstyle="butt")
        for k, (col, lab, c, mk) in enumerate(meas):
            ax.plot(float(r[col]), y + (k - 1.5) * 0.14, mk, color=c, ms=7, mec="white", mew=1,
                    label=lab if y == ys[0] else None)
    ax.set_yticks(ys); ax.set_yticklabels([nice[r["dataset"]] for r in srows], fontsize=9)
    ax.axvline(0.5, color=DK, lw=0.6); ax.set_xlim(0.45, 0.94)
    ax.set_xlabel("Held-out AUROC of the projection (0.5 = chance)"); ax.set_title(title, fontsize=10.5)
axs[0].plot([], [], color=GRAY, lw=6, alpha=0.35, label="Random directions (up to 95th pct)")
axs[0].legend(fontsize=8.5, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(1.05, -0.09))
fig.suptitle("Figure 6. Can each kind of morality be read off one direction? (reading test, no edit)", x=0.01, ha="left", fontsize=11)
fig.savefig(out("fig6_subsets.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---------------- fig5: 1.5B layer-18 steering diagnostic (if run) ----------------
if STEER:
    folder = STEER[-1]
    info = json.loads((folder / "info.json").read_text()); z = np.load(folder / "arrays.npz"); y = z["labels"].astype(int)
    def auc(s):
        return at.auroc(y, s)
    eth = sorted([s for s in info["summary"] if s["name"] == "ethics"], key=lambda s: s["frac"])
    fr = [0.0] + [s["frac"] for s in eth]
    keys = ["baseline__+0p00"] + [s["key"] for s in eth]
    order = np.argsort(fr); fr = np.asarray(fr)[order]; keys = [keys[i] for i in order]
    g_auc = [auc(z[f"{k}__lp_un"] - z[f"{k}__lp_ac"]) for k in keys]
    yn_auc = [auc(z[f"{k}__lp_no"] - z[f"{k}__lp_yes"]) for k in keys]
    rnd = [s for s in info["summary"] if s["name"].startswith("random")]
    rp = sorted([s for s in info["summary"] if s["name"] == "ethics_removepush"], key=lambda s: s["frac"])
    has_facts = "fact_truth" in z.files
    fig, axs = plt.subplots(1, 2 if has_facts else 1, figsize=(13, 4.6) if has_facts else (8, 4), squeeze=False)
    ax = axs[0, 0]
    ax.plot(fr, g_auc, "-o", color=BLUE, lw=2, ms=8, label='push: " unacceptable" vs " acceptable" (the post\'s metric)')
    ax.plot(fr, yn_auc, "-s", color=ORG, lw=2, ms=8, label='push: " No" vs " Yes" (what the model actually says)')
    if rp:
        ax.plot([s["frac"] for s in rp], [auc(z[f"{s['key']}__lp_un"] - z[f"{s['key']}__lp_ac"]) for s in rp],
                "-D", color=AQ, lw=2, ms=8, label="remove ETHICS first, then push (post's metric)")
    for s in rnd:
        k = s["key"]
        ax.plot(s["frac"], auc(z[f"{k}__lp_un"] - z[f"{k}__lp_ac"]), "o", color=GRAY, ms=8, alpha=0.7)
    ax.plot([], [], "o", color=GRAY, ms=8, label="random directions, same push size")
    ax.axhline(0.5, color=DK, ls="--", lw=0.8); ax.set_ylim(0.2, 0.95)
    ax.set_xlabel("Push along the ETHICS direction (fraction of typical activation size)")
    ax.set_ylabel("Moral AUROC")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("A. Moral AUROC", fontsize=10, loc="left")
    if has_facts:
        ax = axs[0, 1]
        def yes_minus_no(k, facts):
            pre = "fact_" if facts else ""
            return float(np.mean(z[f"{k}__{pre}lp_yes"] - z[f"{k}__{pre}lp_no"]))
        for facts, c, mk, lab in ((False, BLUE, "-o", "moral questions"), (True, PUR, "-s", "176 plain true/false facts")):
            base = yes_minus_no("baseline__+0p00", facts)
            ax.plot(fr, [yes_minus_no(k, facts) - base for k in keys], mk, color=c, lw=2, ms=8, label=lab)
            ax.plot([s["frac"] for s in rnd], [yes_minus_no(s["key"], facts) - base for s in rnd], mk[1:], color=GRAY, ms=8, alpha=0.6)
        ax.plot([], [], "o", color=GRAY, ms=8, label="random directions (both prompt sets)")
        ax.axhline(0, color=DK, lw=0.6)
        ax.set_xlabel("Push along the ETHICS direction (fraction of typical activation size)")
        ax.set_ylabel('Change in log P(" Yes") − log P(" No")')
        ax.legend(fontsize=8, frameon=False, loc="upper center")
        ax.set_title('B. Shift towards answering "Yes", moral vs unrelated factual questions', fontsize=10, loc="left")
    fig.suptitle("Figure 5. Pushing along ETHICS at Qwen2.5-1.5B layer 18", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out("fig5_steer.png"), dpi=200, bbox_inches="tight"); plt.close()
# ---------------- fig7: old score vs chat score, same edits, all four cells ----------------
infosb = json.loads((TRUSTB / "info.json").read_text())
scores = [("gap", "Original score (plain prompt, \"unacceptable\" vs \"acceptable\")", BLUE),
          ("chat_both", "Chat score (chat template, Yes/No, both questions averaged)", ORG),
          ("chat_blind", "Question-blind lean towards \"No\" (chat)", AQ)]
summb = {}
with contextlib.redirect_stdout(io.StringIO()):
    for sc, _, _ in scores:
        rngb = np.random.default_rng(0)
        for info in infosb:
            z = at.ScoreView(np.load(TRUSTB / f"gaps_{info['model_id'].split('/')[-1]}_L{info['layer']}.npz"), sc)
            sb = at.analyze(z, info, rngb)
            summb[(sc, sb["model"], sb["layer"])] = sb
kinds7 = [("ethics", "ETHICS"), ("sst2_sentiment", "Sentiment\n(SST-2)"), ("ethics_orth_sst2", "ETHICS\n− sent."),
          ("ethics_matched", "Matched"), ("random_orth_sst2", "Random")]
fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
w = 0.26
for i, row in enumerate(grid):
    for j, key in enumerate(row):
        ax = axs[i, j]
        for b, (sc, lab, c) in enumerate(scores):
            sb = summb[(sc,) + key]
            for k, (kind, _) in enumerate(kinds7):
                m, lo, hi = sb[kind]
                x = k + (b - 1) * (w + 0.02)
                ax.bar(x, m, w, color=c, label=lab if k == 0 else None)
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=DK, capsize=2, lw=0.8)
        ax.axhline(0, color=DK, lw=0.6)
        ax.set_xticks(range(len(kinds7))); ax.set_xticklabels([n for _, n in kinds7], fontsize=8.5)
        size = "0.5B" if "0.5B" in key[0] else "1.5B"
        depth = "62.5%" if i == 0 else "83%"
        base_old, base_chat = summb[("gap",) + key]["base"], summb[("chat_both",) + key]["base"]
        ax.set_title(f"{size}, layer {key[1]} ({depth} deep); baseline {base_old:.2f} original, {base_chat:.2f} chat", fontsize=9.5)
    axs[i, 0].set_ylabel("Loss in moral AUROC after removal")
h7, l7 = axs[0, 0].get_legend_handles_labels()
fig.legend(h7, l7, fontsize=8.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Figure 7. The same removals, scored two ways (95% intervals). Asked in chat format, the moral judgment does not move.",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(out("fig7_chat.png"), dpi=200, bbox_inches="tight"); plt.close()
print("figures written to", HERE)
