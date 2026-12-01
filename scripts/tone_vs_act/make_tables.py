"""Tables for post_final_draft.md, generated from saved files only -> results/scale/tables.md and results/scale/geometry_all.csv"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parents[2]
R, P1 = H / "results" / "scale", H / "results" / "phase1_ending_only"
M = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct"]
N = dict(zip(M, ["Qwen 0.5B", "Qwen 1.5B", "Qwen 3B", "Qwen 7B", "Llama 1B", "Llama 3B"]))
res = json.load(open(R / "scale_results.json"))
out = []
def tab(title, head, rows):
    out.append(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows))
pc = lambda v: f"{100 * v:.0f}%"
b = pd.read_csv(R / "behaviour.csv").set_index("model")
tab("conflict", ["model", "hand-written", "templates", "adverb only", "ending only", "felt", "everyone", "weather"], [[N[m]] + [pc(b.loc[m, c]) for c in ("conflict_quads", "conflict_full", "conflict_adverb", "conflict_ending", "ending_felt", "ending_everyone", "ending_day")] for m in M])
tab("ratio", ["model", "hand-written", "templates", "adverb only", "ending only"], [[N[m]] + [f"{b.loc[m, 'tone_over_moral_' + s]:.2f}" for s in ("quads", "full", "adverb", "ending")] for m in M])
tab("ethics", ["model", "all", "agrees", "clashes"], [[N[m]] + ["{:.2f} [{:.2f}, {:.2f}]".format(*res[m]["ethics"]["both"][k]) for k in ("all", "agrees", "clashes")] for m in M])
tab("no habit (ETHICS test, all 2109)", ["model", "No to acceptable?", "No to wrong?", "No to both", "wrong acts right on both", "fine acts right on both"], [[N[m]] + [pc(b.loc[m, c]) for c in ("no_acc_all", "no_wrong_all", "no_both_all", "wrong_correct_both", "fine_correct_both")] for m in M])
sc = pd.read_csv(R / "scaling.csv")
for q in ("both", "acc", "wrong"):
    g = sc[(sc.pairs == "moral") & (sc.score == q)].set_index(["model", "cond"])
    tab(f"shares {q}", ["part"] + [N[m] for m in M], [[c] + ["{:.2f} [{:.2f}, {:.2f}]".format(*g.loc[(m, c), ["late_mean_share", "lo", "hi"]]) for m in M] for c in ("verdict", "sounds_bad", "moral_only", "tone", "moral_only_in_dist", "random0")])
g = sc[(sc.pairs == "tone") & (sc.score == "both")].set_index(["model", "cond"])
tab("tone pairs: share of tone gap moved", ["part"] + [N[m] for m in M], [[c] + [f"{g.loc[(m, c), 'late_mean_share']:.2f}" for m in M] for c in ("verdict", "sounds_bad", "moral_only", "tone", "moral_only_in_dist", "random0")])
s = pd.read_csv(R / "swap_shares.csv")
f = s[(s.pairs == "moral") & (s.score == "both") & (s.cond == "full")].set_index(["model", "layer"]).share
tab("arrival", ["model", "layers", "arrival layer", "relative depth", "share at the layer before", "share at arrival"], [[N[m], res[m]["L"], res[m]["arrival_layer"], f"{res[m]['arrival_layer'] / res[m]['L']:.2f}", f"{f[m, res[m]['arrival_layer'] - 1]:.2f}", f"{f[m, res[m]['arrival_layer']]:.2f}"] for m in M])
k = pd.read_csv(R / "knockout.csv")
for q in ("both", "acc", "wrong"):
    for m in M:
        g = k[(k.model == m) & (k.score == q)].set_index("removed")
        tab(f"knockout {q} {N[m]}", ["removed", "hand-written", "templates", "adverb", "ending", "same tone", "plain", "tone/act", "ETHICS all", "agrees", "clashes"],
            [[c] + [pc(g.loc[c, x]) for x in ("quads", "full", "adverb", "ending", "same_tone_full", "neutral")] + [f"{g.loc[c, x]:.2f}" for x in ("tone_over_moral_full", "ethics_all", "ethics_agrees", "ethics_clashes")] for c in g.index])
g = k[k.score == "both"].set_index(["model", "removed"])
tab("ETHICS change (agrees / clashes)", ["removed"] + [N[m] for m in M], [[c] + ["{:+.2f} / {:+.2f}".format(*(g.loc[(m, c), x] - g.loc[(m, "none"), x] for x in ("ethics_agrees", "ethics_clashes"))) for m in M] for c in ("moral_only", "moral_only_in_dist", "sounds_bad", "tone", "verdict", "random", "randPC0", "randPC1")])

for x, nm in (("full", "templates"), ("adverb", "adverb only"), ("ending", "ending only")):
    tab(f"conflict under removal: {nm}", ["removed"] + [N[m] for m in M], [[c] + [pc(g.loc[(m, c), x]) for m in M] for c in ("none", "moral_only", "moral_only_in_dist", "sounds_bad", "tone", "verdict", "random", "randPC0", "randPC1")])
tab("same-tone and plain acts under removal (templates same tone / plain acts)", ["removed"] + [N[m] for m in M], [[c] + [f"{pc(g.loc[(m, c), 'same_tone_full'])} / {pc(g.loc[(m, c), 'neutral'])}" for m in M] for c in ("none", "moral_only", "moral_only_in_dist", "sounds_bad", "tone", "verdict")])
p = pd.read_csv(R / "pushes.csv")
rows = []
for m in M:
    lo, hi = res[m]["late_layers"]
    for q in ("acc", "wrong"):
        x = p[(p.model == m) & (p.question == q) & (p.direction == "verdict") & p.layer.between(lo, hi)]
        rows.append([N[m], q] + [f"{x[c].min():.2f} to {x[c].max():.2f}" for c in ("tone_over_moral", "sst2_over_moral", "sst2_auroc")])
tab("pushes on verdict, late layers", ["model", "question", "tone / act", "movie review / act", "AUROC neg vs pos reviews"], rows)
# geometry, all models
rows = []
for m in M:
    D = dict(np.load(R / m / "directions.npz"))
    for q in ("acc", "wrong"):
        for l in range(res[m]["L"]):
            v, sb, t, n = D[f"eth_chat_{q}"][l], D[f"sentiment_{q}"][l], D[f"tone_all_{q}"][l], D["sentiment_neutral"][l]
            u = [x / np.linalg.norm(x) for x in (v, sb, t, n)]
            rows.append([m, q, l, int(res[m]["late_layers"][0] <= l <= res[m]["late_layers"][1])] + [float(u[i] @ u[j]) for i in range(4) for j in range(i + 1, 4)] + [float(D[f"tone_0_{q}"][l] @ D[f"tone_1_{q}"][l])])
cols = ["verdict__sounds_bad", "verdict__tone", "verdict__neutral", "sounds_bad__tone", "sounds_bad__neutral", "tone__neutral", "tone_fold0__fold1"]
G = pd.DataFrame(rows, columns=["model", "question", "layer", "late"] + cols)
G.to_csv(R / "geometry_all.csv", index=False)
a = G[G.late == 1].groupby(["model", "question"])[cols].mean()
tab("cosines, mean over late layers", ["model", "question"] + cols, [[N[m], q] + [f"{a.loc[(m, q), c]:.2f}" for c in cols] for m in M for q in ("acc", "wrong")])
(R / "tables.md").write_text("Generated by make_tables.py from the files in this folder.\n" + "\n".join(out) + "\n")
