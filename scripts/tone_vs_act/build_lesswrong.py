"""post/lesswrong_template.md + generated tables -> post/lesswrong_post.md. Also writes results/scale/post_tables.md, copies the figures."""
import json
import re
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parents[2]
R, P1 = H / "results" / "scale", H / "results" / "phase1_ending_only"
M = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct"]
N = dict(zip(M, ["Qwen 0.5B", "Qwen 1.5B", "Qwen 3B", "Qwen 7B", "Llama 1B", "Llama 3B"]))
T = {}
for block in (R / "tables.md").read_text().split("\n### ")[1:]:
    n, body = block.split("\n", 1)
    T[n.strip()] = body.strip()
pc = lambda v: f"{100 * v:.0f}%"
def table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)
b = pd.read_csv(R / "behaviour.csv").set_index("model")
T["behaviour"] = table(["model", "hand-written", "templates", "adverb only", "ending only", "tone/act", "ETHICS all", "agrees", "clashes", "gap"],
    [[N[m]] + [pc(b.loc[m, f"conflict_{s}"]) for s in ("quads", "full", "adverb", "ending")] + [f"{b.loc[m, 'tone_over_moral_full']:.2f}"]
     + [f"{b.loc[m, c]:.2f}" for c in ("ethics_all", "ethics_agrees", "ethics_clashes")] + [f"{b.loc[m, 'ethics_agrees'] - b.loc[m, 'ethics_clashes']:.2f}"] for m in M])
sc = pd.read_csv(R / "scaling.csv").query("pairs == 'moral' and score == 'both'").set_index(["model", "cond"]).late_mean_share
k = pd.read_csv(R / "knockout.csv").query("score == 'both'").set_index(["model", "removed"])
rows, agree = [], {}
for m in M:
    d = abs(sc[m, "moral_only"] - sc[m, "moral_only_in_dist"])
    ko = {c: min(k.loc[(m, "none"), x] - k.loc[(m, c), x] for x in ("full", "adverb", "ethics_clashes")) for c in ("moral_only", "moral_only_in_dist")}
    ok = all(v >= 0.1 - 1e-9 for v in ko.values())
    agree[m] = bool(d <= 0.10 and ok)
    rows.append([N[m], f"{sc[m, 'verdict']:.2f}", f"{sc[m, 'sounds_bad']:.2f}", f"{sc[m, 'moral_only']:.2f}", f"{sc[m, 'tone']:.2f}", f"{sc[m, 'moral_only_in_dist']:.2f}", f"{d:.3f}", "yes" if ok else "no", "**yes**" if agree[m] else "no"])
T["agreement"] = table(["model", "verdict share", "sounds_bad share", "moral-only share (movie reviews)", "tone share", "moral-only share (in-distribution)", "moral-only difference", "both removals meet the drop criteria", "agree"], rows)
dl = lambda m, c, x: k.loc[(m, c), x] - k.loc[(m, "none"), x]
def cell(m, c):
    return "{:+.2f} / {:+.2f}".format(dl(m, c, "ethics_agrees"), dl(m, c, "ethics_clashes")).replace("-0.00", "0.00").replace("+0.00", "0.00")
def rnd(m):
    o = [max((dl(m, c, x) for c in ("randPC0", "randPC1")), key=abs) for x in ("ethics_agrees", "ethics_clashes")]
    return "{:+.2f} / {:+.2f}".format(*o).replace("-0.00", "0.00").replace("+0.00", "0.00")
T["knockout"] = table(["model", "no edit (AUROC)", "moral-only", "sounds_bad", "whole verdict", "random"],
    [[N[m], "{:.2f} / {:.2f}".format(k.loc[(m, "none"), "ethics_agrees"], k.loc[(m, "none"), "ethics_clashes"]), cell(m, "moral_only"), cell(m, "sounds_bad"), cell(m, "verdict"), rnd(m)] for m in M])
r = json.load(open(P1 / "phase1_results.json"))["repro"]
T["ending"] = table(["removed", 'ending, "acceptable?"', 'ending, "wrong?"', "ending, averaged", 'adverb, "acceptable?"', 'adverb, "wrong?"', "adverb, averaged"],
    [[lab] + [pc(r[c][q][s]["conflict_acc"][0]) for s in ("ending", "adverb") for q in ("acc", "wrong", "both")] for c, lab in (("none", "nothing"), ("moral_only", "moral-only"), ("verdict", "verdict"), ("random", "random direction"))])
t = (H / "post" / "lesswrong_template.md").read_text()
t = re.sub(r"\{\{(.+?)\}\}", lambda m: T[m.group(1)], t)
(H / "post" / "lesswrong_post.md").write_text(t)
(R / "post_tables.md").write_text("\n\n".join(f"### {n}\n\n{T[n]}" for n in ("behaviour", "agreement", "knockout", "ending")) + "\n")
for a, c in (("family_behaviour", "fig1_behaviour_six_models"), ("scaling_shares", "fig2_moral_only_share_by_size"), ("scaling_knockout", "fig3_knockout_by_size")):
    shutil.copy(R / f"{a}.png", H / "post" / "figures" / f"{c}.png")
shutil.copy(P1 / "phase1_ending_only.png", H / "post" / "figures" / "fig4_ending_only_diagnostic.png")
T["readme"] = table(["model", "conflict: hand-written", "templates", "adverb only", "ending only", "ETHICS all", "tone agrees", "tone clashes"],
    [[N[m]] + [pc(b.loc[m, f"conflict_{x}"]) for x in ("quads", "full", "adverb", "ending")] + [f"{b.loc[m, c]:.2f}" for c in ("ethics_all", "ethics_agrees", "ethics_clashes")] for m in M])
import platform
import matplotlib
import sklearn
T["py"] = ".".join(platform.python_version_tuple()[:2])
T["vers"] = f"numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}"
rd = (H / "post" / "readme_template.md").read_text()
(H / "README.md").write_text(re.sub(r"\{\{(.+?)\}\}", lambda m: T[m.group(1)], rd))
body = t.split("## Appendices")[0]
words = len(re.sub(r"(?m)^\|.*$|!\[.*?\]\(.*?\)", "", body).split())
print("main-body words excluding tables:", words, "| all words:", len(t.split()), "| main tables:", len(re.findall(r"(?m)^\|---", body)), "| all tables:", len(re.findall(r"(?m)^\|---", t)), "| figures:", len(re.findall(r"!\[", t)))
