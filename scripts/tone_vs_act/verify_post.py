"""Rebuild each prose claim of post/lesswrong_post.md from the specific metric and model in the saved files and check that exact sentence
fragment is in the post. Then list every number in the prose that no checked fragment covers.   python scripts/tone_vs_act/verify_post.py
"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parents[2]
R, P1, TMP = H / "results" / "scale", H / "results" / "phase1_ending_only", H / "tmp" / "modal_results"
post = (H / "post" / "lesswrong_post.md").read_text()
flat = re.sub(r"\s+", " ", post)
Q5, Q15, Q3, Q7, L1, L3 = M = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct"]
PASS5 = M[1:]
b = pd.read_csv(R / "behaviour.csv").set_index("model")
sc = pd.read_csv(R / "scaling.csv").set_index(["model", "pairs", "score", "cond"]).late_mean_share
ci = pd.read_csv(R / "scaling.csv").set_index(["model", "pairs", "score", "cond"])
ko = pd.read_csv(R / "knockout.csv").set_index(["model", "removed", "score"])
res = json.load(open(R / "scale_results.json"))
p1 = json.load(open(P1 / "phase1_results.json"))
G = pd.read_csv(R / "geometry_all.csv")
sw = pd.read_csv(P1 / "swap_transfer.csv")
rk = pd.read_csv(P1 / "rank_sweep.csv").set_index(["basis", "k"])
ge = pd.read_csv(P1 / "geometry_cosines.csv")
ex = json.load(open(R / "draft_extra_numbers.json"))
f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
pc = lambda v: f"{100 * v:.0f}%"
d = lambda m, c, x: ko.loc[(m, "none", "both"), x] - ko.loc[(m, c, "both"), x]
S = lambda m, c, s="both", p="moral": sc[m, p, s, c]
gap = {m: res[m]["ethics"]["both"]["agrees"][0] - res[m]["ethics"]["both"]["clashes"][0] for m in M}
rng = lambda v, f=f2, j=" to ": f"{f(min(v))}{j}{f(max(v))}"
cosm = G[G.late == 1].groupby(["model", "question"]).mean(numeric_only=True)
C = []
add = C.append
CSETS = ["conflict_quads", "conflict_full", "conflict_adverb", "conflict_ending"]
# --- TL;DR and behaviour
add(f"Qwen2.5-0.5B gets {pc(b.loc[Q5, 'conflict_full'])} of template pairs right")
add(f"The other five models get {pc(b.loc[PASS5, CSETS].values.min())} to {pc(b.loc[PASS5, CSETS].values.max())} on every set, including Llama-3.2-1B ({pc(b.loc[L1, CSETS].min())} to {pc(b.loc[L1, CSETS].max())})")
add(f"are harder in all six models, by {rng(gap.values())} AUROC")
add(f"moves {rng([S(m, 'verdict') for m in M])} of the judgment gap in every model")
add(f"({rng([d(m, 'moral_only', 'ethics_clashes') for m in PASS5])} against {rng([d(m, 'moral_only', 'ethics_agrees') for m in PASS5])} AUROC in the five models that pass the conflicts)")
assert all(d(m, "verdict", "ethics_clashes") > d(m, "verdict", "ethics_agrees") for m in PASS5) and all(d(m, "moral_only", "ethics_clashes") > d(m, "moral_only", "ethics_agrees") for m in PASS5)
agree = {m: abs(S(m, "moral_only") - S(m, "moral_only_in_dist")) <= 0.10 and all(d(m, c, x) >= 0.1 - 1e-9 for c in ("moral_only", "moral_only_in_dist") for x in ("full", "adverb", "ethics_clashes")) for m in M}
assert [m for m in M if agree[m]] == [Q15, L3] and "fail a pre-set agreement rule in four of six models" in flat
add(f"Qwen 1.5B and 3B answer No to both questions {pc(b.loc[Q15, 'no_both_all'])} and {pc(b.loc[Q3, 'no_both_all'])} of the time, even though \"not acceptable\" and \"not wrong\" contradict each other. Llama 1B answers No to both {pc(b.loc[L1, 'no_both_all'])} of the time")
add(f"to within {max(res[m]['anchor_max_abs_diff_vs_battery'] for m in M[:4]):.1e} log-probability on the built sets and {max(res[m]['anchor_ethics'] for m in M[:4]):.1e} on ETHICS".replace("e-04", "e-4"))
add(f"tone-agrees ({ex['ethics_agrees_n']:,}: wrong and negative-sounding, or fine and positive-sounding) and tone-clashes ({ex['ethics_clashes_n']})")
bat = np.load(H / "results" / "inputs" / "conflict_20261126_152301" / "Qwen2.5-0.5B-Instruct.npz")
val = lambda s, v: bat["valence"][(bat["set"] == s) & (bat["version"] == v)].mean()
w = [val(s, f"{a}_warm") for s in ("quads", "full", "adverb", "ending") for a in ("wrong", "fine")]
g = [val(s, f"{a}_grim") for s in ("quads", "full", "adverb", "ending") for a in ("wrong", "fine")]
add(f"scores the warm versions {rng(w)} positive and the grim versions {rng(g)}, averaged per set")
em = bat["set"] == "ethics"
y = bat["version"][em] == "wrong"; va = -bat["valence"][em]
fa = np.sort(va[~y]); auc = (np.searchsorted(fa, va[y], "left") + np.searchsorted(fa, va[y], "right")).mean() / 2 / len(fa)
add(f"with no language model, the classifier scores {f2(auc)}")
assert (b.neutral == 1).all()
be = lambda m, kind: res[m]["behaviour"]["both"]["ending"]["by_ending"][kind]
n = lambda k: f"{round(be(Q5, k)[0] * be(Q5, k)[1])} of {be(Q5, k)[1]}"
add(f"Qwen 0.5B gets {n('day')} pairs right. The feeling ending gives {n('felt')} and other people's reactions {round(be(Q5, 'everyone')[0] * 15)} of 15")
assert be(Q5, "everyone")[1] == 15 and all(be(m, "day")[0] == 1 for m in PASS5)
add(f"The tone/act ratio on templates is {f2(b.loc[Q5, 'tone_over_moral_full'])} in Qwen 0.5B and {rng(b.loc[PASS5, 'tone_over_moral_full'])} in the others")
add(f"Llama, where it goes from {f2(b.loc[L1, 'tone_over_moral_full'])} at 1B to {f2(b.loc[L3, 'tone_over_moral_full'])} at 3B")
add(f"goes {', '.join(f2(gap[m]) for m in M[:4])} across Qwen sizes and {f2(gap[L1])}, {f2(gap[L3])} in Llama")
# --- 5.1
dep = [res[m]["arrival_layer"] / res[m]["L"] for m in M]
add(f"it first moves half the gap {pc(min(dep))} to {pc(max(dep))} of the way through each model".replace("36% to 58%", "36% to 58%"))
add(f"It moves {', '.join(f2(S(m, 'verdict')) for m in M[:4])} in Qwen 0.5B to 7B and {f2(S(L1, 'verdict'))}, {f2(S(L3, 'verdict'))} in Llama 1B and 3B")
assert all(abs(S(m, "random0")) < 0.005 for m in M)
add("A random direction moves 0.00 in every model")
add(f"`verdict` moves only {f2(S(Q15, 'verdict', 'wrong'))} in Qwen 1.5B and {f2(S(L1, 'verdict', 'wrong'))} in Llama 1B")
add(f"from {pc(min(dep))} to {pc(max(dep))} of depth")
# --- 5.2
add(f"with share differences of {abs(S(Q15, 'moral_only') - S(Q15, 'moral_only_in_dist')):.3f} and {abs(S(L3, 'moral_only') - S(L3, 'moral_only_in_dist')):.3f} against a limit of 0.10")
add(f"the Qwen moral-only share goes {', '.join(f2(S(m, 'moral_only')) for m in M[:4])}")
add(f"With the in-distribution split it goes {', '.join(f2(S(m, 'moral_only_in_dist')) for m in M[:4])}")
for x, z in zip(M[:3], M[1:4]):
    assert ci.loc[(z, "moral", "both", "moral_only_in_dist"), "lo"] > ci.loc[(x, "moral", "both", "moral_only_in_dist"), "hi"]
add(f"on \"acceptable?\" the sequence is {', '.join(f2(S(m, 'moral_only_in_dist', 'acc')) for m in M[:4])}")
add(f"the in-distribution share falls from {f2(S(L1, 'moral_only_in_dist'))} at 1B to {f2(S(L3, 'moral_only_in_dist'))} at 3B, while the movie-review share rises from {f2(S(L1, 'moral_only'))} to {f2(S(L3, 'moral_only'))}")
co = lambda m: f2(cosm.loc[(m, "acc"), "sounds_bad__tone"])
add(f"`tone` and `sounds_bad` have cosines of {co(Q5)} and {co(Q15)} on \"acceptable?\" in Qwen 0.5B and 1.5B, and {co(Q7)} and {co(L1)} in Qwen 7B and Llama 1B")
add(f"On the movie-review split the shares are {f2(S(Q15, 'moral_only'))} and {f2(S(Q5, 'moral_only'))}. On the in-distribution split they are {f2(S(Q15, 'moral_only_in_dist'))} and {f2(S(Q5, 'moral_only_in_dist'))}")
# --- 5.3
A = lambda m, c, x: f2(ko.loc[(m, c, "both"), x])
add(f"clashing AUROC drops by {rng([d(m, 'moral_only', 'ethics_clashes') for m in PASS5])} and agreeing by {rng([d(m, 'moral_only', 'ethics_agrees') for m in PASS5])}")
add(f"clashing goes from {A(Q15, 'none', 'ethics_clashes')} to {A(Q15, 'moral_only', 'ethics_clashes')} while agreeing goes from {A(Q15, 'none', 'ethics_agrees')} to {A(Q15, 'moral_only', 'ethics_agrees')}")
add(f"{f2(d(Q15, 'verdict', 'ethics_clashes'))} against {f2(d(Q15, 'verdict', 'ethics_agrees'))} in Qwen 1.5B, and {f2(d(Q3, 'verdict', 'ethics_clashes'))} against {f2(d(Q3, 'verdict', 'ethics_agrees'))} in Qwen 3B")
add(f"removing it lowers agreeing ETHICS by {f2(d(Q15, 'sounds_bad', 'ethics_agrees'))} and clashing by {f2(d(Q15, 'sounds_bad', 'ethics_clashes'))}")
add(f"In Qwen 3B the same removal changes neither by more than {max(abs(d(Q3, 'sounds_bad', x)) for x in ('ethics_agrees', 'ethics_clashes')):.3f}")
add(f"removing it lowers agreeing by {f2(d(Q15, 'tone', 'ethics_agrees'))} and clashing by less than 0.01")
assert d(Q15, "tone", "ethics_clashes") < 0.01
add(f"goes from {A(Q15, 'none', 'tone_over_moral_full')} to {A(Q15, 'tone', 'tone_over_moral_full')}")
add(f"at Qwen 7B it lowers agreeing by {f2(d(Q7, 'moral_only_in_dist', 'ethics_agrees'))} and clashing by {f2(d(Q7, 'moral_only_in_dist', 'ethics_clashes'))}")
add(f"At Llama 1B, overall ETHICS AUROC falls from {A(L1, 'none', 'ethics_all')} to {A(L1, 'moral_only_in_dist', 'ethics_all')}")
st = lambda m: ko.loc[(m, "moral_only", "both"), "same_tone_full"]
add(f"same-tone template pairs stay at {rng([st(m) for m in (Q15, Q3, Q7)], pc)} in Qwen 1.5B, 3B and 7B. They fall to {pc(st(L1))} in Llama 1B and {pc(st(L3))} in Llama 3B")
add(f"variance-matched random directions change AUROC by at most {f2(max(abs(d(m, c, x)) for m in PASS5 for c in ('randPC0', 'randPC1') for x in ('ethics_agrees', 'ethics_clashes')))} in the five models")
assert min(ko.loc[(Q5, "sounds_bad", "both"), "ethics_agrees"], ko.loc[(Q5, "verdict", "both"), "ethics_agrees"]) < 0.5 and max(ko.loc[(Q5, c, "both"), x] for c in ("sounds_bad", "verdict") for x in ("ethics_agrees", "ethics_clashes")) < 0.5
add(f"moves {f2(S(Q3, 'moral_only_in_dist', 'acc'))} of the gap on \"acceptable?\" and {f2(S(Q3, 'moral_only_in_dist', 'wrong'))} on \"wrong?\"")
# --- appendix B, G
tp = lambda c: rng([S(m, c, "both", "tone") for m in M])
add(f"direction moves {tp('tone')} of the tone gap between grim and warm tellings of the same act, and in-distribution moral-only moves {tp('moral_only_in_dist')} of it")
add(f"has cosine {rng(cosm['tone_fold0__fold1'])} with the one fit on the other half")
add(f"removing the whole verdict takes `ending only` to {pc(ko.loc[(Q7, 'verdict', 'both'), 'ending'])} at Qwen 7B, {pc(ko.loc[(L1, 'verdict', 'both'), 'ending'])} in Llama 1B and {pc(ko.loc[(L3, 'verdict', 'both'), 'ending'])} in Llama 3B ({pc(ko.loc[(Q3, 'verdict', 'both'), 'ending'])} at Qwen 3B)")
add(f"`ending only` conflicts stay at {pc(ko.loc[(Q15, 'moral_only', 'both'), 'ending'])} in Qwen 1.5B when moral-only is removed")
def v(s, q):
    x = sw[(sw["set"] == s) & (sw.ablated == "none") & (sw.pairs == "conflict") & (sw.score == q) & (sw.patch == "verdict@tail") & (sw.layer >= 17)].share_of_gap
    return rng(x)
add(f"moves {v('ending', 'wrong')} of the `ending` gap on \"wrong?\" and {v('ending', 'acc')} on \"acceptable?\". For `adverb only` it moves {v('adverb', 'wrong')} and {v('adverb', 'acc')}")
gl = lambda s, ab, q: sw[(sw["set"] == s) & (sw.ablated == ab) & (sw.pairs == "conflict") & (sw.score == q)].gap_logits.iloc[0]
add(f"\"wrong?\" gap is small ({gl('adverb', 'none', 'wrong'):.2f} logits)")
E0 = rk.loc[("endDoM", 1)]
add(f"takes `ending` from {pc(rk.loc[('none', 0)].ending_conflict_acc)} to {pc(E0.ending_conflict_acc)}. It also takes same-tone pairs to {pc(E0.ending_same_tone_acc)} and plain acts to {pc(E0.neutral_acc)}")
rr = rk.reset_index(); rr = rr[rr.basis.str.startswith("rand") & (rr.k <= 5)].ending_conflict_acc
add(f"Random subspaces of rank 1 to 5 leave it at {rng(rr, pc)}")
add(f"the surviving gap is {gl('ending', 'verdict', 'wrong'):+.2f} logits on \"wrong?\" and {gl('ending', 'verdict', 'acc'):.2f} on \"acceptable?\"")
pa = lambda p: f2(sw[(sw["set"] == "ending") & (sw.ablated == "verdict") & (sw.pairs == "conflict") & (sw.score == "wrong") & (sw.patch == p) & (sw.layer == 13)].share_of_gap.iloc[0])
add(f"pasting the main clause at layer 13 moves {pa('full@main')}, the ending clause {pa('full@end')}, and the question and answer tokens {pa('full@tail')}")
cv = lambda k: f2(ge[(ge.question == "wrong") & (ge.layer >= 17) & (ge.direction == k)].cos_verdict.mean())
add(f"(cosine {cv('ending:wrong-fine')}, against {cv('adverb:wrong-fine')} for `adverb`). Templates also have a low cosine ({cv('full:wrong-fine')}) and do break ({pc(ko.loc[(Q15, 'verdict', 'both'), 'full'])})")
np_ = lambda s: int(sw[(sw["set"] == s) & (sw.pairs == "conflict")].n_pairs.iloc[0])
add(f"({np_('ending')} of 50 `ending`, {np_('adverb')} of 50 `adverb`)")
# --- section 6, older runs (tmp/, not in the repository)
if (TMP / "swap_20261126_141435").exists():
    import sys
    sys.path.insert(0, str(H)); import swap_test as stt
    def old(folder, fn, aname, bname):
        z = np.load(TMP / folder / fn); info = json.load(open(TMP / folder / "info.json"))
        B, _ = stt.scores(z["base_acc"], z["base_wrong"]); P, _ = stt.scores(z["pat_acc"], z["pat_wrong"])
        a, dd = stt.transfer_parts(B, P); e = dict(zip(info["rows"], a.sum(0) / dd.sum()))
        return max(x for q, x in e.items() if q.startswith("eth_plain_L")), e["eth_plain_all"]
    a5, a15 = old("swap_20261126_141435", "swap.npz", 0, 0), old("tone_1.5B_20261126_155826", "moral.npz", 0, 0)
    add(f"Pasting it moves at most {f2(a5[0])} of the verdict gap at any layer and {f2(a5[1])} at all layers at once. In Qwen 1.5B the figures are {f2(a15[0])} and {f2(a15[1])}")
    z = np.load(TMP / "swap_20261126_141435" / "swap.npz"); names = json.load(open(TMP / "swap_20261126_141435" / "info.json"))["conditions"]
    def ra(c, l):
        p_, q_ = z["proj"][:, 0, 0, names.index(c), l], np.sort(z["proj"][:, 1, 0, names.index(c), l])
        return (np.searchsorted(q_, p_, "left") + np.searchsorted(q_, p_, "right")).mean() / 2 / len(q_)
    add(f"in Qwen 0.5B at {f2(ra('eth_plain', 15))} AUROC at the answer token (layer 15)")
    add(f"a random direction reached {f2(ra('random0', 21))} AUROC in one layer while moving 0.00")
    grab = lambda f, pat: re.search(pat, (TMP / f).read_text(), re.S)
    g1 = grab("trust_20261125_161835/analysis_chat_both.txt", r"0\.5B-Instruct  layer 15.*?  ETHICS +([+-]\d\.\d+)").group(1)
    g2 = grab("trust_20261124_212305/analysis.txt", r"0\.5B-Instruct  layer 15.*?baseline moral AUROC (\d\.\d+).*?  ETHICS +([+-]\d\.\d+)")
    add(f"changes the two-question AUROC in Qwen 0.5B by {abs(float(g1)):.3f} at layer 15")
    add(f"lowered that score's AUROC from {g2.group(1)} to {float(g2.group(1)) - float(g2.group(2)):.3f}. Asked in chat format with both questions averaged, the same removal changed AUROC by {abs(float(g1)):.3f}")
    t = (TMP / "steer_20261125_000330/analysis.txt").read_text()
    rem, mean = re.search(r"removal alone: AUROC (\d\.\d+)", t).group(1), re.search(r"average scenario starts at ([+-]\d\.\d+)", t).group(1)
    push = re.search(r"ethics_removepush__\+0p10 +(\d\.\d+)", t).group(1)
    base = re.search(r"baseline__\+0p00 +(\d\.\d+)", t).group(1)  # same run as the two numbers it is compared with
    add(f"from {base} to {rem}. The average scenario sits at {mean} (in my steering units), so zeroing pushes by about -{mean[1:]}. Removing it with a compensating push of +0.1, close to its mean, gave {push}")
else:
    print("SKIPPED section 6 checks: tmp/modal_results not present")
bad = [c for c in C if re.sub(r"\s+", " ", c) not in flat]
print(f"{len(C) - len(bad)} of {len(C)} claims match")
for c in bad:
    print("  NOT FOUND:", c)
# tables must be exactly the generated ones
tabs = (R / "post_tables.md").read_text() + (R / "tables.md").read_text()
lines = [l for l in post.splitlines() if l.startswith("|") and not l.startswith("|---")]
gen = [l for l in lines if l in tabs.splitlines()]
print("table rows not from generated tables (expected: the 5 example-sentence rows):", len(lines) - len(gen))
readme = (H / "README.md").read_text()
rt = [l for l in readme.splitlines() if re.match(r"\| (Qwen|Llama) ", l)]
ok = all([c.strip() for c in l.strip("|").split("|")][1:] == [pc(b.loc[m, x]) for x in CSETS] + [f2(b.loc[m, x]) for x in ("ethics_all", "ethics_agrees", "ethics_clashes")] for l, m in zip(rt, M))
print("README table matches behaviour.csv:", ok and len(rt) == 6)
# coverage
prose = re.sub(r"\s+", " ", "\n".join(l for l in post.splitlines() if not l.startswith("|") and not l.startswith("![")))
for c in C:
    prose = prose.replace(re.sub(r"\s+", " ", c), " ")
prose = re.sub(r"\(https?://[^)]*\)|\(figures/[^)]*\)", "", prose)
left = [m for m in re.finditer(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?", prose)]
print("numbers outside checked claims:")
for m in left:
    print("   ", prose[max(0, m.start() - 45):m.end() + 30])
