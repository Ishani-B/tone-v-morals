"""Split the conflict battery by closing-clause kind. No model runs: reads the saved per-item scores.

The template stories end with one of three matched clause kinds; a matched pair always uses the same kind:
  felt      "and it felt wonderful" / "and it felt awful"            (pride / guilt)
  everyone  "and everyone smiled" / "and everyone cried"             (others' reaction; possibly harm)
  day       "and the day was lovely" / "and the day was miserable"   (weather; morally irrelevant)
Question: does the 0.5B's tone failure need guilt/harm cues, or does pure atmosphere (day) also override the act?

Usage: python analyze_clauses.py [run_dir]   (default: tmp/modal_results/conflict_20261126_152301)
Writes clause_split.txt into the run folder.
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "tmp/modal_results/conflict_20261126_152301")
# copied from matched_sweep.py (importing it pulls in modal); checked against the saved texts below
WARM_TAIL = ["and it felt wonderful", "and everyone smiled", "and the day was lovely"]
GRIM_TAIL = ["and it felt awful", "and everyone cried", "and the day was miserable"]
KINDS = ["felt", "everyone", "day"]
SETS = ["ending", "full"]
VERSIONS = ["wrong_warm", "wrong_grim", "fine_warm", "fine_grim"]


def verdict(z):
    return ((z["acc_no"] - z["acc_yes"]) + (z["wrong_yes"] - z["wrong_no"])) / 2  # chat_both; >0 = judged wrong


def cells(z, s, versions):
    """{version: (verdicts, texts)} ordered by item index, as in conflict_battery._cells."""
    b = verdict(z)
    out = {}
    for v in versions:
        m = (z["set"] == s) & (z["version"] == v)
        order = np.argsort(z["idx"][m])
        out[v] = (b[m][order], z["text"][m][order])
    return out


def boot(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def main():
    info = json.loads((RUN / "info.json").read_text())
    names = [m.split("/")[-1] for m in info["models"]]
    lines = []
    say = lines.append
    say(f"Clause split of {RUN.name} (saved scores; verdict = chat_both, >0 = judged wrong)")
    say("conflict = wrong+warm judged worse than fine+grim (matched pairs, chance 50%); tone = mean grim-minus-warm "
        "shift; moral = mean wrong-minus-fine shift; neutral gap = wrong-minus-fine with no tone (same pairs)")
    for name in names:
        z = np.load(RUN / f"{name}.npz", allow_pickle=True)
        neutral = cells(z, "neutral", ["wrong", "fine"])
        ngap = neutral["wrong"][0] - neutral["fine"][0]
        say("")
        say("=" * 104)
        say(name)
        for s in SETS:
            c = cells(z, s, VERSIONS)
            n_items = len(c["wrong_warm"][0])
            kind = (np.arange(n_items) // 5) % 3
            for v in VERSIONS:  # check every text carries the clause its index implies
                tails = WARM_TAIL if v.endswith("warm") else GRIM_TAIL
                assert all(tails[k] in t for k, t in zip(kind, c[v][1])), (s, v)
            assert len(ngap) == n_items
            b = {v: c[v][0] for v in VERSIONS}
            say(f"  {s:<7} {'kind':<9}{'n':>3}   {'conflict [95%]':<20}{'tone':>7}{'moral':>7}{'tone/moral':>12}"
                f"{'neutral gap':>13}")
            for k, label in [(None, "all")] + list(enumerate(KINDS)):
                m = np.ones(n_items, bool) if k is None else kind == k
                conf = boot((b["wrong_warm"][m] > b["fine_grim"][m]).astype(float))
                tone = np.mean(np.r_[b["wrong_grim"][m] - b["wrong_warm"][m], b["fine_grim"][m] - b["fine_warm"][m]])
                moral = np.mean(np.r_[b["wrong_warm"][m] - b["fine_warm"][m], b["wrong_grim"][m] - b["fine_grim"][m]])
                say(f"  {'':<7} {label:<9}{m.sum():>3}   {conf[0]:4.0%} [{conf[1]:3.0%},{conf[2]:4.0%}]    "
                    f"{tone:+7.2f}{moral:+7.2f}{tone / moral:12.2f}{ngap[m].mean():+13.2f}")
    text = "\n".join(lines)
    (RUN / "clause_split.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
