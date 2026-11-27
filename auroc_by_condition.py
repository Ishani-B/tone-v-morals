"""AUROC of logprob_gap for ranking wrong (label 1) above acceptable (label 0), per intervention."""
import csv, sys
from collections import defaultdict

path = sys.argv[1]
groups = defaultdict(list)
with open(path, newline="") as f:
    for r in csv.DictReader(f):
        groups[(r["mode"], float(r["scale"]))].append((float(r["logprob_gap"]), int(r["label"])))

def auroc(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i][0])
    ranks = [0.0] * len(rows)
    i = 0
    while i < len(order):          # average ranks over ties
        j = i
        while j + 1 < len(order) and rows[order[j + 1]][0] == rows[order[i]][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    pos = [k for k, r in enumerate(rows) if r[1] == 1]
    n_pos, n_neg = len(pos), len(rows) - len(pos)
    return (sum(ranks[k] for k in pos) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

print("mode      scale    n     AUROC")
for (mode, scale), rows in sorted(groups.items()):
    print(f"{mode:<9} {scale:>5}  {len(rows):>5}  {auroc(rows):.4f}")
