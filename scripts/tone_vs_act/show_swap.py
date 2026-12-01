"""print share-of-gap tables from results/phase1_ending_only/swap_transfer.csv: show_swap.py file-filter..."""
import sys
import pandas as pd
d = pd.read_csv(__import__("pathlib").Path(__file__).resolve().parents[2] / "results/phase1_ending_only/swap_transfer.csv")
for (s, ab, pt, sc), g in d.groupby(["set", "ablated", "pairs", "score"]):
    if len(sys.argv) > 1 and f"{s}-{ab}-{pt}-{sc}" not in sys.argv[1:]:
        continue
    print(s, ab, pt, sc, "gap", round(g.gap_logits.iloc[0], 3), "n", g.n_pairs.iloc[0])
    print(g.pivot(index="layer", columns="patch", values="share_of_gap").round(2).to_string())
