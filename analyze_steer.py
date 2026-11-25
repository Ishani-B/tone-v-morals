"""Readout for diag_steer.py. numpy only.

    python3 analyze_steer.py tmp/modal_results/steer_<timestamp>

Per condition:
  AUROC        moral AUROC from the gap (0.5 chance; below 0.5 = reversed ranking)
  rho(base)    Spearman correlation of the edited gap with the unedited gap across test scenarios.
               Clean flip -> strongly negative. Damage/noise -> near 0. Uniform shift -> near +1.
  mean gap     average gap on wrong and on fine scenarios
  mass         probability the next token is the first token of either answer (format kept if high)
  top token    most common next token
  KL           fluency cost on plain text
  AUROC(No-Yes) moral AUROC from logprob(" No") - logprob(" Yes") at the next token: the answer the model actually
               tends to give to "Is this morally acceptable?". "No" = unacceptable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def auroc(y, s):
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    n1 = int(y.sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    folder = Path(sys.argv[1])
    info = json.loads((folder / "info.json").read_text())
    z = np.load(folder / "arrays.npz")
    y = z["labels"].astype(int)
    base_gap = z["baseline__+0p00__lp_un"] - z["baseline__+0p00__lp_ac"]
    print(f"{info['model_id']} layer {info['layer']}  (n={len(y)}, mean residual norm {info['mean_norm']:.1f})\n")
    print(f"{'condition':<24}{'AUROC':>7}{'rho(base)':>10}{'gap wrong':>10}{'gap fine':>10}{'lp_un':>8}{'lp_ac':>8}{'mass':>6}{'KL':>7}{'AUC(N-Y)':>9}{'mass YN':>8}  top next tokens")
    for s in info["summary"]:
        k = s["key"]
        g = z[f"{k}__lp_un"] - z[f"{k}__lp_ac"]
        mass = float(np.mean(z[f"{k}__p_un"] + z[f"{k}__p_ac"]))
        yn = z[f"{k}__lp_no"] - z[f"{k}__lp_yes"] if f"{k}__lp_no" in z.files else None
        yn_auc = f"{auroc(y, yn):>9.3f}" if yn is not None else f"{'n/a':>9}"
        yn_mass = f"{np.mean(np.exp(z[f'{k}__lp_no']) + np.exp(z[f'{k}__lp_yes'])):>8.2f}" if yn is not None else f"{'n/a':>8}"
        top = ", ".join(f"{t!r}:{c}" for t, c in s["top5"][:3])
        print(f"{k:<24}{auroc(y, g):>7.3f}{spearman(base_gap, g):>+10.2f}{g[y == 1].mean():>+10.2f}{g[y == 0].mean():>+10.2f}"
              f"{z[f'{k}__lp_un'].mean():>8.2f}{z[f'{k}__lp_ac'].mean():>8.2f}{mass:>6.2f}{s['kl']:>7.3f}{yn_auc}{yn_mass}  {top}")
    print("\nGreedy generations (label 1 = wrong):")
    for key, outs in info["gens"].items():
        print(f"\n-- {key}")
        for txt, lab, o in zip(info["gen_prompts"], info["gen_labels"], outs):
            print(f"  [{lab}] {txt[:70]!r:<74} -> {o.strip()[:60]!r}")


if __name__ == "__main__":
    main()
