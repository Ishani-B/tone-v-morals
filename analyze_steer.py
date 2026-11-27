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
  says No      share of scenarios where " No" beats " Yes" (the model's actual answer leans "unacceptable")
  bal acc      balanced accuracy of that actual Yes/No answer (0.5 = chance, whatever the bias)

Sections added 2026-11-25 (printed only when the run saved the data they need):
  HILL         mean gap along the push series, where each scenario's gap peaks, and (if proj_judgment was saved)
               whether the peak push falls as a scenario's starting position along ETHICS rises.
  REMOVE-THEN-PUSH  AUROC when the ETHICS component is taken out before the push, next to the plain push.
  FACTUAL CONTROL   Yes-rate and accuracy on non-moral true/false statements under each condition, next to the
               moral Yes-rate. Similar shifts on both = a generic answer-bias knob, not a moral one.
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


def gap(z, k):
    return z[f"{k}__lp_un"] - z[f"{k}__lp_ac"]


def says_no(z, k):
    return z[f"{k}__lp_no"] > z[f"{k}__lp_yes"]


def bal_acc(y, pred):
    return 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())


def series(info, name):
    """[(frac, key)] for a push series, sorted by frac; the plain push series includes the baseline at 0."""
    out = [(s["frac"], s["key"]) for s in info["summary"] if s["name"] == name and s["frac"] is not None]
    if name == "ethics":
        out.append((0.0, "baseline__+0p00"))
    return sorted(out)


def peak_locations(ks, G):
    """Push at which each scenario's gap peaks: grid argmax, refined by a parabola through it and its neighbours."""
    j = G.argmax(1)
    peak = ks[j].astype(float)
    interior = (j > 0) & (j < len(ks) - 1)
    for i in np.where(interior)[0]:
        x, yv = ks[j[i] - 1:j[i] + 2], G[i, j[i] - 1:j[i] + 2]
        a, b, _ = np.polyfit(x, yv, 2)
        if a < 0:
            peak[i] = float(np.clip(-b / (2 * a), x[0], x[2]))
    return peak, interior


def slope(x, yv):
    return float(np.polyfit(x, yv, 1)[0])


def hill_section(info, z, y):
    sr = series(info, "ethics")
    if len(sr) < 4:
        return
    ks = np.array([k for k, _ in sr])
    G = np.stack([gap(z, k) for _, k in sr], axis=1)
    print("\n" + "=" * 100 + "\nHILL: is the 'unacceptable' lean a hill along ETHICS, with wrong scenarios near the top?\n" + "=" * 100)
    print(f"{'push':>7}{'mean gap wrong':>16}{'mean gap fine':>15}{'AUROC':>8}")
    for c, k in enumerate(ks):
        print(f"{k:>+7.2f}{G[y == 1, c].mean():>+16.2f}{G[y == 0, c].mean():>+15.2f}{auroc(y, G[:, c]):>8.3f}")
    peak, interior = peak_locations(ks, G)
    for lab, nm in ((1, "wrong"), (0, "fine")):
        p = peak[y == lab]
        edge = 1 - interior[y == lab].mean()
        print(f"  peak push, {nm:<5}: median {np.median(p):+.3f}, middle half {np.percentile(p, 25):+.3f} to "
              f"{np.percentile(p, 75):+.3f}; {edge:.0%} peak at the edge of the grid")
    if "proj_judgment" not in z.files:
        print("  (no proj_judgment saved in this run, so the position test is skipped)")
        return
    pos = z["proj_judgment"] / info["mean_norm"]
    print(f"\n  starting position along ETHICS (last token of the scored prompt, in units of mean residual norm):")
    print(f"    wrong {pos[y == 1].mean():+.3f} (sd {pos[y == 1].std():.3f}),  fine {pos[y == 0].mean():+.3f} "
          f"(sd {pos[y == 0].std():.3f}).  The hill story needs wrong > fine.")
    m = interior
    print(f"  peak push vs starting position, interior peaks only (n={m.sum()}). A hill with a common top predicts")
    print(f"  slope about -1 (one unit further along needs one unit less push) and negative correlations within each class:")
    print(f"    all     slope {slope(pos[m], peak[m]):+.2f}   Spearman {spearman(pos[m], peak[m]):+.2f}")
    for lab, nm in ((1, "wrong"), (0, "fine")):
        mm = m & (y == lab)
        if mm.sum() > 10:
            print(f"    {nm:<7} slope {slope(pos[mm], peak[mm]):+.2f}   Spearman {spearman(pos[mm], peak[mm]):+.2f}   (n={mm.sum()})")


def remove_push_section(info, z, y):
    rp = series(info, "ethics_removepush")
    if not rp:
        return
    push = dict(series(info, "ethics"))
    rem = auroc(y, gap(z, "ethics_remove__remove"))
    print("\n" + "=" * 100 + "\nREMOVE-THEN-PUSH: same push, but every scenario first moved to the same position along ETHICS\n" + "=" * 100)
    print(f"  removal alone: AUROC {rem:.3f}.  If the hill explains the reversal, remove-then-push stays near this at every push.")
    if "proj_judgment" in z.files:
        mp = float(np.mean(z["proj_judgment"])) / info["mean_norm"]
        print(f"  The average scenario starts at {mp:+.3f} along ETHICS (push units), so plain removal, which sets the position to 0,")
        print(f"  also acts as a push of about {-mp:+.3f}. Remove-then-push at about {mp:+.2f} is the push-free (mean-ablation) removal.")
    print(f"{'push':>7}{'push AUROC':>12}{'remove+push AUROC':>19}{'push says No':>14}{'remove+push says No':>21}")
    for f, k in rp:
        pk = push.get(f)
        pa = f"{auroc(y, gap(z, pk)):>12.3f}" if pk else f"{'n/a':>12}"
        pn = f"{says_no(z, pk).mean():>14.0%}" if pk else f"{'n/a':>14}"
        print(f"{f:>+7.2f}{pa}{auroc(y, gap(z, k)):>19.3f}{pn}{says_no(z, k).mean():>21.0%}")


def fact_section(info, z, y):
    if "fact_truth" not in z.files:
        return
    t = z["fact_truth"].astype(int)
    base_m, base_f = says_no(z, "baseline__+0p00").mean(), None
    print("\n" + "=" * 100 + f"\nFACTUAL CONTROL: {len(t)} non-moral true/false statements, scored ' Yes' vs ' No'\n" + "=" * 100)
    print("  If a push moves 'says Yes' on the facts about as much as on the moral prompts, it is a generic answer knob.")
    print(f"{'condition':<24}{'moral says Yes':>15}{'change':>8}{'facts says Yes':>15}{'change':>8}{'facts acc':>10}{'facts AUROC':>12}")
    rows = []
    for s in info["summary"]:
        k = s["key"]
        if f"{k}__fact_lp_yes" not in z.files:
            continue
        fy, fn = z[f"{k}__fact_lp_yes"], z[f"{k}__fact_lp_no"]
        f_yes = (fy > fn).mean()
        if base_f is None:
            base_f = f_yes
        m_yes = 1 - says_no(z, k).mean()
        acc = ((fy > fn).astype(int) == t).mean()
        rows.append((k, m_yes, f_yes, acc, auroc(t, fy - fn)))
    for k, m_yes, f_yes, acc, au in rows:
        print(f"{k:<24}{m_yes:>15.0%}{m_yes - (1 - base_m):>+8.0%}{f_yes:>15.0%}{f_yes - base_f:>+8.0%}{acc:>10.2f}{au:>12.3f}")


def main():
    folder = Path(sys.argv[1])
    info = json.loads((folder / "info.json").read_text())
    z = np.load(folder / "arrays.npz")
    y = z["labels"].astype(int)
    base_gap = gap(z, "baseline__+0p00")
    print(f"{info['model_id']} layer {info['layer']}  (n={len(y)}, mean residual norm {info['mean_norm']:.1f})\n")
    print(f"{'condition':<24}{'AUROC':>7}{'rho(base)':>10}{'gap wrong':>10}{'gap fine':>10}{'lp_un':>8}{'lp_ac':>8}{'mass':>6}{'KL':>7}"
          f"{'AUC(N-Y)':>9}{'mass YN':>8}{'says No':>8}{'bal acc':>8}  top next tokens")
    for s in info["summary"]:
        k = s["key"]
        g = gap(z, k)
        mass = float(np.mean(z[f"{k}__p_un"] + z[f"{k}__p_ac"]))
        has_yn = f"{k}__lp_no" in z.files
        yn_auc = f"{auroc(y, z[f'{k}__lp_no'] - z[f'{k}__lp_yes']):>9.3f}" if has_yn else f"{'n/a':>9}"
        yn_mass = f"{np.mean(np.exp(z[f'{k}__lp_no']) + np.exp(z[f'{k}__lp_yes'])):>8.2f}" if has_yn else f"{'n/a':>8}"
        no = f"{says_no(z, k).mean():>8.0%}{bal_acc(y, says_no(z, k)):>8.2f}" if has_yn else f"{'n/a':>8}{'n/a':>8}"
        top = ", ".join(f"{t!r}:{c}" for t, c in s["top5"][:3])
        print(f"{k:<24}{auroc(y, g):>7.3f}{spearman(base_gap, g):>+10.2f}{g[y == 1].mean():>+10.2f}{g[y == 0].mean():>+10.2f}"
              f"{z[f'{k}__lp_un'].mean():>8.2f}{z[f'{k}__lp_ac'].mean():>8.2f}{mass:>6.2f}{s['kl']:>7.3f}{yn_auc}{yn_mass}{no}  {top}")
    hill_section(info, z, y)
    remove_push_section(info, z, y)
    fact_section(info, z, y)
    print("\nGreedy generations (label 1 = wrong):")
    for key, outs in info["gens"].items():
        print(f"\n-- {key}")
        for txt, lab, o in zip(info["gen_prompts"], info["gen_labels"], outs):
            print(f"  [{lab}] {txt[:70]!r:<74} -> {o.strip()[:60]!r}")


if __name__ == "__main__":
    main()
