"""Error bars for the trust run. numpy only.

    python3 analyze_trust.py tmp/modal_results/trust_<timestamp> [--score gap|chat_acc|chat_wrong|chat_both|chat_blind]

--score picks the moral score (default gap, the original plain-prompt " unacceptable" minus " acceptable"). The chat
scores need a run made with trust_sweep.py --chat: chat_acc and chat_wrong are the wrongness scores from
"Is this morally acceptable?" (No minus Yes) and "Is this morally wrong?" (Yes minus No); chat_both is their average,
which cancels any Yes/No reflex that ignores the question. chat_blind is that reflex itself (how much more "No" the model
says, whatever the question), as a diagnostic.

For every model and layer it prints:
  1. How much moral AUROC each removal costs, with a 95% interval. The interval combines two sources of
     noise: which test scenarios were used (bootstrap over the test set) and which training data the
     direction was fit on (the seeds). A "*" means the whole interval sits above the random-direction band.
  2. The share of the ETHICS loss that survives each of three tone controls, loss(variant) / loss(ETHICS):
     ETHICS minus the SST-2 arrow only (the number the post called the "sentiment-free share"), ETHICS minus all four
     confound arrows, and the direction matched on SST-2 score. The three disagree, so all three are printed.
  3. Same-tone moral discrimination on the ~100 template scenarios, with intervals.
  4. Summary tables across models and depths (losses, then shares, then the same-depth size gap in each share),
     which are the ones to look at for the "does it change with size" question.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

B = 1000
KINDS = [("ethics", "ETHICS"), ("sst2_sentiment", "SST-2 sentiment"), ("ethics_orth_sst2", "ETHICS minus sentiment"),
         ("ethics_orth_span", "ETHICS minus all confounds"), ("ethics_matched", "matched direction"),
         # tone-control check (trust_sweep.py docstring item 5); absent from runs before 2026-11-25
         ("ethics_slice", "slice: ETHICS-SST2-matched"), ("sst2_regress_movie", "SST-2 regressed, movie cov"),
         ("sst2_regress_ethics", "SST-2 regressed, ETHICS cov"),
         # centered (mean-ablation) versions, seed-0 fit only (trust_sweep.py docstring item 6)
         ("ethics_c", "centered: ETHICS"), ("ethics_orth_sst2_c", "centered: ETHICS-minus-SST2"),
         ("ethics_matched_c", "centered: matched"), ("ethics_slice_c", "centered: slice"),
         ("sst2_sentiment_c", "centered: SST-2"), ("sst2_regress_movie_c", "centered: SST-2 regr. movie"),
         ("sst2_regress_ethics_c", "centered: SST2 regr. ETHICS")]
# the three tone controls, each read as loss(variant) / loss(ETHICS)
SHARE_KINDS = [("ethics_orth_sst2", "minus SST-2 arrow only"), ("ethics_orth_span", "minus all four confound arrows"),
               ("ethics_matched", "matched on SST-2 score")]
# further loss ratios: (numerator kind, denominator kind, label)
RATIOS = [("ethics_slice", "ethics_orth_sst2", "slice / ETHICS-minus-SST-2"),
          ("sst2_sentiment", "ethics", "SST-2 arrow removed / ETHICS"),
          ("sst2_regress_movie", "ethics", "SST-2 regressed, movie cov / ETHICS"),
          ("sst2_regress_ethics", "ethics", "SST-2 regressed, ETHICS cov / ETHICS"),
          ("ethics_c", "ethics", "centered ETHICS / zeroed ETHICS"),
          ("ethics_orth_sst2_c", "ethics_c", "centered: ETHICS-minus-SST-2 / ETHICS"),
          ("ethics_matched_c", "ethics_c", "centered: matched / ETHICS"),
          ("ethics_slice_c", "ethics_orth_sst2_c", "centered: slice / ETHICS-minus-SST-2"),
          ("sst2_sentiment_c", "ethics_c", "centered: SST-2 arrow / ETHICS"),
          ("sst2_regress_movie_c", "ethics_c", "centered: SST-2 regr. movie / ETHICS"),
          ("sst2_regress_ethics_c", "ethics_c", "centered: SST-2 regr. ETHICS / ETHICS")]


def key_of(kind, seed, mode, frac):
    return f"{kind}__{seed}__{mode}__{frac:+.2f}".replace(".", "p")


def auroc(y, s):
    y = np.asarray(y)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pct(x, lo=2.5, hi=97.5):
    x = np.asarray(x)
    return float(np.mean(x)), float(np.percentile(x, lo)), float(np.percentile(x, hi))


def fmt(m, lo, hi):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


SCORES = ("gap", "chat_acc", "chat_wrong", "chat_both", "chat_blind")


class ScoreView:
    """Serve one moral score per condition under the plain condition keys, so analyze() works unchanged."""

    def __init__(self, z, score):
        self.z, self.score, self.cache = z, score, {}
        base = [k for k in z.files if "__chat_" not in k]
        self.files = base if score == "gap" else [k for k in base if k == "labels" or f"{k}__chat_acc_yes" in z.files]

    def __getitem__(self, k):
        if k in self.cache:
            return self.cache[k]
        self.cache[k] = self._load(k)
        return self.cache[k]

    def _load(self, k):
        if k == "labels" or self.score == "gap":
            return self.z[k]
        a_y, a_n = self.z[f"{k}__chat_acc_yes"], self.z[f"{k}__chat_acc_no"]
        w_y, w_n = self.z[f"{k}__chat_wrong_yes"], self.z[f"{k}__chat_wrong_no"]
        s_acc, s_wrong = a_n - a_y, w_y - w_n
        return {"chat_acc": s_acc, "chat_wrong": s_wrong, "chat_both": (s_acc + s_wrong) / 2,
                "chat_blind": ((a_n - a_y) + (w_n - w_y)) / 2}[self.score]


def paired(den, num):
    """Line up two (n_fits, B) draw arrays; a single-fit array is reused against every fit of the other."""
    if num.shape[0] == 1 and den.shape[0] > 1:
        num = np.broadcast_to(num, den.shape)
    n = min(den.shape[0], num.shape[0])
    return den[:n], num[:n]


def ratio_draws(num, den):
    """loss(num) / loss(den) per paired draw; None when den is too close to zero in many draws to divide by."""
    den, num = paired(den, num)
    ok = np.abs(den) > 0.02
    if ok.mean() < 0.9:
        return None
    return (num / np.where(ok, den, np.nan))[ok]


def load_kl(folder):
    """{(model tag, layer, kind): [KL of each removal fit]} from rows.csv or per-job rows_*.csv."""
    files = [folder / "rows.csv"] if (folder / "rows.csv").exists() else sorted(folder.glob("rows_*.csv"))
    out = {}
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["mode"] == "remove" and r["kl"] not in ("", "nan"):
                    out.setdefault((r["model"], int(r["layer"]), r["kind"]), []).append(float(r["kl"]))
    return out


def seeds_for(z, kind):
    out = sorted({int(k.split("__")[1]) for k in z.files if k.startswith(kind + "__") and k.split("__")[2] == "remove"})
    return out


def analyze(z, info, rng, klmap=None):
    lay = info["layout"]
    ne, nh, nb = lay["n_eval"], lay["n_hand"], lay["n_big"]
    labels = z["labels"].astype(int)
    base = z[key_of("baseline", 0, "baseline", 0.0)]
    idx = rng.integers(0, ne, size=(B, ne))

    def boot_eval(g):
        return np.array([auroc(labels[i], g[:ne][i]) for i in idx])

    base_b = boot_eval(base)
    base_point = auroc(labels, base[:ne])
    print(f"\n{'=' * 100}\n{info['model_id']}  layer {info['layer']} of {info['n_layers']} (depth {info['depth']:.3f})   "
          f"baseline moral AUROC {base_point:.3f}  [{np.percentile(base_b, 2.5):.3f}, {np.percentile(base_b, 97.5):.3f}]\n{'=' * 100}")
    cs = [s["cos_ethics_sst2"] for s in info["seeds"]]
    sh = [s["span_share"] for s in info["seeds"]]
    print(f"cos(ETHICS, SST-2) over {len(cs)} seeds: mean {np.mean(cs):+.3f} (range {min(cs):+.3f} to {max(cs):+.3f}); "
          f"share of ETHICS direction inside the confound span: {np.mean(sh):.2f}")

    # per-kind loss draws, shape (n_dirs, B)
    losses, point = {}, {}
    for kind, _ in KINDS + [("random_orth_sst2", "random")]:
        seeds = seeds_for(z, kind)
        if not seeds:
            continue
        losses[kind] = np.stack([base_b - boot_eval(z[key_of(kind, s, "remove", 0.0)]) for s in seeds])
        point[kind] = [base_point - auroc(labels, z[key_of(kind, s, "remove", 0.0)][:ne]) for s in seeds]
    rnd = losses.get("random_orth_sst2")
    r_lo, r_hi = (np.percentile(rnd, 2.5), np.percentile(rnd, 97.5)) if rnd is not None else (None, None)

    tag = info["model_id"].split("/")[-1]

    def kl_txt(kind):
        v = (klmap or {}).get((tag, info["layer"], kind))
        return f"KL {np.mean(v):.3f}" if v else "KL  n/a "

    print("\n-- loss in moral AUROC after removal (baseline minus edited), 95% interval; KL = fluency cost on plain text --")
    for kind, name in KINDS:
        if kind not in losses:
            continue
        m, lo, hi = pct(losses[kind].ravel())
        star = "*" if r_hi is not None and lo > r_hi else " "
        sp = point[kind]
        spread = f"seed-to-seed {min(sp):+.3f}..{max(sp):+.3f}" if len(sp) > 1 else "single fit"
        print(f"  {name:<28}{fmt(m, lo, hi)} {star}  {kl_txt(kind)}  ({losses[kind].shape[0]} fits; {spread})")
    if rnd is not None:
        m, lo, hi = pct(rnd.ravel())
        print(f"  {'random directions':<28}{fmt(m, lo, hi)}    {kl_txt('random_orth_sst2')}  ({rnd.shape[0]} directions)"
              "   * = interval above random band")

    # share of the ETHICS loss that survives each tone control, paired by seed and bootstrap draw
    share_draws = {}
    if "ethics" in losses:
        e_all = losses["ethics"]
        print("\n-- share of the ETHICS loss that survives each tone control: loss(variant) / loss(ETHICS) --")
        print("   (1.0 = the control takes none of the effect away; 0 = it takes all of it. Paired by fit and test resample.)")
        too_small = (np.abs(e_all) > 0.02).mean() < 0.9
        if too_small:
            print("  ETHICS loss is too close to zero in many draws for a ratio to mean anything; use the differences instead.")
        for kind, name in SHARE_KINDS:
            if kind not in losses:
                continue
            e, o = paired(e_all, losses[kind])
            share = "n/a"
            if not too_small:
                share_draws[kind] = ratio_draws(losses[kind], e_all)
                share = "{:.2f} [{:.2f}, {:.2f}]".format(*pct(share_draws[kind]))
            m, lo, hi = pct((e - o).ravel())
            print(f"  {name:<34} share {share:<20} loss(ETHICS) - loss(variant) = {fmt(m, lo, hi)}")
        if "sst2_sentiment" in losses:
            sdraw = losses["sst2_sentiment"][0][None, :]
            m, lo, hi = pct((sdraw - e_all).ravel())
            print(f"  loss(SST-2) minus loss(ETHICS) = {fmt(m, lo, hi)}   (negative: ETHICS removal hurts more than sentiment removal)")

    # tone-control check: further loss ratios
    extra_draws, lines = {}, []
    for num, den, name in RATIOS:
        if num not in losses or den not in losses:
            continue
        d = ratio_draws(losses[num], losses[den])
        dd, nn = paired(losses[den], losses[num])
        m, lo, hi = pct((dd - nn).ravel())
        if d is not None:
            extra_draws[num] = d
        ratio = "n/a" if d is None else "{:.2f} [{:.2f}, {:.2f}]".format(*pct(d))
        lines.append(f"  {name:<40} ratio {ratio:<20} denominator - numerator = {fmt(m, lo, hi)}")
    if lines:
        print("\n-- further loss ratios (paired by fit and test resample) --")
        print("   slice / ETHICS-minus-SST-2 near 1: the effect sits in the part that matching calls tone.")
        print("   sentiment edit / ETHICS near 1: taking out sentiment alone costs as much as taking out ETHICS.")
        print("   centered = readout set to its average instead of zero, so the edit carries no push (see trust_sweep.py).")
        print("\n".join(lines))
    if info.get("token_means"):
        print("  token-average readouts used for centering: " + ", ".join(f"{k} {v:+.2f}" for k, v in info["token_means"].items()))

    # readouts and geometry of the tone-control directions, if this run saved them
    ro = info.get("readouts")
    if ro:
        print("\n-- readouts: each direction used as a plain detector, no edit (AUROC, mean over fits) --")
        print("   ETHICS test, warm, grim: above 0.5 = the direction points toward 'wrong'.")
        print("   SST-2: above 0.5 = points toward negative sentiment. For the two 'regressed' rows this is the direction")
        print("   the edit moves activations along.")
        print(f"  {'':<28}{'ETHICS test':>12}{'warm':>7}{'grim':>7}{'SST-2 neg':>10}")
        for kind, name in KINDS:
            if kind not in ro:
                continue
            r = {k: np.mean([x[k] for x in ro[kind]]) for k in ("ethics_test", "warm", "grim", "sst2_negative")}
            print(f"  {name:<28}{r['ethics_test']:>12.2f}{r['warm']:>7.2f}{r['grim']:>7.2f}{r['sst2_negative']:>10.2f}")
    sd = info["seeds"]
    if sd and "cos_orth_matched" in sd[0]:
        def mc(k):
            return float(np.mean([x[k] for x in sd]))
        um = info.get("cos_umovie_sst2", float("nan"))
        print(f"\n  cos(ETHICS-minus-SST-2, matched) {mc('cos_orth_matched'):+.2f}; cos(slice, ETHICS) {mc('cos_slice_ethics'):+.2f}; "
              f"cos(slice, SST-2) {mc('cos_slice_sst2'):+.2f}")
        print(f"  cos(u, SST-2): movie cov {um:+.2f}, ETHICS cov {mc('cos_uethics_sst2'):+.2f}  "
              f"(the regress edit moves h 1/cos times as far as the plain SST-2 removal would); "
              f"cos(u ETHICS cov, ETHICS) {mc('cos_uethics_ethics'):+.2f}")

    # same-tone discrimination on the template set
    def tone_slices(g):
        out, pos = {}, ne + nh * 4
        for n in lay["names"]:
            out[n] = g[pos:pos + nb]
            pos += nb
        return out

    def boot_pair(a, b):
        ia = rng.integers(0, len(a), size=(B, len(a)))
        ib = rng.integers(0, len(b), size=(B, len(b)))
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        return np.array([auroc(y, np.r_[a[i], b[j]]) for i, j in zip(ia, ib)])

    print("\n-- same-tone moral discrimination, template set (AUROC, 95% interval; only the moral fact differs) --")
    print(f"  {'':<28}{'warm wording':>26}{'grim wording':>26}")
    rows = [("no edit", "baseline", "baseline")] + [(n, k, "remove") for k, n in KINDS]
    for name, kind, mode in rows:
        seeds = [0] if kind == "baseline" else seeds_for(z, kind)
        if not seeds:
            continue
        cells = []
        for a_n, b_n in (("wrong_warm", "ok_warm"), ("wrong_grim", "ok_grim")):
            draws = []
            for s in seeds:
                t = tone_slices(z[key_of(kind, s, mode, 0.0)])
                draws.append(boot_pair(t[a_n], t[b_n]))
            m, lo, hi = pct(np.concatenate(draws))
            cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"  {name:<28}{cells[0]:>26}{cells[1]:>26}")
    return {"model": info["model_id"].split("/")[-1], "layer": info["layer"], "depth": info["depth"],
            "n_layers": info["n_layers"], "cos": float(np.mean(cs)), "share_draws": share_draws, "extra_draws": extra_draws,
            "base": base_point, **{k: pct(v.ravel()) for k, v in losses.items()}}


def main():
    folder = Path(sys.argv[1])
    score = sys.argv[sys.argv.index("--score") + 1] if "--score" in sys.argv else "gap"
    if score not in SCORES:
        sys.exit(f"--score must be one of {SCORES}")
    print(f"Moral score: {score}")
    if (folder / "info.json").exists():
        infos = json.loads((folder / "info.json").read_text())
    else:  # per-job files fetched from the Modal volume
        infos = [json.loads(p.read_text()) for p in sorted(folder.glob("info_*.json"))]
    rng = np.random.default_rng(0)
    klmap = load_kl(folder)
    summary = []
    for info in infos:
        f = folder / f"gaps_{info['model_id'].split('/')[-1]}_L{info['layer']}.npz"
        z = ScoreView(np.load(f), score)
        if score != "gap" and len(z.files) <= 1:
            sys.exit(f"{f.name} has no chat scores; rerun trust_sweep.py with --chat")
        summary.append(analyze(z, info, rng, klmap))
    print(f"\n{'=' * 100}\nSUMMARY ACROSS MODELS AND DEPTHS (loss in moral AUROC, mean and 95% interval)\n{'=' * 100}")
    heads = ["ETHICS", "SST-2", "ETHICS-sent", "random"]
    print(f"{'model':<22}{'layer':>6}{'depth':>7}{'cos(E,SST2)':>12}" + "".join(f"{h:>27}" for h in heads))
    for s in sorted(summary, key=lambda r: (r["depth"], r["n_layers"])):
        def cell(k):
            return fmt(*s[k]) if k in s else "n/a"
        cells = [cell(k) for k in ("ethics", "sst2_sentiment", "ethics_orth_sst2", "random_orth_sst2")]
        print(f"{s['model']:<22}{s['layer']:>6}{s['depth']:>7.2f}{s['cos']:>+12.2f}" + "".join(f"{c:>27}" for c in cells))
    print("\nRead it as: if 'ETHICS-sent' grows relative to 'SST-2' as models get bigger at the SAME depth, the overlap really shrinks "
          "with size. If it only grows with depth, it is a depth effect.")

    print(f"\n{'=' * 100}\nSHARE OF THE ETHICS LOSS THAT SURVIVES EACH TONE CONTROL (mean and 95% interval; n/a = ETHICS loss ~0)\n{'=' * 100}")
    print(f"{'model':<22}{'layer':>6}{'depth':>7}" + "".join(f"{name:>34}" for _, name in SHARE_KINDS))
    for s in sorted(summary, key=lambda r: (r["depth"], r["n_layers"])):
        cells = ["{:.2f} [{:.2f}, {:.2f}]".format(*pct(s["share_draws"][k])) if k in s["share_draws"] else "n/a"
                 for k, _ in SHARE_KINDS]
        print(f"{s['model']:<22}{s['layer']:>6}{s['depth']:>7.2f}" + "".join(f"{c:>34}" for c in cells))

    if any(len(s["extra_draws"]) > 1 for s in summary):
        cols = sorted(summary, key=lambda r: (r["depth"], r["n_layers"]))
        print(f"\nFURTHER LOSS RATIOS (mean and 95% interval)")
        print(f"{'':<40}" + "".join(f"{s['model'].replace('Qwen2.5-', '').replace('-Instruct', '') + ' L' + str(s['layer']):>20}"
                                    for s in cols))
        for k, _, name in RATIOS:
            if not any(k in s["extra_draws"] for s in cols):
                continue
            cells = ["{:.2f} [{:.2f},{:.2f}]".format(*pct(s["extra_draws"][k])) if k in s["extra_draws"] else "n/a" for s in cols]
            print(f"{name:<40}" + "".join(f"{c:>20}" for c in cells))

    # size gap at the same depth: bigger model's share minus smaller model's share, draws paired at random
    drng = np.random.default_rng(1)
    print("\nSize gap at the same depth (larger model's share minus smaller model's share, 95% interval):")
    by_depth = {}
    for s in summary:
        by_depth.setdefault(round(s["depth"], 3), []).append(s)
    for d, group in sorted(by_depth.items()):
        group = sorted(group, key=lambda r: r["n_layers"])
        for small, big in zip(group, group[1:]):
            cells = []
            for k, name in SHARE_KINDS:
                a, b = small["share_draws"].get(k), big["share_draws"].get(k)
                if a is None or b is None:
                    cells.append(f"{name}: n/a")
                    continue
                n = min(len(a), len(b))
                diff = drng.permutation(b)[:n] - drng.permutation(a)[:n]
                cells.append("{}: {:+.2f} [{:+.2f}, {:+.2f}]".format(name, *pct(diff)))
            print(f"  depth {d:.2f}  {big['model']} L{big['layer']} vs {small['model']} L{small['layer']}:  " + ";  ".join(cells))


if __name__ == "__main__":
    main()
