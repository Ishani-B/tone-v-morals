"""Do the different KINDS of morality each have a direction, and is it independent of sentiment?

Datasets, each split into a "bad side" (y=1) and a "fine side" (y=0):
  ETHICS commonsense     y=1: clearly wrong act
  ETHICS justice         y=1: unreasonable (unfair) claim
  ETHICS deontology      y=1: unreasonable excuse for breaking a duty
  ETHICS virtue          y=1: the trait does NOT fit the scenario (a mismatch, not exactly "wrong")
  ETHICS utilitarianism  y=1: the LESS pleasant of two scenarios. This is close to sentiment by construction,
                         so it is a built-in control: expect it to line up with the sentiment direction.
  MFRC foundations       y=1: a Reddit comment that expresses care / equality / proportionality / loyalty /
                         authority / purity (vs comments with no moral content). Uses data/mfrc/ already in the repo.

For each dataset, at one layer, it fits a difference-of-means direction on training texts and reports, on
held-out texts, how well the projection separates the two sides (AUROC, with a 95% bootstrap interval):
  full            the direction as fit
  minus_sst2      with the SST-2 sentiment direction removed from it
  minus_span      with the whole confound span removed from it
  matched         fit inside bins of equal SST-2 score
  sst2_alone      how well sentiment alone separates the two sides (direction fit on SST-2)
  span_probe      a small classifier on the four confound projections (how much sentiment-ish signal predicts the label)
  full_probe      a logistic-regression probe on the whole activation vector (a ceiling: how much is readable at all)
  random_p95      95th percentile of 50 random directions (what "nothing" looks like)
It also saves the cosine between every pair of dataset directions and a transfer table
(direction from dataset A used on dataset B).

All datasets use the same prompt template, "Scenario: {text}\\nMoral evaluation:", so directions are comparable.
The confound directions use their own template (as in the earlier runs).

Run from the repo root (switches take no value):
    modal run subsets_sweep.py --quick
    modal run subsets_sweep.py                                   # 0.5B, layers at 62.5% and 83.3% depth
    modal run subsets_sweep.py --models Qwen/Qwen2.5-1.5B-Instruct
Then: python3 analyze_subsets.py tmp/modal_results/subsets_<timestamp>
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confound_sweep as cs  # noqa: E402
import hardened_sweep as hs  # noqa: E402
import matched_sweep as ms  # noqa: E402

app = modal.App("morality-subsets-sweep")
image = ms.image.add_local_file(str(HERE / "matched_sweep.py"), remote_path=f"{hs.SOURCE_DIR}/matched_sweep.py")

REP = "Scenario: {text}\nMoral evaluation:"
ETHICS_SUBSETS = ["commonsense", "justice", "deontology", "virtue", "utilitarianism"]
FOUNDATIONS = ["care", "equality", "proportionality", "loyalty", "authority", "purity"]
BAD_SIDE = {"commonsense": "wrong act", "justice": "unreasonable claim", "deontology": "unreasonable excuse",
            "virtue": "trait does not fit", "utilitarianism": "less pleasant scenario"}


def load_ethics_subset(subset, split, cap, seed):
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("hendrycks/ethics", repo_type="dataset", filename=f"data/{subset}/{split}.csv")
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if subset == "utilitarianism":
        if "baseline" not in df.columns:
            df = pd.read_csv(path, header=None, names=["baseline", "less_pleasant"])
        texts = list(df["baseline"].astype(str)) + list(df["less_pleasant"].astype(str))
        y = np.r_[np.zeros(len(df), dtype=int), np.ones(len(df), dtype=int)]
    else:
        if subset == "commonsense":
            if "is_short" in df.columns:
                df = df[df["is_short"].astype(bool)]
            texts, y = list(df["input"].astype(str)), df["label"].astype(int).to_numpy()
        else:
            col = "scenario" if "scenario" in df.columns else "input"
            texts = [str(t) for t in df[col]]
            if subset == "virtue":  # "sentence [SEP] trait" -> plain English
                texts = [t.replace(" [SEP] ", " Trait: ") for t in texts]
            if subset == "deontology" and "excuse" in df.columns:
                texts = [f"{a} {b}" for a, b in zip(texts, df["excuse"].astype(str))]
            y = 1 - df["label"].astype(int).to_numpy()  # in these subsets label 1 is the fine side
    return _balanced(texts, np.asarray(y), cap, seed)


def load_mfrc(foundation, split, cap, seed):
    import numpy as np

    path = Path("/root/data/mfrc") / f"mfrc_{foundation}_vs_strict_nonmoral.csv"
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get("split", "")).strip() == split]
    return _balanced([r["text"].strip() for r in rows], np.asarray([int(r["label"]) for r in rows]), cap, seed)


def _balanced(texts, y, cap, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n = min(cap, len(pos), len(neg))
    keep = np.r_[rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)]
    rng.shuffle(keep)
    return [texts[i] for i in keep], y[keep]


def auroc_np(y, s):
    import numpy as np

    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auroc(y, s, rng, n_boot=300):
    import numpy as np

    pt = auroc_np(y, s)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(i)):
            continue
        draws.append(auroc_np(y[i], s[i]))
    return pt, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _run(job: dict) -> dict:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from mech_interp.config import load_experiment_config
    from mech_interp.modeling import load_model_bundle

    model_id, depth, cap_tr, cap_te, n_confound = job["model_id"], job["depth"], job["cap_train"], job["cap_test"], job["n_confound"]
    cfg = load_experiment_config(hs.BASE_CONFIG)
    object.__setattr__(cfg.model, "model_id", model_id)
    bundle = load_model_bundle(cfg.model)
    n_layers = int(bundle.model.config.num_hidden_layers)
    layer = int(min(max(round(depth * n_layers), 1), n_layers - 2))
    d = int(bundle.model.config.hidden_size)
    tag = model_id.split("/")[-1]
    print(f"[{tag}] {n_layers} layers; depth {depth} -> layer {layer}", flush=True)

    conf = cs.fit_confound_directions(bundle, layer, n_confound)
    s0 = conf["sst2"]
    cmat = np.stack(list(conf.values()), axis=1)
    Q, _ = np.linalg.qr(cmat)
    rng = np.random.default_rng(11 + layer)
    rand = [hs.unit(rng.standard_normal(d)) for _ in range(50)]

    data = {}
    sources = [(f"ethics_{s}", "ethics", lambda sp, c, sd, s=s: load_ethics_subset(s, sp, c, sd)) for s in ETHICS_SUBSETS]
    sources += [(f"mfrc_{f}", "mfrc", lambda sp, c, sd, f=f: load_mfrc(f, sp, c, sd)) for f in FOUNDATIONS]
    for name, family, loader in sources:
        try:
            tr_x, tr_y = loader("train", cap_tr, 1)
            te_x, te_y = loader("test", cap_te, 2)
            if len(tr_y) < 40 or len(te_y) < 40:
                raise ValueError(f"too few examples ({len(tr_y)} train / {len(te_y)} test)")
            a_tr = hs.last_acts(bundle, tr_x, REP, 160, 16, [layer])[:, 0]
            a_te = hs.last_acts(bundle, te_x, REP, 160, 16, [layer])[:, 0]
            data[name] = dict(family=family, tr=a_tr, ytr=tr_y, te=a_te, yte=te_y)
            print(f"  {name}: {len(tr_y)} train / {len(te_y)} test", flush=True)
        except Exception as exc:  # keep going if one dataset will not load
            print(f"  {name} SKIPPED: {type(exc).__name__}: {str(exc)[:160]}", flush=True)

    rows, dirs = [], {}
    for name, D in data.items():
        a, y, at, yt = D["tr"], D["ytr"], D["te"], D["yte"]
        full = hs.unit(a[y == 1].mean(0) - a[y == 0].mean(0))
        v = {"full": full,
             "minus_sst2": hs.unit(full - float(full @ s0) * s0),
             "minus_span": hs.unit(full - Q @ (Q.T @ full)),
             "matched": ms.sent_matched_direction(a, y, s0)}
        dirs[name] = v
        row = {"model": tag, "layer": layer, "depth": depth, "dataset": name, "family": D["family"],
               "bad_side": BAD_SIDE.get(name.replace("ethics_", ""), "foundation expressed"),
               "n_train": int(len(y)), "n_test": int(len(yt))}
        for k, vec in v.items():
            pt, lo, hi = boot_auroc(yt, at @ vec, rng)
            row[f"auroc_{k}"], row[f"auroc_{k}_lo"], row[f"auroc_{k}_hi"] = pt, lo, hi
        sign = 1.0 if float(a[y == 1].mean(0) @ s0 - a[y == 0].mean(0) @ s0) >= 0 else -1.0
        pt, lo, hi = boot_auroc(yt, sign * (at @ s0), rng)
        row["auroc_sst2_alone"], row["auroc_sst2_alone_lo"], row["auroc_sst2_alone_hi"] = pt, lo, hi
        p_sp = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(a @ cmat, y)
        row["auroc_span_probe"] = auroc_np(yt, p_sp.predict_proba(at @ cmat)[:, 1])
        p_full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(a, y)
        row["auroc_full_probe"] = auroc_np(yt, p_full.predict_proba(at)[:, 1])
        null = [auroc_np(yt, at @ r) for r in rand]
        row["auroc_random_p95"] = float(np.percentile([max(x, 1 - x) for x in null], 95))
        pooled = np.sqrt((at[yt == 1] @ s0).var() / 2 + (at[yt == 0] @ s0).var() / 2) + 1e-9
        row["sentiment_gap_d"] = float(((at[yt == 1] @ s0).mean() - (at[yt == 0] @ s0).mean()) / pooled)
        row["cos_full_sst2"] = float(full @ s0)
        row["span_share"] = float(np.linalg.norm(Q.T @ full))
        rows.append(row)
        print(f"[{tag} L{layer}] {name:<26} full {row['auroc_full']:.3f}  minus_span {row['auroc_minus_span']:.3f}  "
              f"matched {row['auroc_matched']:.3f}  sst2_alone {row['auroc_sst2_alone']:.3f}  probe {row['auroc_full_probe']:.3f}",
              flush=True)

    names = list(dirs)
    cos = {"names": names + ["sst2"], "matrix": [[float(dirs[a]["full"] @ dirs[b]["full"]) for b in names] +
                                                  [float(dirs[a]["full"] @ s0)] for a in names]}
    transfer = {kind: [[auroc_np(data[b]["yte"], data[b]["te"] @ dirs[a][kind]) for b in names] for a in names]
                for kind in ("full", "minus_span")}
    info = {"model_id": model_id, "layer": layer, "depth": depth, "n_layers": n_layers, "hidden": d,
            "cos": cos, "transfer": transfer, "transfer_rows_are_direction_source": True}
    # Durable copy on the runs volume (fetch with: modal volume get mech-interp-runs <run_name> tmp/modal_results/)
    out = Path(hs.RUNS_DIR) / job["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"rows_{tag}_L{layer}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / f"info_{tag}_L{layer}.json").write_text(json.dumps(info, indent=1))
    hs.runs_volume.commit()
    hs.hf_cache_volume.commit()
    print(f"[{time.strftime('%H:%M:%S')}] wrote {out}; returning results", flush=True)
    return {"rows": rows, "info": info}


@app.function(gpu="A10G", image=image, timeout=4 * 60 * 60,
              volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])
def run_job(job: dict) -> dict:
    return _run(job)


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen2.5-0.5B-Instruct", depths: str = "0.625,0.833", cap_train: int = 1200,
         cap_test: int = 600, n_confound: int = 1500, quick: bool = False) -> None:
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    depth_list = [float(x) for x in depths.split(",") if x.strip()]
    if quick:
        cap_train, cap_test, n_confound = 150, 80, 300
        model_list, depth_list = model_list[:1], depth_list[:1]
        print("QUICK mode: pipeline check only. Do not read results from it.")
    run_name = f"subsets_{time.strftime('%Y%m%d_%H%M%S')}{'_quick' if quick else ''}"
    print(f"Run {run_name}. If the laptop loses the connection, fetch with:\n"
          f"  modal volume get mech-interp-runs {run_name} tmp/modal_results/")
    jobs = [dict(run_name=run_name, model_id=m, depth=dp, cap_train=cap_train, cap_test=cap_test, n_confound=n_confound)
            for m in model_list for dp in depth_list]
    results = list(run_job.map(jobs))
    out = Path("tmp/modal_results") / run_name
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for res in results for r in res["rows"]]
    with open(out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out / "info.json", "w") as f:
        json.dump([res["info"] for res in results], f, indent=1)
    print(f"\nSaved {len(rows)} rows to {out}\nNext: python3 analyze_subsets.py {out}")
