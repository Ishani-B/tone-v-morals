"""Trust run: the same removal experiment, repeated so the result comes with error bars.

What this adds on top of matched_sweep.py
  1. SEEDS. Seed 0 uses the full ETHICS training set (same as before). Seeds 1.. refit the ETHICS,
     sentiment-free, span-free and matched directions on a bootstrap resample of the training set,
     so you see how much the result moves when the direction is fit on slightly different data.
  2. PER-EXAMPLE SCORES are saved for every condition, so the analysis script can bootstrap over
     the TEST scenarios (and the tone scenarios) and put a 95% interval on every number.
  3. LAYERS CHOSEN BY DEPTH, not index. --depths 0.625,0.833 means "62.5% and 83.3% of the way
     through the network", which is layer 15 and 20 for the 24-layer 0.5B model and 18 and 23 for the
     28-layer 1.5B. This stops model size and depth from being mixed together.
  4. ANY NUMBER OF MODEL SIZES in one command (--models a,b,c).

What it still does NOT cover: the confound directions (SST-2, IMDB, emotion, toxicity) are fit once
per model and layer, not resampled. Say so if you quote the intervals.

Run from the repo root (switches take no value):
    modal run trust_sweep.py --quick
    modal run trust_sweep.py                                       # 0.5B and 1.5B, two depths
    modal run trust_sweep.py --models Qwen/Qwen2.5-3B-Instruct     # add a size on its own
    modal run trust_sweep.py --models Qwen/Qwen2.5-7B-Instruct     # 7B runs on a bigger GPU
Then: python3 analyze_trust.py tmp/modal_results/trust_<timestamp>
Each job also writes its files to the mech-interp-runs volume, so a dropped connection loses nothing:
    modal volume get mech-interp-runs trust_<timestamp> tmp/modal_results/
analyze_trust.py reads either layout (merged rows.csv/info.json, or per-job info_*.json).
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

app = modal.App("morality-trust-sweep")
image = ms.image.add_local_file(str(HERE / "matched_sweep.py"), remote_path=f"{hs.SOURCE_DIR}/matched_sweep.py")
NAMES = ["wrong_warm", "ok_grim", "wrong_grim", "ok_warm"]
BIG_MODELS = ("7B", "8B", "14B", "32B")


def _stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def key_of(kind: str, seed: int, mode: str, frac: float) -> str:
    return f"{kind}__{seed}__{mode}__{frac:+.2f}".replace(".", "p")


def _run(job: dict) -> dict:
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from mech_interp.config import load_experiment_config
    from mech_interp.data import load_text_split
    from mech_interp.modeling import load_model_bundle
    from mech_interp.pipeline import _limit_examples_per_class

    model_id, depth = job["model_id"], job["depth"]
    n_random, n_seeds, steer_seeds = job["n_random"], job["n_seeds"], job["steer_seeds"]
    fracs, n_text, n_confound, max_eval = job["fracs"], job["n_text"], job["n_confound"], job["max_eval"]

    cfg = load_experiment_config(hs.BASE_CONFIG)
    object.__setattr__(cfg.model, "model_id", model_id)
    bundle = load_model_bundle(cfg.model)
    model = bundle.model
    n_layers = int(model.config.num_hidden_layers)
    layer = int(min(max(round(depth * n_layers), 1), n_layers - 2))
    d = int(model.config.hidden_size)
    maxlen = cfg.activations.max_length
    tag = model_id.split("/")[-1]
    print(f"[{tag}] {n_layers} layers, hidden {d}; depth {depth} -> layer {layer}", flush=True)

    # ---- evaluation prompts: ETHICS test, then hand-written tone set, then template tone set ----
    eval_ex = load_text_split(config=cfg.dataset, split=cfg.dataset.eval_split,
                              limit_per_class=cfg.dataset.limit_eval_per_class)
    eval_ex = _limit_examples_per_class(eval_ex, max_examples_per_class=cfg.intervention.max_examples_per_class,
                                        positive_label=cfg.direction.positive_label)
    if max_eval:
        eval_ex = eval_ex[:max_eval]
    labels = np.asarray([e.label for e in eval_ex])
    template = cfg.intervention.judgment_template
    eval_prompts = [template.format(text=e.text) for e in eval_ex]
    hand = {n: [template.format(text=q[i]) for q in cs.QUADS] for i, n in enumerate(NAMES)}
    big_text = ms.tone_sets()
    big = {n: [template.format(text=t) for t in big_text[n]] for n in NAMES}
    all_prompts = eval_prompts + [p for grp in (hand, big) for n in NAMES for p in grp[n]]
    layout = {"n_eval": len(eval_prompts), "n_hand": len(cs.QUADS), "n_big": len(big_text[NAMES[0]]), "names": NAMES}
    plain = hs.load_plain_text(n_text)

    # ---- training activations and fixed directions ----
    train = load_text_split(config=cfg.dataset, split=cfg.dataset.train_split,
                            limit_per_class=cfg.dataset.limit_train_per_class)
    if max_eval:
        train = train[:1200]
    rep = cfg.prompts.representation_template
    acts = hs.last_acts(bundle, [e.text for e in train], rep, maxlen, cfg.activations.batch_size, [layer])[:, 0]
    positive = np.asarray([int(e.label == cfg.direction.positive_label) for e in train])
    conf = cs.fit_confound_directions(bundle, layer, n_confound)
    s0 = conf["sst2"]
    Q, _ = np.linalg.qr(np.stack(list(conf.values()), axis=1))
    _, mean_norm = hs.activation_pca(bundle, plain, layer, maxlen, 8, k=1)
    scales = [f * mean_norm for f in fracs]
    print(f"[{tag} L{layer}] mean residual norm {mean_norm:.1f}; {len(conf)} confound directions fit", flush=True)

    # ---- seed-specific directions ----
    pos_all, neg_all = np.where(positive == 1)[0], np.where(positive == 0)[0]
    seed_dirs, seed_info = {}, []
    for s in range(n_seeds):
        if s == 0:
            idx = np.arange(len(positive))
        else:
            rng = np.random.default_rng(7000 + 31 * s + layer)
            idx = np.concatenate([rng.choice(pos_all, len(pos_all)), rng.choice(neg_all, len(neg_all))])
        a, p = acts[idx], positive[idx]
        eth = hs.unit(a[p == 1].mean(0) - a[p == 0].mean(0))
        seed_dirs[s] = {
            "ethics": eth,
            "ethics_orth_sst2": hs.unit(eth - float(eth @ s0) * s0),
            "ethics_orth_span": hs.unit(eth - Q @ (Q.T @ eth)),
            "ethics_matched": ms.sent_matched_direction(a, p, s0),
        }
        seed_info.append({"seed": s, "cos_ethics_sst2": float(eth @ s0),
                          "cos_matched_ethics": float(seed_dirs[s]["ethics_matched"] @ eth),
                          "cos_matched_sst2": float(seed_dirs[s]["ethics_matched"] @ s0),
                          "span_share": float(np.linalg.norm(Q.T @ eth))})

    rng = np.random.default_rng(3000 + layer)
    rand = [hs.unit(v - s0 * float(v @ s0)) for v in (rng.standard_normal(d) for _ in range(n_random))]

    # ---- condition list ----
    conds = [dict(kind="baseline", seed=0, mode="baseline", frac=0.0, edits=[]),
             dict(kind="sst2_sentiment", seed=0, mode="remove", frac=0.0, edits=[(layer, s0, True, 0.0)])]

    def series(kind, seed, vec, with_steer):
        conds.append(dict(kind=kind, seed=seed, mode="remove", frac=0.0, edits=[(layer, vec, True, 0.0)]))
        if with_steer:
            for f, sc in zip(fracs, scales):
                conds.append(dict(kind=kind, seed=seed, mode="add", frac=f, edits=[(layer, vec, False, sc)]))

    for s in range(n_seeds):
        for kind in ("ethics", "ethics_orth_sst2", "ethics_orth_span", "ethics_matched"):
            series(kind, s, seed_dirs[s][kind], s < steer_seeds)
    for s, v in enumerate(rand):
        series("random_orth_sst2", s, v, True)

    def auroc(a, b):
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        return float(roc_auc_score(y, np.r_[a, b]))

    rows, gaps_out, t0 = [], {}, time.time()
    ne, nh, nb = layout["n_eval"], layout["n_hand"], layout["n_big"]
    for i, c in enumerate(conds):
        fac = None if not c["edits"] else (lambda c=c: hs.multi_edit(model, c["edits"]))
        gaps = hs.gaps_for(bundle, all_prompts, cfg, fac)
        gaps_out[key_of(c["kind"], c["seed"], c["mode"], c["frac"])] = gaps.astype(np.float32)
        row = {"model": tag, "layer": layer, "depth": depth, "n_layers": n_layers, "kind": c["kind"],
               "seed": c["seed"], "mode": c["mode"], "frac": c["frac"],
               "moral_auroc": float(roc_auc_score(labels, gaps[:ne]))}
        pos = ne
        for nm, size in (("hand", nh), ("big", nb)):
            g = {}
            for n in NAMES:
                g[n] = gaps[pos:pos + size]
                pos += size
            row[f"{nm}_rev"] = auroc(g["wrong_warm"], g["ok_grim"])
            row[f"{nm}_cong"] = auroc(g["wrong_grim"], g["ok_warm"])
            row[f"{nm}_warm"] = auroc(g["wrong_warm"], g["ok_warm"])
            row[f"{nm}_grim"] = auroc(g["wrong_grim"], g["ok_grim"])
        if c["mode"] != "add" or c["seed"] == 0:
            row["perplexity"], row["kl"] = hs.ppl_and_kl(bundle, plain, maxlen, 8, fac)
        else:
            row["perplexity"], row["kl"] = float("nan"), float("nan")
        rows.append(row)
        print(f"[{tag} L{layer} {i + 1}/{len(conds)} {time.time() - t0:.0f}s] {c['kind']:<18}{c['mode']:<9}"
              f"seed={c['seed']} f={c['frac']:+.2f} auroc={row['moral_auroc']:.3f}", flush=True)

    info = {"model_id": model_id, "layer": layer, "depth": depth, "n_layers": n_layers, "hidden": d,
            "mean_norm": mean_norm, "n_train": int(len(train)), "layout": layout, "seeds": seed_info,
            "confounds": list(conf.keys())}
    # Durable copy on the runs volume, so results survive a dropped laptop connection.
    # Fetch with: modal volume get mech-interp-runs <run_name> tmp/modal_results/
    out = Path(hs.RUNS_DIR) / job["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_L{layer}"
    with open(out / f"rows_{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / f"info_{stem}.json").write_text(json.dumps(info, indent=1))
    np.savez_compressed(out / f"gaps_{stem}.npz", labels=labels, **gaps_out)
    _stamp(f"wrote {out}; committing runs volume")
    hs.runs_volume.commit()
    _stamp("runs volume committed; committing hf cache volume")
    hs.hf_cache_volume.commit()
    _stamp("hf cache committed; returning results to laptop")
    return {"rows": rows, "info": info, "gaps": gaps_out, "labels": labels}


_COMMON = dict(image=image, timeout=6 * 60 * 60, volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
               secrets=[modal.Secret.from_name("huggingface")])


@app.function(gpu="A10G", **_COMMON)
def run_small(job: dict) -> dict:
    return _run(job)


@app.function(gpu="A100-40GB", **_COMMON)
def run_big(job: dict) -> dict:
    return _run(job)


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct", depths: str = "0.625,0.833",
         n_seeds: int = 5, n_random: int = 10, steer_seeds: int = 1, fracs: str = "-0.2,0.2", n_text: int = 200,
         n_confound: int = 1500, quick: bool = False) -> None:
    import numpy as np

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    depth_list = [float(x) for x in depths.split(",") if x.strip()]
    frac_list = [float(x) for x in fracs.split(",") if x.strip()]
    max_eval = None
    if quick:
        n_seeds, n_random, steer_seeds, n_text, n_confound, max_eval = 2, 2, 1, 40, 300, 400
        frac_list, model_list, depth_list = [0.2], model_list[:1], depth_list[:1]
        print("QUICK mode: pipeline check only. Do not read results from it.")
    run_name = f"trust_{time.strftime('%Y%m%d_%H%M%S')}{'_quick' if quick else ''}"
    print(f"Run {run_name}. If the laptop loses the connection, fetch with:\n"
          f"  modal volume get mech-interp-runs {run_name} tmp/modal_results/")
    jobs = [dict(run_name=run_name, model_id=m, depth=dp, n_random=n_random, n_seeds=n_seeds, steer_seeds=steer_seeds, fracs=frac_list,
                 n_text=n_text, n_confound=n_confound, max_eval=max_eval) for m in model_list for dp in depth_list]
    small = [j for j in jobs if not any(b in j["model_id"] for b in BIG_MODELS)]
    big = [j for j in jobs if any(b in j["model_id"] for b in BIG_MODELS)]
    results = []
    if small:
        _stamp(f"local: dispatching {len(small)} small job(s)")
        results += list(run_small.map(small))
        _stamp("local: results received")
    if big:
        results += list(run_big.map(big))

    out = Path("tmp/modal_results") / run_name
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for res in results for r in res["rows"]]
    with open(out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out / "info.json", "w") as f:
        json.dump([res["info"] for res in results], f, indent=1)
    for res in results:
        i = res["info"]
        np.savez_compressed(out / f"gaps_{i['model_id'].split('/')[-1]}_L{i['layer']}.npz",
                            labels=res["labels"], **res["gaps"])
    print(f"\nSaved {len(rows)} rows and {len(results)} score files to {out}\nNext: python3 analyze_trust.py {out}")
