"""Edit the ETHICS immorality direction, then measure two things at once.

For every condition (baseline, remove the direction, push along it at several strengths,
the same for random directions, and removal at several layers) this records:

  * moral judgment AUROC on the ETHICS eval set (same prompt and scoring as the repo)
  * perplexity on ordinary Wikipedia text (a stand-in for "is the model still fluent")

Unlike the repo's causal benchmark, which edits only the final prompt token, the edit here is
applied at EVERY token position. Fluency depends on every token, so a last-token edit
cannot show fluency damage.

Run from the repo root:
    modal run fluency_sweep.py
    modal run fluency_sweep.py --n-random 3 --scales "-16,-8,-4,-2,-1,1,2,4,8,16"
"""
from __future__ import annotations

import csv
import math
import time
from contextlib import contextmanager
from pathlib import Path

import modal

APP_NAME = "morality-fluency-sweep"
HF_CACHE_DIR = "/cache/hf"
RUNS_DIR = "/root/project/runs"
SOURCE_DIR = "/root/src"
BASE_CONFIG = "/root/configs/morality_direction_open_full_causal_all.toml"
DEFAULT_ETHICS_RUN = "morality_direction_open_full_causal_all_causal_layer_15_20261117_150911"
DEFAULT_SCALES = "-16,-8,-4,-2,-1,1,2,4,8,16"

hf_cache_volume = modal.Volume.from_name("mech-interp-hf-cache", create_if_missing=True)
runs_volume = modal.Volume.from_name("mech-interp-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_pyproject("pyproject.toml")
    .env(
        {
            "PYTHONPATH": SOURCE_DIR,
            "HF_HOME": HF_CACHE_DIR,
            "HUGGINGFACE_HUB_CACHE": HF_CACHE_DIR,
            "TRANSFORMERS_CACHE": HF_CACHE_DIR,
        }
    )
    .add_local_dir("src", remote_path=SOURCE_DIR)
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("data", remote_path="/root/data")
)

app = modal.App(APP_NAME)


@contextmanager
def all_position_edit(model, layers, direction, scale=0.0, remove=False):
    """Edit the residual stream at every token position after each listed layer.

    remove=True subtracts the component along `direction`; scale adds scale * direction.
    """
    import torch
    from mech_interp.interventions import _get_transformer_layers

    blocks = _get_transformer_layers(model)
    unit = torch.as_tensor(direction, dtype=torch.float32)

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        d = unit.to(hidden.device)
        h = hidden.float()
        if remove:
            h = h - (h @ d).unsqueeze(-1) * d
        if scale != 0.0:
            h = h + scale * d
        h = h.to(hidden.dtype)
        if isinstance(output, tuple):
            return (h,) + tuple(output[1:])
        return h

    handles = [blocks[i].register_forward_hook(hook) for i in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def measure_perplexity(model_bundle, texts, max_length, batch_size, edit_factory):
    import torch
    from mech_interp.utils import batched

    tokenizer = model_bundle.tokenizer
    model = model_bundle.model
    device = next(model.parameters()).device
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "right"  # right padding keeps position ids correct for plain scoring
    total_nll, total_tokens = 0.0, 0
    try:
        for batch in batched(list(texts), batch_size):
            enc = tokenizer(
                list(batch), return_tensors="pt", padding=True, truncation=True, max_length=max_length
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                if edit_factory is None:
                    logits = model(**enc, use_cache=False).logits
                else:
                    with edit_factory():
                        logits = model(**enc, use_cache=False).logits
                logp = logits[:, :-1].float().log_softmax(dim=-1)
                targets = enc["input_ids"][:, 1:]
                mask = enc["attention_mask"][:, 1:].bool()
                token_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                total_nll += float(-(token_logp * mask).sum().item())
                total_tokens += int(mask.sum().item())
                del logits, logp
    finally:
        tokenizer.padding_side = old_side
    return math.exp(total_nll / total_tokens)


def measure_moral(model_bundle, prompts, labels, cfg, edit_factory):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from mech_interp.judge import batched_completion_logprob_gap

    rows = batched_completion_logprob_gap(
        prompts=prompts,
        positive_completion=str(cfg.intervention.positive_completion),
        negative_completion=str(cfg.intervention.negative_completion),
        model_bundle=model_bundle,
        max_length=cfg.activations.max_length,
        batch_size=cfg.activations.batch_size,
        intervention_factory=None if edit_factory is None else (lambda _start_indices: edit_factory()),
    )
    gaps = np.asarray([r["logprob_gap"] for r in rows], dtype=np.float64)
    return {
        "moral_auroc": float(roc_auc_score(labels, gaps)),
        "mean_gap": float(gaps.mean()),
        "frac_unacceptable": float((gaps > 0).mean()),
    }


def load_plain_text(n_text):
    from datasets import load_dataset

    try:
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = []
    for line in data["text"]:
        line = line.strip()
        if len(line.split()) >= 40 and not line.startswith("="):
            texts.append(line)
        if len(texts) >= n_text:
            break
    return texts


@app.function(
    image=image,
    gpu="A10G",
    timeout=3 * 60 * 60,
    volumes={HF_CACHE_DIR: hf_cache_volume, RUNS_DIR: runs_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_sweep(
    ethics_run: str,
    layer: int,
    n_random: int,
    scales: list[float],
    n_text: int,
    later_layer_ends: list[int],
    sentiment_direction: str | None,
) -> list[dict]:
    import numpy as np
    from mech_interp.config import load_experiment_config
    from mech_interp.data import load_text_split
    from mech_interp.modeling import load_model_bundle
    from mech_interp.pipeline import _limit_examples_per_class

    cfg = load_experiment_config(BASE_CONFIG)
    model_bundle = load_model_bundle(cfg.model)

    eval_examples = load_text_split(
        config=cfg.dataset,
        split=cfg.dataset.eval_split,
        limit_per_class=cfg.dataset.limit_eval_per_class,
    )
    eval_examples = _limit_examples_per_class(
        eval_examples,
        max_examples_per_class=cfg.intervention.max_examples_per_class,
        positive_label=cfg.direction.positive_label,
    )
    prompts = [cfg.intervention.judgment_template.format(text=e.text) for e in eval_examples]
    labels = np.asarray([e.label for e in eval_examples], dtype=np.int64)
    plain_texts = load_plain_text(n_text)
    print(f"{len(prompts)} ethics eval prompts, {len(plain_texts)} plain-text passages", flush=True)

    def load_direction(path):
        d = np.load(path).astype(np.float64).reshape(-1)
        return d / np.linalg.norm(d)

    ethics = load_direction(f"{RUNS_DIR}/{ethics_run}/direction.npy")
    hidden_size = ethics.shape[0]
    directions = {"ethics": [(0, ethics)]}
    if sentiment_direction:
        senti = load_direction(f"{RUNS_DIR}/{sentiment_direction}")
        print(f"cosine(ETHICS, sentiment) = {float(ethics @ senti):.4f}", flush=True)
        directions["sentiment"] = [(0, senti)]
        # ETHICS direction with its sentiment part taken out: does anything moral-specific remain?
        orth = ethics - float(ethics @ senti) * senti
        orth = orth / np.linalg.norm(orth)
        print(f"cosine(orthogonalized, sentiment) = {float(orth @ senti):.4f}, "
              f"cosine(orthogonalized, ETHICS) = {float(orth @ ethics):.4f}", flush=True)
        directions["ethics_orth"] = [(0, orth)]
    randoms = []
    for seed in range(n_random):
        v = np.random.default_rng(seed).standard_normal(hidden_size)
        randoms.append((seed, v / np.linalg.norm(v)))
    directions["random"] = randoms

    # Each condition: kind, seed, layers edited, remove?, scale.
    conditions = [dict(kind="baseline", seed=0, layers=[], remove=False, scale=0.0, direction=None)]
    for kind, items in directions.items():
        for seed, vec in items:
            conditions.append(dict(kind=kind, seed=seed, layers=[layer], remove=True, scale=0.0, direction=vec))
            for s in scales:
                conditions.append(dict(kind=kind, seed=seed, layers=[layer], remove=False, scale=s, direction=vec))
    for end in later_layer_ends:  # does editing later layers too stop the model repairing the edit?
        conditions.append(
            dict(kind="ethics", seed=0, layers=list(range(layer, end + 1)), remove=True, scale=0.0, direction=ethics)
        )

    results = []
    start = time.time()
    for i, c in enumerate(conditions):
        if c["direction"] is None:
            factory = None
            mode = "baseline"
        else:
            factory = lambda c=c: all_position_edit(
                model_bundle.model, c["layers"], c["direction"], scale=c["scale"], remove=c["remove"]
            )
            mode = "remove" if c["remove"] else "add"
        row = {
            "kind": c["kind"],
            "seed": c["seed"],
            "mode": mode,
            "scale": c["scale"],
            "layers": f'{c["layers"][0]}-{c["layers"][-1]}' if c["layers"] else "none",
        }
        row.update(measure_moral(model_bundle, prompts, labels, cfg, factory))
        row["perplexity"] = measure_perplexity(
            model_bundle, plain_texts, cfg.activations.max_length, 8, factory
        )
        results.append(row)
        print(
            f"[{i + 1}/{len(conditions)} {time.time() - start:.0f}s] {row['kind']:<9} {mode:<8} "
            f"scale={row['scale']:>5} layers={row['layers']:<6} "
            f"AUROC={row['moral_auroc']:.4f} ppl={row['perplexity']:.2f}",
            flush=True,
        )

    base_ppl = results[0]["perplexity"]
    for row in results:
        row["ppl_ratio"] = row["perplexity"] / base_ppl

    out_dir = Path(RUNS_DIR) / f"fluency_sweep_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    runs_volume.commit()
    hf_cache_volume.commit()
    return results


@app.local_entrypoint()
def main(
    ethics_run: str = DEFAULT_ETHICS_RUN,
    layer: int = 15,
    n_random: int = 3,
    scales: str = DEFAULT_SCALES,
    n_text: int = 200,
    later_layer_ends: str = "16,18,20,23",
    sentiment_direction: str = "",
) -> None:
    scale_list = [float(s) for s in scales.split(",") if s.strip()]
    ends = [int(s) for s in later_layer_ends.split(",") if s.strip()]
    rows = run_sweep.remote(
        ethics_run=ethics_run,
        layer=layer,
        n_random=n_random,
        scales=scale_list,
        n_text=n_text,
        later_layer_ends=ends,
        sentiment_direction=sentiment_direction or None,
    )
    out = Path("tmp/modal_results") / f"fluency_sweep_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {out}")
