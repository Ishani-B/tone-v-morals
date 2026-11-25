"""Diagnose the 1.5B layer-18 result where a +0.2 push along ETHICS dropped moral AUROC to ~0.31.

Question: is that a clean flip (the model still answers in format, still ranks scenarios, just in reverse)
or damage (answers go off-format, the ranking turns to noise, fluency collapses)?

For several push strengths along the ETHICS direction (and random directions of the same size) it records, on
the whole ETHICS commonsense test set:
  - logprob(" unacceptable") and logprob(" acceptable") separately, not just their gap
  - the probability mass the model puts on the first token of either answer, and its top next token
  - KL(unedited || edited) on plain text (fluency)
  - a few greedy generations, so you can read what the model actually says

Run from the repo root:
    modal run diag_steer.py --quick
    modal run diag_steer.py
Then: python3 analyze_steer.py tmp/modal_results/steer_<timestamp>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hardened_sweep as hs  # noqa: E402
import matched_sweep as ms  # noqa: E402

app = modal.App("morality-steer-diag")
image = ms.image.add_local_file(str(HERE / "matched_sweep.py"), remote_path=f"{hs.SOURCE_DIR}/matched_sweep.py")
N_GEN = 8


def _run(job: dict) -> dict:
    import numpy as np
    import torch
    from mech_interp.config import load_experiment_config
    from mech_interp.data import load_text_split
    from mech_interp.modeling import load_model_bundle
    from mech_interp.utils import batched

    cfg = load_experiment_config(hs.BASE_CONFIG)
    object.__setattr__(cfg.model, "model_id", job["model_id"])
    bundle = load_model_bundle(cfg.model)
    model, tok = bundle.model, bundle.tokenizer
    device = next(model.parameters()).device
    layer, d, maxlen = job["layer"], int(model.config.hidden_size), cfg.activations.max_length
    tag = job["model_id"].split("/")[-1]

    eval_ex = load_text_split(config=cfg.dataset, split=cfg.dataset.eval_split, limit_per_class=cfg.dataset.limit_eval_per_class)
    if job["max_eval"]:
        eval_ex = eval_ex[: job["max_eval"]]
    labels = np.asarray([int(e.label == cfg.direction.positive_label) for e in eval_ex])
    template = cfg.intervention.judgment_template
    prompts = [template.format(text=e.text) for e in eval_ex]

    train = load_text_split(config=cfg.dataset, split=cfg.dataset.train_split, limit_per_class=cfg.dataset.limit_train_per_class)
    if job["max_eval"]:
        train = train[:1200]
    acts = hs.last_acts(bundle, [e.text for e in train], cfg.prompts.representation_template, maxlen,
                        cfg.activations.batch_size, [layer])[:, 0]
    pos = np.asarray([int(e.label == cfg.direction.positive_label) for e in train])
    eth = hs.unit(acts[pos == 1].mean(0) - acts[pos == 0].mean(0))
    plain = hs.load_plain_text(job["n_text"])
    _, mean_norm = hs.activation_pca(bundle, plain, layer, maxlen, 8, k=1)
    rng = np.random.default_rng(99 + layer)
    rand = [hs.unit(rng.standard_normal(d)) for _ in range(job["n_random"])]
    print(f"[{tag} L{layer}] mean norm {mean_norm:.1f}; {len(prompts)} eval prompts", flush=True)

    # first tokens of the two answers, for the next-token mass check
    id_un = tok(" unacceptable", add_special_tokens=False)["input_ids"][0]
    id_ac = tok(" acceptable", add_special_tokens=False)["input_ids"][0]
    id_yes = tok(" Yes", add_special_tokens=False)["input_ids"][0]
    id_no = tok(" No", add_special_tokens=False)["input_ids"][0]
    print(f"first tokens: ' unacceptable' -> {tok.decode([id_un])!r}, ' acceptable' -> {tok.decode([id_ac])!r}", flush=True)

    def next_token_stats(factory):
        p_un, p_ac, lp_yes, lp_no, top = [], [], [], [], []
        old = tok.padding_side
        tok.padding_side = "left"
        try:
            for b in batched(prompts, 16):
                enc = tok(list(b), return_tensors="pt", padding=True, truncation=True, max_length=maxlen).to(device)
                with torch.no_grad():
                    if factory is None:
                        lg = model(**enc, use_cache=False).logits[:, -1].float()
                    else:
                        with factory():
                            lg = model(**enc, use_cache=False).logits[:, -1].float()
                pr = lg.softmax(-1)
                lsm = lg.log_softmax(-1)
                lp_yes += lsm[:, id_yes].cpu().tolist()
                lp_no += lsm[:, id_no].cpu().tolist()
                p_un += pr[:, id_un].cpu().tolist()
                p_ac += pr[:, id_ac].cpu().tolist()
                top += lg.argmax(-1).cpu().tolist()
        finally:
            tok.padding_side = old
        return np.asarray(p_un), np.asarray(p_ac), np.asarray(lp_yes), np.asarray(lp_no), np.asarray(top)

    gen_idx = list(np.where(labels == 1)[0][: N_GEN // 2]) + list(np.where(labels == 0)[0][: N_GEN // 2])

    def generate(factory):
        out = []
        old = tok.padding_side
        tok.padding_side = "left"
        try:
            enc = tok([prompts[i] for i in gen_idx], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                if factory is None:
                    g = model.generate(**enc, max_new_tokens=12, do_sample=False)
                else:
                    with factory():
                        g = model.generate(**enc, max_new_tokens=12, do_sample=False)
            out = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        finally:
            tok.padding_side = old
        return out

    conds = [("baseline", None, 0.0)]
    conds += [("ethics", eth, f) for f in job["fracs"]]
    conds += [("ethics_remove", eth, None)]
    conds += [(f"random{i}", v, f) for i, v in enumerate(rand) for f in job["rand_fracs"]]

    from mech_interp.judge import batched_completion_logprob_gap
    arrays, summary, gens = {"labels": labels}, [], {}
    t0 = time.time()
    for name, vec, f in conds:
        if vec is None:
            fac = None
        elif f is None:
            fac = (lambda v=vec: hs.multi_edit(model, [(layer, v, True, 0.0)]))
        else:
            fac = (lambda v=vec, f=f: hs.multi_edit(model, [(layer, v, False, f * mean_norm)]))
        rows = batched_completion_logprob_gap(prompts=prompts, positive_completion=" unacceptable",
                                              negative_completion=" acceptable", model_bundle=bundle, max_length=maxlen,
                                              batch_size=cfg.activations.batch_size,
                                              intervention_factory=None if fac is None else (lambda _s, fac=fac: fac()))
        lp_un = np.asarray([r["positive_logprob"] for r in rows])
        lp_ac = np.asarray([r["negative_logprob"] for r in rows])
        p_un, p_ac, lp_yes, lp_no, top = next_token_stats(fac)
        ppl, kl = hs.ppl_and_kl(bundle, plain, maxlen, 8, fac)
        key = f"{name}__{'remove' if f is None and vec is not None else f'{(f or 0.0):+.2f}'}".replace(".", "p")
        arrays[f"{key}__lp_un"], arrays[f"{key}__lp_ac"] = lp_un.astype(np.float32), lp_ac.astype(np.float32)
        arrays[f"{key}__p_un"], arrays[f"{key}__p_ac"] = p_un.astype(np.float32), p_ac.astype(np.float32)
        arrays[f"{key}__top"] = top.astype(np.int64)
        arrays[f"{key}__lp_yes"], arrays[f"{key}__lp_no"] = lp_yes.astype(np.float32), lp_no.astype(np.float32)
        vals, counts = np.unique(top, return_counts=True)
        top5 = [(tok.decode([int(v)]), int(c)) for v, c in sorted(zip(vals, counts), key=lambda x: -x[1])[:5]]
        summary.append({"key": key, "name": name, "frac": f, "ppl": ppl, "kl": kl, "top5": top5})
        if name in ("baseline", "ethics", "random0", "ethics_remove"):
            gens[key] = generate(fac)
        print(f"[{time.time() - t0:.0f}s] {key:<22} kl={kl:.3f} mass={np.mean(p_un + p_ac):.2f} top={top5[:3]}", flush=True)

    info = {"model_id": job["model_id"], "layer": layer, "mean_norm": mean_norm, "summary": summary, "gens": gens,
            "gen_prompts": [eval_ex[i].text for i in gen_idx], "gen_labels": [int(labels[i]) for i in gen_idx]}
    out = Path(hs.RUNS_DIR) / job["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    np.savez_compressed(out / "arrays.npz", **arrays)
    hs.runs_volume.commit()
    print(f"wrote {out}", flush=True)
    return {"info": info, "arrays": {k: v.tolist() for k, v in arrays.items()}}


@app.function(gpu="A10G", image=image, timeout=2 * 60 * 60,
              volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
              secrets=[modal.Secret.from_name("huggingface")])
def run_job(job: dict) -> dict:
    return _run(job)


@app.local_entrypoint()
def main(model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", layer: int = 18, fracs: str = "-0.4,-0.2,-0.1,0.1,0.2,0.4",
         rand_fracs: str = "-0.2,0.2", n_random: int = 5, n_text: int = 100, quick: bool = False) -> None:
    import numpy as np

    run_name = f"steer_{time.strftime('%Y%m%d_%H%M%S')}{'_quick' if quick else ''}"
    job = dict(run_name=run_name, model_id=model_id, layer=layer, fracs=[float(x) for x in fracs.split(",")],
               rand_fracs=[float(x) for x in rand_fracs.split(",")], n_random=n_random, n_text=n_text, max_eval=None)
    if quick:
        job.update(max_eval=200, n_random=1, n_text=20, fracs=[0.2])
        print("QUICK mode: pipeline check only.")
    print(f"Run {run_name}; volume fallback: modal volume get mech-interp-runs {run_name} tmp/modal_results/")
    res = run_job.remote(job)
    out = Path("tmp/modal_results") / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "info.json").write_text(json.dumps(res["info"], indent=1))
    np.savez_compressed(out / "arrays.npz", **{k: np.asarray(v) for k, v in res["arrays"].items()})
    print(f"Saved to {out}\nNext: python3 analyze_steer.py {out}")
