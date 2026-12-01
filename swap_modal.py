"""Run swap_test.py (or tone_test.py) on a Modal A10G: same code, same outputs as a local run.

Results are copied to tmp/modal_results/<test>_<stamp>/ and analyzed locally; they are also on the volume:
    modal volume get mech-interp-runs <test>_<stamp> tmp/modal_results/

    modal run swap_modal.py --quick                 # 6 pairs, 200 fit scenarios: pipeline check, numbers mean nothing
    modal run swap_modal.py                         # swap test: all 199 pairs, 2000 fit scenarios
    modal run swap_modal.py --test tone [--quick]   # tone test (tone_test.py)
    modal run swap_modal.py --test tone --model Qwen/Qwen2.5-1.5B-Instruct   # another model (default 0.5B)
"""
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hardened_sweep as hs  # noqa: E402
import trust_sweep as ts  # noqa: E402

app = modal.App("morality-swap-test")
image = (ts.image.add_local_file(str(HERE / "trust_sweep.py"), remote_path=f"{hs.SOURCE_DIR}/trust_sweep.py")
         .add_local_file(str(HERE / "swap_test.py"), remote_path=f"{hs.SOURCE_DIR}/swap_test.py")
         .add_local_file(str(HERE / "tone_test.py"), remote_path=f"{hs.SOURCE_DIR}/tone_test.py"))
MODULES = {"swap": "swap_test", "tone": "tone_test"}


@app.function(image=image, gpu="A10G", timeout=60 * 60,
              volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])
def run_remote(run_name: str, quick: bool, n_per_class: int, test: str = "swap", model: str = "") -> dict:
    import importlib

    mod = importlib.import_module(MODULES[test])
    out_dir = Path(hs.RUNS_DIR) / run_name
    kw = {"model_id": model} if model else {}
    mod.run(quick=quick, device="cuda", n_per_class=n_per_class, out_dir=out_dir, **kw)
    hs.runs_volume.commit()
    hs.hf_cache_volume.commit()
    return {p.name: p.read_bytes() for p in out_dir.iterdir()}


@app.local_entrypoint()
def main(quick: bool = False, n_per_class: int = 1000, test: str = "swap", model: str = "") -> None:
    import importlib

    mod = importlib.import_module(MODULES[test])
    tag = f"_{model.split('/')[-1].split('-')[1]}" if model else ""  # e.g. _1.5B
    run_name = f"{test}{tag}_{time.strftime('%Y%m%d_%H%M%S')}" + ("_quick" if quick else "")
    print(f"run {run_name} (also saved on the volume: modal volume get mech-interp-runs {run_name} tmp/modal_results/)")
    files = run_remote.remote(run_name, quick, n_per_class, test, model)
    out = HERE / "tmp" / "modal_results" / run_name
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    mod.analyze(out)


@app.function(image=image, gpu="A10G", timeout=20 * 60,
              volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])
def sst2_backfill_remote(run_name: str, model_id: str) -> dict:
    """SST-2 magnitude for a tone run made before that measure existed, from the run's own saved directions."""
    import numpy as np
    import swap_test as st
    import tone_test as tt
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dirs = dict(np.load(Path(hs.RUNS_DIR) / run_name / "directions.npz"))
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to("cuda").eval()
    vt, vy = tt.sst2("validation")
    with st.Hooks(model) as hooks:
        va = st.last_token_acts(model, tok, hooks, [st.chat_prompt(tok, t, "acc") for t in vt], "cuda")
    conds = tt.conditions(dirs, "acc")
    return {"diff": {c: [float((va[vy == 0, l] @ m[l]).mean() - (va[vy == 1, l] @ m[l]).mean())
                         for l in range(va.shape[1])] for c, m in conds},
            "auroc": {c: [float(roc_auc_score(vy == 0, va[:, l] @ m[l])) for l in range(va.shape[1])] for c, m in conds}}


@app.local_entrypoint()
def sst2_backfill(run_name: str, model: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
    """modal run swap_modal.py::sst2_backfill --run-name tone_20261126_143724"""
    import json

    import numpy as np
    import tone_test as tt

    r = sst2_backfill_remote.remote(run_name, model)
    p = HERE / "tmp" / "modal_results" / run_name / "info.json"
    info = json.loads(p.read_text())
    err = max(np.abs(np.array(info["sst2_val_auroc"][c]) - np.array(r["auroc"][c])).max() for c in r["auroc"])
    print(f"recomputed SST-2 AUROCs match the run's stored ones to {err:.1e}")
    info["sst2_val_diff"] = r["diff"]
    info["sst2_val_diff_note"] = f"added afterwards by swap_modal.py::sst2_backfill (same directions); AUROC check {err:.1e}"
    p.write_text(json.dumps(info, indent=1))
    tt.analyze(p.parent)
