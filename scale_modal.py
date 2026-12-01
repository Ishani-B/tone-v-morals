"""Phases 2-4 on Modal, one model per call so that --detach keeps each alive if the laptop sleeps.
    modal run --detach scale_modal.py::main --model Qwen/Qwen2.5-3B-Instruct --run-name scale_20261201 [--quick]
Results: volume mech-interp-runs/<run-name>/<model>/ (modal volume get).
"""
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hardened_sweep as hs  # noqa: E402
import trust_sweep as ts  # noqa: E402

app = modal.App("morality-scale")
image = ts.image
for f in ("trust_sweep.py", "swap_test.py", "tone_test.py", "conflict_battery.py", "scale_core.py"):
    image = image.add_local_file(str(HERE / f), remote_path=f"{hs.SOURCE_DIR}/{f}")
COMMON = dict(image=image, memory=24576, volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])


def _job(model, run_name, quick):
    import scale_core
    out = Path(hs.RUNS_DIR) / run_name / model.split("/")[-1]
    scale_core.run(model, out, hs.RUNS_DIR, quick=quick, commit=hs.runs_volume.commit)
    hs.hf_cache_volume.commit()


@app.function(gpu="A10G", timeout=150 * 60, **COMMON)  # the timeout is also the cost cap
def small(model: str, run_name: str, quick: bool):
    _job(model, run_name, quick)


@app.function(gpu="A100-40GB", timeout=100 * 60, **COMMON)
def big(model: str, run_name: str, quick: bool):
    _job(model, run_name, quick)


@app.function(image=image, timeout=120, secrets=[modal.Secret.from_name("huggingface-secret")])
def check_access(models: list[str]) -> dict:
    from huggingface_hub import HfApi
    out = {}
    for m in models:
        try:
            HfApi().auth_check(m)
            out[m] = "ok"
        except Exception as e:
            out[m] = type(e).__name__
    return out


@app.local_entrypoint()
def main(model: str, run_name: str, quick: bool = False):
    # spawn, not remote: a .remote() call is cancelled when the laptop sleeps, even with --detach
    c = (big if "7B" in model or "8B" in model else small).spawn(model, run_name, quick)
    print("spawned", c.object_id)


@app.local_entrypoint()
def access():
    print(check_access.remote(["meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.2-1B"]))
