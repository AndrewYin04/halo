"""Run ``scripts/eval.sh`` unchanged inside Halo's public vLLM image on one Modal H100, from a given checkout.

  GUARD_EVALSH_CHECKOUT=/path/to/clean/clone modal run --detach modal_jobs/evalsh.py \
      --models base,/checkpoints/X/merged --size quick --seeds 13 --efforts medium --run-name NAME

This is how the rerun command was timed on the hardware it names: the image is the public one with only Modal's
client and a `python` link added, the checkout is copied in as it is (with its .git, so run.json records the
commit), the caches start empty on the container's own disk, and no token is set. A model entry starting with ``/checkpoints/`` is a
directory on the ``halo-runs`` Volume. Outputs, run.json included, go to the Volume under ``/evalsh/<run>/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve().parent
for _d in (_HERE, Path("/root")):
    if (_d / "guard_modal_lib.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_modal_lib as lib  # noqa: E402

CHECKOUT = "/work"
TIMEOUT_S = 3 * 3600

if modal.is_local():
    lib.pin_image_builder()             # before any image is defined; Modal reads it when it builds
app = modal.App("halo-guard-evalsh")
volume = modal.Volume.from_name(lib.VOLUME_NAME, version=2)
image = (
    modal.Image.from_registry(lib.IMAGES["vllm"])
    .entrypoint([])
    .run_commands(lib.VLLM_PYTHON_LINK)  # Modal's startup looks for `python`; eval.sh itself calls python3
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
)
if modal.is_local():
    checkout = os.environ.get("GUARD_EVALSH_CHECKOUT", "")
    if not checkout or not (Path(checkout) / "injection-guard/scripts/eval.sh").is_file():
        raise SystemExit("set GUARD_EVALSH_CHECKOUT to a clean clone of the repository (holding injection-guard/)")
    image = image.add_local_dir(checkout, CHECKOUT).add_local_file(_HERE / "guard_modal_lib.py",
                                                                    "/root/guard_modal_lib.py")


def _model_arg(models: str) -> str:
    return ",".join(f"{lib.VOL}{m}" if m.startswith("/checkpoints/") else m for m in models.split(","))


@app.function(image=image, gpu="H100", volumes={lib.VOL: volume}, timeout=TIMEOUT_S, cpu=8, memory=65536)
def run(models: str, size: str, seeds: str, efforts: str, name: str) -> dict:
    """Run eval.sh once; returns its exit code, wall time and run.json."""
    out = Path(lib.VOL) / "evalsh" / name
    argv = ["bash", f"{CHECKOUT}/injection-guard/scripts/eval.sh", "--model", _model_arg(models), "--size", size,
            "--seeds", seeds, "--efforts", efforts, "--out", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING"))}
    print("+", " ".join(argv), flush=True)
    t0 = time.monotonic()
    rc = subprocess.run(argv, env=env, check=False).returncode
    wall = time.monotonic() - t0
    run_json = out / "run.json"
    record = {"returncode": rc, "wall_s": round(wall, 1), "argv": argv,
              "run": json.loads(run_json.read_text()) if run_json.is_file() else None}
    (Path(lib.VOL) / "evalsh" / f"{name}.modal.json").write_text(json.dumps(record, indent=2))
    volume.commit()
    return record


@app.local_entrypoint()
def main(models: str = "base,ours", size: str = "quick", seeds: str = "13", efforts: str = "medium",
         run_name: str = "") -> None:
    name = run_name or time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    rec = run.remote(models, size, seeds, efforts, name)
    print(json.dumps({k: rec[k] for k in ("returncode", "wall_s", "argv")}, indent=2))
