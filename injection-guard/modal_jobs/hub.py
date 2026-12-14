"""Private Hugging Face upload of a merged model or an adapter straight from the `halo-runs` Volume.

  HF_TOKEN=... modal run modal_jobs/hub.py --kind merged --src /checkpoints/X/merged --repo org/name \
      --card path/to/card.txt

The repo is created private, or must already be private; nothing is ever made public here. The token is read from
the local HF_TOKEN and handed to the function as an ephemeral secret, never stored on Modal.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal
from huggingface_hub import HfApi

_HERE = Path(__file__).resolve().parent
for _d in (_HERE, Path("/root")):
    if (_d / "guard_modal_lib.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_modal_lib as lib  # noqa: E402

UPLOAD_TIMEOUT_S = 3 * 3600

app = modal.App("halo-guard-hub")
volume = modal.Volume.from_name(lib.VOLUME_NAME, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==2.6.0", "hf_xet==1.8.0")
if modal.is_local():
    image = image.add_local_file(_HERE / "guard_modal_lib.py", "/root/guard_modal_lib.py")
token_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})
UPLOADERS = {"merged": lib.upload_merged_private, "adapter": lib.upload_adapter_private}


@app.function(image=image, volumes={lib.VOL: volume}, secrets=[token_secret], timeout=UPLOAD_TIMEOUT_S,
              cpu=4, memory=8192)
def upload(kind: str, src: str, repo: str, card: str | None, commit_message: str) -> dict:
    """Upload ``src`` (a path on the Volume) to the private repo ``repo``; returns the upload record."""
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is empty: export it locally before `modal run`")
    folder = Path(lib.VOL) / src.lstrip("/")
    record = UPLOADERS[kind](HfApi(token=os.environ["HF_TOKEN"]), repo, str(folder),
                             commit_message=commit_message, card=card)
    return {"kind": kind, "src": src, **record}


@app.local_entrypoint()
def main(kind: str, src: str, repo: str, card: str = "", message: str = "") -> None:
    if kind not in UPLOADERS:
        raise SystemExit(f"--kind must be one of {sorted(UPLOADERS)}")
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is empty: export it before `modal run`")
    text = Path(card).read_text(encoding="utf-8") if card else None
    print(json.dumps(upload.remote(kind, src, repo, text, message or f"{kind} from {src}"), indent=2))
