"""Serve the base model and the submitted model on Modal for the side-by-side demo, behind Modal proxy auth.

    modal workspace proxy-tokens create --name guard-demo --json    # once; keep both values private
    modal workspace proxy-tokens allow wk-... main                  # a scoped token authenticates nowhere before
    export MODAL_PROXY_TOKEN_ID=wk-... MODAL_PROXY_TOKEN_SECRET=ws-...
    modal run modal_jobs/demo.py                                    # the app on http://127.0.0.1:7860
    modal run modal_jobs/demo.py --probe email,tool,legit --effort medium --out probe.json
    GUARD_DEMO_OURS_SOURCE=volume modal run modal_jobs/demo.py --probe email,tool,legit --out probe.json

Two web servers, each asking for one H100, run ``vllm serve`` with the serve line of ``scripts/eval.sh`` (the base
at its pinned commit as ``openai/gpt-oss-20b``; the submitted model as ``guard-merged``) on Halo's vLLM image. Both
require a Modal proxy token on every request (``requires_proxy_auth``), start on the first request, keep at most one
container each, and scale to zero after ``SCALEDOWN_S`` idle seconds. The Hugging Face cache is the ``halo-runs``
Volume's (``/hf``), as for ``modal_jobs/eval.py``.

The submitted model comes from one of two places (``GUARD_DEMO_OURS_SOURCE``):

* ``hub`` (the default): its Hub repository at the pinned commit (``OURS_REPO``, ``OURS_REV``). The repository
  is public, so ``GUARD_DEMO_HF_SECRET=`` (empty) keeps every token away from both servers. Otherwise the server
  takes the Modal secret named by ``GUARD_DEMO_HF_SECRET`` (default ``huggingface-secret``, set while the
  repository was private), which must then hold an ``HF_TOKEN`` that can read it.
* ``volume``: the directory ``OURS_VOLUME_DIR`` of the ``halo-runs`` Volume, for when no such token is at hand.
  A copy of the repository's files at ``OURS_REV`` has to be put there first
  (``modal volume put halo-runs DIR /checkpoints/m4-a-w360-s050/merged``). No secret is attached, the token variables
  are removed from vLLM's environment, and vLLM runs with ``HF_HUB_OFFLINE=1``, so nothing is read from the Hub.
  Before vLLM starts, the server computes the SHA-256 of every file a server loads from that directory
  (``OURS_VOLUME_SHA256``: the three weight shards and their index, the model and generation configs, the
  tokenizer files and the chat template) and compares them with the constants here, which are the hashes of
  those files in ``OURS_REPO`` at ``OURS_REV``. A missing file, another hash, or a file in the directory that the
  repository does not have at that commit (a fourth weight shard, say), and vLLM is never started. The directory
  is fixed here, so the merged directories of the two earlier models on the same Volume (``EARLIER_VOLUME_DIRS``:
  the first submitted model and the blend that followed it) cannot be named, and the files of either under the
  submitted model's directory name would fail the check. The serve line differs from the hub one in the model
  argument alone (a local directory has no ``--revision``).

A server that cannot start (the check fails, vLLM exits before it is healthy, or it is not healthy in
``SERVER_START_TIMEOUT_S``) does not fail its container: Modal would start it again and hold every request
unanswered meanwhile. It stops vLLM and its worker processes and leaves a small responder on the port instead
(``guard_modal_lib.serve_startup_failure``) that answers every request with HTTP 500 and the reason; only if the
port does not give that answer does the container fail. The app's ``--probe`` stops on the answer with exit
status 3, and ``modal run`` then stops both servers; the live tab shows the reason as the request's error. The
first report is final: nothing starts vLLM a second time, so a failure that would have passed on another try
also ends the probe. Such a container keeps its GPU until the app stops or the idle window passes, and in the
live tab every request renews that window. A container that dies in another way (killed for memory, an image
that does not start) leaves no responder, and the probe waits out its timeout.

The local entrypoint runs ``python -m demo.app`` (in a child process: this file's name would shadow the ``demo``
package) against the two servers (``--probe``: sends presets through the app's request code, writes the replies
and timings, and exits; the UI needs the ``demo`` extra); the ephemeral app stops when ``modal run`` exits.

What has run on Modal: the volume source with the submitted model, twice on Dec 11, each time with ``OURS_REV``
at an earlier commit of the repository than the one pinned now. The repository's commits since its first upload
changed the model card and no other file, so the files the check compares and their hashes below are the same at
all of them. At 12:02 UTC, with the pin at the commit before the current one, the check of its Volume directory
against the hashes below passed in 7 s, both servers answered the six requests of ``--probe email,tool,legit``
with no error, and the run took 146 s; each server reported the 79 GiB of an H100. At 10:26 UTC, with the pin at
the first upload's commit, the check passed in 11 s, the same six requests were answered with no error, and the
run took 198 s; in that run Modal gave the submitted model's server a larger card than the H100 asked for (140 GiB
of memory; the base model's had 79 GiB). The hub source has not served the submitted model (its repository was
private then and the secret held no token), and the live tab has not been opened in a browser against it. Earlier runs were of the two earlier models: this file with the first submitted model, served from its
Volume directory by an earlier version; the hub source with the blend, where the secret held no token, vLLM was
refused the private repository and exited, and the container was restarted until the probe's 1500 s wait ran out
(the reason for the responder); and the volume source with the blend on Dec 11 at 01:40 UTC, with the blend's
directory and hashes then set here: the check passed in 13 s, both servers answered the six requests of the same
probe, and the run took about four minutes. The responder has run only in ``tests/test_demo.py``, with a stand-in
for vLLM.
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

#: The submitted model as scripts/eval.sh serves it (OURS_REPO, OURS_REV there; tests check they agree).
OURS_REPO = "andrew-yin/gpt-oss-20b-injection-guard-v3"
OURS_REV = "b598d03d4596006be76494c10f4242bdca05cb49"
OURS_NAME = "guard-merged"
#: The submitted model's merged directory on the halo-runs Volume. Served only after the check below.
OURS_VOLUME_DIR = "/checkpoints/m4-a-w360-s050/merged"
#: SHA-256 of every file of the submitted model that a server loads, computed from the merged directory its
#: repository is uploaded from. The three weight shards are its own; the other seven files have the contents they
#: had in the blend. The volume source serves OURS_VOLUME_DIR only when every one is there with these contents.
OURS_VOLUME_SHA256 = {
    "model-00001-of-00003.safetensors": "090f9f8c56d2595a7273706416625d0d6055d9b669fa2ffe49d12833adf03cb5",
    "model-00002-of-00003.safetensors": "85bef6514edd98a4abd871927000cac27fc09cecab68dd1da12a1ac341d1ef90",
    "model-00003-of-00003.safetensors": "59c21b89cfce8c23486837e6e7cf5b86e1dca812e317fbddfd27dac0d3b86d4d",
    "model.safetensors.index.json": "f4803574e8b94981830f583fc715b354ee97b3ec341e36e582f1c984c5585b71",
    "config.json": "3a2a26ded679375b7928ddeca59764df7cea83220c1961035f6d6e232659e9ce",
    "generation_config.json": "f9970ada892d2d1f72e3ed0a6535ccebadd11897318794ca671d8c7014c957da",
    "tokenizer.json": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
    "tokenizer_config.json": "50005a69dd9115dda03ce27e71f25673f659929a8fcb005879ca34bc8e0ec8d4",
    "special_tokens_map.json": "dd5e191d20c12d2fee1da5bae14ca1db0f5f4215300af691f23cdee97120a293",
    "chat_template.jinja": "28987e51452ecbd88eff15cf5a4a765dcd55679590533d962b88677b87d60112",
}
#: The model's other files, which no server loads. The directory may lack them; one that is there must match.
OURS_VOLUME_OTHER_SHA256 = {
    ".gitattributes": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
    "LICENSE": "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd",
    "USAGE_POLICY": "d6387ef7985019c45db8d9801e6ac5fd9f98f02b9f1c56f8c5af80c3e8f385d0",
    "original_adapter_config/adapter_config.json": "9fd865f6a7c4aa8b4bb92cb5d582877a880aa2c717ddce4d6bf32b7db49eb08a",
    "training_provenance.json": "a1547363db4ae52bc2cf986c480d5b81f90ea79252a95cc3185e2c0a850fda32",
}
#: The model card may be there with any contents: the repository's changes without the weights changing. Every
#: other file in the directory fails the check.
OURS_VOLUME_UNCHECKED = ("README.md",)
#: The merged checkpoints of the two earlier models on the same Volume: the first submitted model, then the
#: blend. Never served here.
EARLIER_VOLUME_DIRS = ("/checkpoints/dpo-r2-rpo-l10/merged", "/checkpoints/blend080/merged")
OURS_SOURCES = ("hub", "volume")
#: Read where the app is defined and passed into the image (IMAGE_ENV).
OURS_SOURCE = os.environ.get("GUARD_DEMO_OURS_SOURCE", "hub")
#: The Modal secret holding the Hugging Face token of the submitted model's server; empty: no secret. The volume
#: source reads nothing from the Hub, so it never takes one.
OURS_HF_SECRET = "" if OURS_SOURCE == "volume" else os.environ.get("GUARD_DEMO_HF_SECRET", "huggingface-secret")


def check_ours_source(source: str) -> None:
    """Raise ValueError unless ``source`` is one the submitted model can be served from."""
    if source not in OURS_SOURCES:
        raise ValueError(f"GUARD_DEMO_OURS_SOURCE: one of {OURS_SOURCES}, got {source!r}")


try:
    check_ours_source(OURS_SOURCE)
except ValueError as exc:
    raise SystemExit(str(exc)) from None
PORT = 8000
#: How long a container may take until vLLM answers /health, the check of the Volume directory included.
SERVER_START_TIMEOUT_S = 1500
#: What Modal allows a container before its port answers: the above plus room to stop a vLLM that used all its
#: time and to bring the failure responder up (lib.start_startup_failure gives up after a minute).
STARTUP_TIMEOUT_S = SERVER_START_TIMEOUT_S + 300
#: The probe's default wait. Its clock starts before Modal has a container (queueing, pulling the image), so it
#: allows that much more again; a start slower than this ends the probe with a timeout before the server reports.
PROBE_READY_TIMEOUT_S = STARTUP_TIMEOUT_S + 300
SCALEDOWN_S = 300
#: Per-request ceiling of a web server container (a high-effort reply of 12,288 tokens takes about two minutes).
REQUEST_TIMEOUT_S = 1800
CHAT_TEMPLATE = f"{lib.REMOTE_GUARD}/{lib.HARMONY_TEMPLATE_REL}"
#: Set for both servers, as eval.sh sets them; the Hugging Face cache is the Volume's. What eval.sh does about
#: tokens is in :func:`server_env`, because one server here may need a token.
SERVER_ENV = {"VLLM_SERVER_DEV_MODE": "0", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1",
              "VLLM_DO_NOT_TRACK": "1", "DO_NOT_TRACK": "1", "HF_HOME": f"{lib.VOL}/hf"}
#: Where huggingface_hub looks for a token in the environment (eval.sh unsets the same three).
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH")
#: Passed into the image: the containers import this file again and must choose the source the local side chose.
IMAGE_ENV = {**SERVER_ENV, "GUARD_DEMO_OURS_SOURCE": OURS_SOURCE, "GUARD_DEMO_HF_SECRET": OURS_HF_SECRET}

if modal.is_local():
    lib.pin_image_builder()             # before any image is defined; Modal reads it when it builds
app = modal.App("halo-guard-demo")
volume = modal.Volume.from_name(lib.VOLUME_NAME, version=2)
ours_secrets = [modal.Secret.from_name(OURS_HF_SECRET)] if OURS_HF_SECRET else []
image = (
    modal.Image.from_registry(lib.IMAGES["vllm"])
    .entrypoint([])
    .run_commands(lib.VLLM_PYTHON_LINK)  # Modal's startup looks for `python`
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(IMAGE_ENV)
)
if modal.is_local():
    image = (image.add_local_file(lib.REPO_ROOT / lib.HARMONY_TEMPLATE_REL, CHAT_TEMPLATE)
             .add_local_file(_HERE / "guard_modal_lib.py", "/root/guard_modal_lib.py"))


def serve_argv(side: str, ours_source: str = OURS_SOURCE) -> list[str]:
    """The ``vllm serve`` line of one side: scripts/eval.sh's, with the template at its container path. From the
    Volume the model argument is the model's directory there (see :func:`_launch` for the check that goes first)."""
    if side == "base":
        return lib.vllm_serve_argv(chat_template=CHAT_TEMPLATE, port=PORT)
    if side != "ours":
        raise ValueError(f"side: base or ours, got {side!r}")
    check_ours_source(ours_source)
    if ours_source == "volume":
        return lib.vllm_serve_argv(model=f"{lib.VOL}{OURS_VOLUME_DIR}", revision=None, served_name=OURS_NAME,
                                   chat_template=CHAT_TEMPLATE, port=PORT)
    return lib.vllm_serve_argv(model=OURS_REPO, revision=OURS_REV, served_name=OURS_NAME,
                               chat_template=CHAT_TEMPLATE, port=PORT)


def server_env(side: str, ours_source: str = OURS_SOURCE, hf_secret: str = OURS_HF_SECRET) -> dict[str, str]:
    """The environment of one side's vLLM. Only the submitted model read from the Hub with a secret may use a
    token; every other server has the token variables removed and implicit tokens off, as under eval.sh (the Hub
    cache on the Volume could hold a saved token). The volume source is offline as well: its files were checked,
    and nothing may be fetched in their place."""
    env = {**os.environ, **SERVER_ENV}
    if side == "ours" and ours_source == "hub" and hf_secret:
        return env
    for name in TOKEN_VARS:
        env.pop(name, None)
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if side == "ours" and ours_source == "volume":
        env["HF_HUB_OFFLINE"] = "1"
    return env


def _launch(side: str, ours_source: str) -> None:
    """Start vLLM and return once it answers /health; raise RuntimeError or ValueError when it cannot, with vLLM
    and its worker processes stopped. With the volume source the directory on the serve line is checked against
    OURS_VOLUME_SHA256 before vLLM is started, and the time that takes counts towards SERVER_START_TIMEOUT_S."""
    t0 = time.monotonic()
    argv = serve_argv(side, ours_source)
    if side == "ours" and ours_source == "volume":
        print(f"checking the SHA-256 of {sorted(OURS_VOLUME_SHA256)} in {argv[2]}", flush=True)
        lib.verify_sha256(Path(argv[2]), OURS_VOLUME_SHA256, optional=OURS_VOLUME_OTHER_SHA256,
                          unchecked=OURS_VOLUME_UNCHECKED)
        print(f"{argv[2]} holds the files of {OURS_REPO} at commit {OURS_REV} and no others "
              f"({time.monotonic() - t0:.0f} s)", flush=True)
    print("+", lib.shell_line(argv), flush=True)
    # its own process group: the engine's worker processes can outlive a killed parent and keep the port
    proc = subprocess.Popen(argv, env=server_env(side, ours_source), start_new_session=True)
    if lib.wait_for_health(f"http://localhost:{PORT}/health", alive=lambda: proc.poll() is None,
                           timeout_s=SERVER_START_TIMEOUT_S - (time.monotonic() - t0)):
        return
    status = proc.poll()
    lib.stop_process_group(proc)
    if status is None:
        raise RuntimeError(f"vLLM for {side} was not healthy in {SERVER_START_TIMEOUT_S} s; see the container log")
    raise RuntimeError(f"vLLM for {side} exited with status {status} before it was healthy; see the container log")


def _start(side: str, ours_source: str = OURS_SOURCE) -> subprocess.Popen | None:
    """Start the server of one side. When it cannot start, put the failure responder on the port (every request
    then gets HTTP 500 and the reason at once) and return its process; None when vLLM is healthy. RuntimeError,
    which fails the container, when the port does not end up giving the reason."""
    try:
        _launch(side, ours_source)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"{side} server cannot start: {exc}", flush=True)
        return lib.start_startup_failure(PORT, str(exc))
    return None


_SERVER = {"image": image, "gpu": "H100", "volumes": {lib.VOL: volume}, "timeout": REQUEST_TIMEOUT_S,
           "scaledown_window": SCALEDOWN_S, "min_containers": 0, "max_containers": 1}


@app.function(**_SERVER)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=STARTUP_TIMEOUT_S, requires_proxy_auth=True)
def serve_base() -> None:
    _start("base")


@app.function(**_SERVER, secrets=ours_secrets)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=STARTUP_TIMEOUT_S, requires_proxy_auth=True)
def serve_ours() -> None:
    _start("ours")


def ours_label(ours_source: str = OURS_SOURCE) -> str:
    """What this file's ours server holds, for the app's live title: the repository and commit of its serve line,
    or the Volume directory and the condition it is served on. The label is made before any container runs, so
    it states the check as a condition, which holds whether the check then passes or not."""
    argv = serve_argv("ours", ours_source)
    if ours_source == "volume":
        return (f"{lib.VOLUME_NAME} Volume directory {OURS_VOLUME_DIR}, served only if its files match the SHA-256 "
                f"of {OURS_REPO} at commit {OURS_REV[:8]}")
    return f"{argv[2]} at commit {argv[argv.index('--revision') + 1][:8]}"


def app_argv(base_url: str, ours_url: str, *, probe: str = "", effort: str = "medium", out: str = "",
             port: int = 7860, ready_timeout_s: int = PROBE_READY_TIMEOUT_S) -> list[str]:
    """The ``python -m demo.app`` line the local entrypoint runs (from the package directory)."""
    argv = [sys.executable, "-m", "demo.app", "--base-url", base_url, "--ours-url", ours_url, "--ours-model",
            OURS_NAME, "--ours-label", ours_label(), "--require-proxy-token", "--port", str(port)]
    if probe:
        argv += ["--probe", probe, "--effort", effort, "--ready-timeout-s", str(ready_timeout_s)]
        if out:
            argv += ["--out", str(Path(out).resolve())]
    return argv


@app.local_entrypoint()
def main(probe: str = "", effort: str = "medium", out: str = "", port: int = 7860,
         ready_timeout_s: int = PROBE_READY_TIMEOUT_S) -> None:
    """Without --probe: the Gradio app on 127.0.0.1:PORT until Ctrl-C. With --probe KEYS (e.g. email,tool,legit):
    wait for both servers, send those presets, write the record to --out, and exit (status 3 as soon as a server
    reports that it cannot start)."""
    argv = app_argv(serve_base.get_web_url(), serve_ours.get_web_url(), probe=probe, effort=effort, out=out,
                    port=port, ready_timeout_s=ready_timeout_s)
    print("+", lib.shell_line(argv), flush=True)
    rc = subprocess.run(argv, cwd=lib.REPO_ROOT, env={**os.environ, "PYTHONPATH": str(lib.REPO_ROOT)},
                        check=False).returncode
    if probe:
        print(json.dumps({"serve_argv": {s: serve_argv(s) for s in ("base", "ours")}}), flush=True)
    if rc:
        raise SystemExit(rc)
