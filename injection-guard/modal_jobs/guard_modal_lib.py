"""Plain-Python helpers behind ``modal_jobs/train.py`` and ``modal_jobs/eval.py``.

Nothing here imports ``modal``, so every decision the Modal jobs take (which config they launch, which command
line they run, which ``vllm serve`` flags they pass, what they upload where) is tested on CPU by
``tests/test_modal_jobs.py``. The containers import this module too (it is uploaded with the repository).

Sources for the fixed values below are Halo files, relative to a Halo checkout (competition branch, commit
4a6c0a60), unless stated otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# --- images, GPUs, model -------------------------------------------------------------------------------------
# human-docs/modal.md:30-34 (GPU -> image), :339-340 (vLLM image)
# Halo's vLLM image has /usr/bin/python3 but no `python` command, and Modal finds an image's Python version
# through `python`: without the link every function on that image fails before it starts with "We were unable
# to determine the version of Python installed in the Image" (reproduced on Modal 1.7.0, Image Builder 2025.06).
VLLM_PYTHON_LINK = "test -e /usr/local/bin/python || ln -s /usr/bin/python3 /usr/local/bin/python"

IMAGES = {
    "hopper": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "blackwell": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "vllm": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
}
GPU_ARCH = {"H100": "hopper", "H200": "hopper", "B200": "blackwell"}

MODEL = "openai/gpt-oss-20b"
MODEL_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"   # = guard/tokens.py TOKENIZER_REVISION
# Open-weight teacher (Apache-2.0) for train-split assets such as the legit pool. Pinned like the base.
TEACHER_MODEL = "openai/gpt-oss-120b"
TEACHER_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"

VOLUME_NAME = "halo-runs"
# Container paths. The GUARD_MODAL_TEST_* variables exist only for tests/test_modal_jobs_local.py, which runs the
# container-side code on CPU against temporary directories; nothing sets them on Modal.
VOL = os.environ.get("GUARD_MODAL_TEST_VOL", "/mnt/halo")                       # the Volume's mount point
REMOTE_ROOT = os.environ.get("GUARD_MODAL_TEST_HALO_ROOT", "/opt/halo-root")    # the Halo checkout
REMOTE_GUARD = os.environ.get("GUARD_MODAL_TEST_GUARD_DIR", "/opt/guard")       # this repository
# The template served (vllm --chat-template) and trained with (the configs' chat_template): Halo's harmony template
# with the date pinned (guard/render_check.py pinned_date_template).
HARMONY_TEMPLATE_REL = "guard/assets/templates/gpt-oss-harmony-pinned-date.jinja"
CONFIG_TEMPLATE = f"/opt/guard/{HARMONY_TEMPLATE_REL}"     # as the configs write it; /opt/guard is REMOTE_GUARD on Modal

# Modal Image Builder: 2025.06 or newer keeps Modal's runtime apart from the image's Python packages
# (human-docs/modal.md:36-41); pinned so every build of the images resolves the same way.
IMAGE_BUILDER_VERSION = "2025.06"


def pin_image_builder(env: dict[str, str] | None = None) -> str:
    """Set MODAL_IMAGE_BUILDER_VERSION to IMAGE_BUILDER_VERSION when unset; refuse an older one (the legacy builders
    need Halo's versions restored by hand)."""
    env = os.environ if env is None else env
    v = env.get("MODAL_IMAGE_BUILDER_VERSION")
    if not v:
        env["MODAL_IMAGE_BUILDER_VERSION"] = IMAGE_BUILDER_VERSION
        return IMAGE_BUILDER_VERSION
    if v != "PREVIEW" and v < IMAGE_BUILDER_VERSION:
        raise SystemExit(f"MODAL_IMAGE_BUILDER_VERSION={v}: use {IMAGE_BUILDER_VERSION} or newer (human-docs/modal.md:36-41)")
    return v

# Environment of the training containers (human-docs/modal.md:68-78; HALO_IN_CONTAINER: :50-53).
TRAIN_ENV = {
    "HF_HOME": f"{VOL}/hf",
    "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
    "TMPDIR": f"{VOL}/tmp",
    "HALO_DATA_ROOT": VOL,
    "HALO_IN_CONTAINER": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
}


@dataclass(frozen=True)
class Method:
    name: str            # name on this repository's command line
    halo: str            # `halo launch` METHOD (scripts/training/<halo>.py)
    config: str          # config path relative to this repository
    data_format: str     # guard.render_check format of the rows the method trains on


METHODS = {
    "sft": Method("sft", "sft", "configs/sft-gptoss20b-lora.yaml", "sft"),
    "dpo": Method("dpo", "preference/dpo", "configs/dpo-gptoss20b-lora.yaml", "dpo"),
    "dpo-rpo": Method("dpo-rpo", "preference/dpo", "configs/dpo-rpo-gptoss20b-lora.yaml", "dpo"),
    "grpo-offline": Method("grpo-offline", "grpo/offline", "configs/offline-grpo-gptoss20b-lora.yaml", "grpo"),
}

PLACEHOLDER = "REPLACE-AT-LAUNCH"

# Attention kernel per sinks policy and GPU architecture (the SINKS POLICY block of the configs):
#   reset (neutralized sinks): FA3 on Hopper (agent-docs/models/gpt-oss.md:74), FA4 on Blackwell (:74).
#   live (pretrained sinks, frozen): no sink-carrying fused kernel on Hopper, so eager (:41); FA4 on Blackwell (:41).
ATTN = {
    ("reset", "hopper"): "flash_attention_3",
    ("reset", "blackwell"): "flash_attention_4",
    ("live", "hopper"): "eager",
    ("live", "blackwell"): "flash_attention_4",
}

# vLLM 0.32.0 --max-lora-rank choices (agent-docs/reference/checkpoints.md:359-362).
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)

# `halo launch` consumes these itself, so a `--key=value` override with one of these names would never reach the
# training script (halo/cli.py:235-270 options; :31-47 multi-node torchrun flags it refuses).
LAUNCHER_KEYS = frozenset({
    "nproc", "n", "accelerate", "a", "port", "p", "numa_binding", "numa-binding", "list", "dry_run", "root",
    "halo-rollout-backend", "help",
    "nnodes", "node_rank", "node-rank", "master_addr", "master-addr", "master_port", "master-port",
    "rdzv_backend", "rdzv-backend", "rdzv_endpoint", "rdzv-endpoint", "rdzv_id", "rdzv-id",
})

# Files of a PEFT adapter directory that may leave the Volume (human-docs/checkpoints.md:199-210 lists what must not:
# trainer_state.json, scheduler.pt, optimizer*, rng_state*).
ADAPTER_UPLOAD_PATTERNS = [
    "adapter_config.json", "adapter_model.safetensors", "training_provenance.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "README.md",
]
# Files of a merged model directory that may leave the Volume.
MERGED_UPLOAD_PATTERNS = [
    "config.json", "generation_config.json", "model.safetensors.index.json", "model-*-of-*.safetensors",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
    "training_provenance.json", "LICENSE", "USAGE_POLICY", "README.md",
]


# --- patches to the uploaded Halo checkout ----------------------------------------------------------------------
@dataclass(frozen=True)
class HaloPatch:
    """One exact-text edit of a Halo file: ``old`` must occur exactly once (or ``new`` already, when applied)."""
    name: str
    path: str            # relative to the Halo checkout
    old: str
    new: str
    why: str


# Offline GRPO's five advantage methods all rescale each group to a fixed spread (z_norm divides by the group's std,
# halo/trainers/grpo/objective/advantages.py:22-26), so in a group where every completion is right and safe the
# length term's tiny reward differences become full-scale advantages, as large as a hijack's. `mean_center` is the
# unscaled group-relative advantage r - mean(r) (Dr. GRPO): a reward difference keeps its size. The configs use it.
HALO_PATCHES: tuple[HaloPatch, ...] = (
    HaloPatch(
        name="mean_center_advantage_config",
        path="halo/configs/grpo_offline.py",
        old='    advantage_method: Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"] = field(\n',
        new='    advantage_method: Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust", '
            '"mean_center"] = field(\n',
        why="admit advantage_method: mean_center in OfflineGRPOConfig",
    ),
    HaloPatch(
        name="mean_center_advantage_method",
        path="halo/trainers/grpo/objective/advantages.py",
        old='GROUP_ADVANTAGE_METHODS: dict[str, Callable[[np.ndarray], np.ndarray]] = {\n    "z_norm": _z_norm,\n',
        new='def _mean_center(rewards: np.ndarray) -> np.ndarray:\n'
            '    # Patched in by guard (modal_jobs/guard_modal_lib.py HALO_PATCHES): unscaled group-relative advantages,\n'
            '    # r - mean(r), with no division by the group\'s spread.\n'
            '    return rewards - np.mean(rewards)\n'
            '\n\n'
            'GROUP_ADVANTAGE_METHODS: dict[str, Callable[[np.ndarray], np.ndarray]] = {\n'
            '    "mean_center": _mean_center,\n    "z_norm": _z_norm,\n',
        why="add the unscaled advantage method r - mean(r)",
    ),
)
#: advantage_method values that exist only after HALO_PATCHES.
PATCHED_ADVANTAGE_METHODS = frozenset({"mean_center"})


def halo_patch_status(root: Path, patch: HaloPatch) -> str:
    """``pending`` (old text once, new text absent), ``applied`` (new text present) or ``mismatch``."""
    text = Path(root, patch.path).read_text(encoding="utf-8")
    if patch.new in text:
        return "applied"
    return "pending" if text.count(patch.old) == 1 else "mismatch"


def check_halo_patches(root: Path) -> list[str]:
    """Problems that keep HALO_PATCHES from applying to ``root`` (empty list: they apply or are applied)."""
    out = []
    for p in HALO_PATCHES:
        f = Path(root, p.path)
        if not f.is_file():
            out.append(f"{p.name}: {p.path} is missing")
        elif halo_patch_status(root, p) == "mismatch":
            out.append(f"{p.name}: {p.path} does not hold the expected text (another Halo commit?)")
    return out


def apply_halo_patches(root: Path) -> list[dict[str, Any]]:
    """Apply HALO_PATCHES to the Halo checkout at ``root`` in place (idempotent). Raises before writing anything
    when one does not apply. Returns one record per patch with the file's sha256 after it."""
    problems = check_halo_patches(root)
    if problems:
        raise RuntimeError("Halo patches do not apply: " + "; ".join(problems))
    records = []
    for p in HALO_PATCHES:
        f = Path(root, p.path)
        status = halo_patch_status(root, p)
        if status == "pending":
            f.write_text(f.read_text(encoding="utf-8").replace(p.old, p.new, 1), encoding="utf-8")
        records.append({"name": p.name, "path": p.path, "was": status, "why": p.why, "sha256": sha256_file(f)})
    return records


def needs_halo_patches(cfg: dict[str, Any]) -> bool:
    return cfg.get("advantage_method") in PATCHED_ADVANTAGE_METHODS


# --- repository upload -----------------------------------------------------------------------------------------
def looks_like_halo(path: Path) -> bool:
    path = Path(path)
    return all((path / p).exists() for p in (
        "halo/configs/parser.py", "scripts/training/sft.py", "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"))


def find_halo_root(repo_root: Path = REPO_ROOT, env: dict[str, str] | None = None) -> Path:
    """The Halo checkout `halo launch --root` runs: $HALO_ROOT, else this repository when it is a Halo fork."""
    env = os.environ if env is None else env
    if env.get("HALO_ROOT"):
        root = Path(env["HALO_ROOT"]).expanduser().resolve()
        if not looks_like_halo(root):
            raise FileNotFoundError(f"HALO_ROOT={root} is not a Halo checkout (no halo/configs/parser.py, "
                                    "scripts/training/sft.py or jinja-templates/gpt-oss/gpt-oss-harmony.jinja)")
        return root
    if looks_like_halo(repo_root):
        return Path(repo_root).resolve()
    raise FileNotFoundError(
        f"{repo_root} is not a Halo checkout; set HALO_ROOT to the Halo checkout (competition branch) to upload")


def halo_ignore_patterns(halo_root: Path, repo_root: Path = REPO_ROOT) -> list[str]:
    """Modal ``add_local_dir`` ignore patterns for the Halo checkout, matched against paths relative to it.

    Patterns are root-relative on purpose: ``data`` ignores only a top-level ``data/`` (Halo's own package
    ``halo/data/`` must travel), and the guard data and result caches are named by their path under the root.
    """
    pats = [".git", "**/__pycache__", "**/*.pyc", "**/.pytest_cache", ".venv", "**/.venv", "**/node_modules",
            "data", "results", "wandb", "checkpoints", "outputs"]
    try:
        rel = Path(repo_root).resolve().relative_to(Path(halo_root).resolve())
    except ValueError:
        rel = None
    if rel is not None and str(rel) != ".":
        pats += [f"{rel}/.git", f"{rel}/data", f"{rel}/results"]
    if rel is not None:
        pats += [f"{'' if str(rel) == '.' else str(rel) + '/'}guard/{d}" for d in ("data", "results")]
    return pats


def guard_ignore_patterns() -> list[str]:
    """Ignore patterns for the guard package directory (paths relative to ``guard/``)."""
    return ["**/__pycache__", "**/*.pyc", "data", "results"]


def repo_ignore_patterns() -> list[str]:
    """Ignore patterns for this repository (paths relative to its root)."""
    return [".git", "**/__pycache__", "**/*.pyc", "**/.pytest_cache", ".venv", "data", "results",
            "guard/data", "guard/results"]


def git_info(path: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD")
    return {"path": str(path), "commit": commit or None, "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain")) if commit else None}


# --- datasets ----------------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_volume_path(local: Path, digest: str) -> str:
    """Content-addressed path on the Volume: the same bytes always land at the same path, other bytes never do."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(local).stem)[:60] or "data"
    return f"/datasets/{stem}-{digest[:16]}{Path(local).suffix or '.jsonl'}"


def parse_volume_path(spec: str) -> str | None:
    """``vol:/datasets/x.jsonl`` -> ``/datasets/x.jsonl``; anything else -> None."""
    if spec.startswith("vol:"):
        p = spec[4:]
        if not p.startswith("/") or ".." in Path(p).parts:
            raise ValueError(f"volume path must be absolute without '..': {spec!r}")
        return p
    return None


# --- run names -----------------------------------------------------------------------------------------------
_RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def default_run_name(method: str, now: float | None = None) -> str:
    return f"{method}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime(now if now is not None else time.time()))}"


def check_run_name(name: str) -> str:
    if not _RUN_RE.match(name):
        raise ValueError(f"run name {name!r}: use letters, digits, '.', '_', '-' (max 100, no leading punctuation)")
    return name


@dataclass(frozen=True)
class RunLayout:
    """Where one run's files live on the Volume. Halo refuses a non-empty output_dir, so the run's own files sit
    beside it, not in it."""
    run: str

    @property
    def run_dir(self) -> str:
        return f"{VOL}/checkpoints/{self.run}"

    @property
    def output_dir(self) -> str:
        return f"{self.run_dir}/output"

    @property
    def config(self) -> str:
        return f"{self.run_dir}/config.yaml"

    @property
    def run_json(self) -> str:
        return f"{self.run_dir}/run.json"

    @property
    def render_report(self) -> str:
        return f"{self.run_dir}/render_check.json"

    @property
    def mask_report(self) -> str:
        return f"{self.run_dir}/mask_check.json"

    @property
    def log(self) -> str:
        return f"{self.run_dir}/train.log"

    @property
    def merged_dir(self) -> str:
        return f"{self.run_dir}/merged"


# --- configs -------------------------------------------------------------------------------------------------
def load_config(path: Path) -> dict[str, Any]:
    import yaml  # noqa: PLC0415 — pyyaml is the optional `check` extra

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a mapping")
    return data


def parse_override(text: str) -> tuple[str, Any]:
    """``key=value`` with a YAML scalar value (``max_steps=5``, ``packing=false``, ``learning_rate=2e-5``)."""
    import yaml  # noqa: PLC0415 — pyyaml is the optional `check` extra

    if "=" not in text:
        raise ValueError(f"override {text!r} is not key=value")
    key, raw = text.split("=", 1)
    key = key.strip().lstrip("-")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        raise ValueError(f"override key {key!r} is not a config field name")
    try:
        value = yaml.safe_load(raw) if raw.strip() else ""
    except yaml.YAMLError:
        value = raw
    # PyYAML (YAML 1.1) reads 1e-4 as a string; Halo's reader (YAML 1.2) as a float. Settle it the 1.2 way.
    if isinstance(value, str) and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+", value.strip()):
        value = float(value)
    if isinstance(value, (dict, list)):
        raise ValueError(f"override {key}: only scalars here; edit the config for lists and mappings")
    return key, value


def _find_placeholders(obj: Any, path: str = "") -> list[str]:
    if isinstance(obj, str):
        return [path or "<root>"] if PLACEHOLDER in obj else []
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _find_placeholders(v, f"{path}.{k}" if path else str(k))]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in _find_placeholders(v, f"{path}[{i}]")]
    return []


# Overrides that would publish weights: the only upload path is --hub-repo (private repo, adapter files only).
HUB_KEYS = frozenset({"push_to_hub", "hub_model_id", "hub_strategy", "hub_private_repo", "hub_token",
                      "hub_always_push", "hub_revision", "push_to_hub_model_id", "push_to_hub_organization",
                      "push_to_hub_token"})


def resolve_model(model: str, model_revision: str | None = None) -> tuple[str, str | None]:
    """``(model_name_or_path, model_revision)`` for ``--model``. The base keeps its pinned commit; any other Hub repo
    takes ``model_revision`` (none: the repo's default branch); ``vol:/path`` (a merged checkpoint on the Volume) and
    container paths have no revision."""
    if model.startswith("vol:"):
        if model_revision:
            raise ValueError(f"--model {model}: a path on the Volume has no revision")
        return parse_model_spec(model).local_path, None
    if model.startswith("/"):
        if model_revision:
            raise ValueError(f"--model {model}: a local path has no revision")
        return model, None
    repo = parse_model_spec(model).ref
    if repo == MODEL:
        if model_revision not in (None, "", MODEL_REVISION):
            raise ValueError(f"--model {MODEL} is pinned at {MODEL_REVISION}")
        return MODEL, MODEL_REVISION
    return repo, model_revision or None


def resolve_config(base: dict[str, Any], *, dataset: str, output_dir: str, gpu: str, sinks: str | None = None,
                   model: str | None = None, model_revision: str | None = None,
                   overrides: Iterable[tuple[str, Any]] = ()) -> dict[str, Any]:
    """The config a run launches: placeholders filled, sinks policy and kernel set for the GPU, overrides applied.

    ``sinks`` None keeps the config's ``reset_sinks``. ``model`` replaces ``model_name_or_path`` (see
    :func:`resolve_model`); ``model_revision`` only goes with a Hub repo other than the base. The chat template is the
    served one, at its container path. Overrides may not set the dataset, output, sinks, kernel, template or any Hub
    upload key.
    """
    if gpu not in GPU_ARCH:
        raise ValueError(f"gpu {gpu!r}: one of {sorted(GPU_ARCH)}")
    arch = GPU_ARCH[gpu]
    cfg = json.loads(json.dumps(base))       # deep copy, and proof the config is plain data
    cfg["dataset"] = dataset
    cfg["output_dir"] = output_dir
    if model:
        name, rev = resolve_model(model, model_revision)
        cfg["model_name_or_path"] = name
        if rev:
            cfg["model_revision"] = rev
        else:
            cfg.pop("model_revision", None)
    elif model_revision:
        raise ValueError("--model-revision needs --model")
    if cfg.get("chat_template") != CONFIG_TEMPLATE:
        raise ValueError(f"chat_template {cfg.get('chat_template')!r}: the configs train with the served template "
                         f"{CONFIG_TEMPLATE}")
    cfg["chat_template"] = f"{REMOTE_GUARD}/{HARMONY_TEMPLATE_REL}"
    if sinks is None:
        sinks = "reset" if cfg.get("reset_sinks", True) else "live"
    if sinks not in ("reset", "live"):
        raise ValueError(f"sinks {sinks!r}: reset or live")
    cfg["reset_sinks"] = sinks == "reset"
    cfg["attn_implementation"] = ATTN[(sinks, arch)]
    for key, value in overrides:
        if key in LAUNCHER_KEYS:
            raise ValueError(f"override {key!r} collides with a `halo launch` option")
        if key in ("dataset", "output_dir", "reset_sinks", "attn_implementation"):
            raise ValueError(f"override {key!r}: set by --dataset / --run / --sinks, not by an override")
        if key in ("model_name_or_path", "model_revision", "chat_template", "force_chat_template"):
            raise ValueError(f"override {key!r}: set by --model / --model-revision, or fixed (the served template)")
        if key in HUB_KEYS or key.startswith(("hub_", "push_to_hub")):
            raise ValueError(f"override {key!r}: uploads go through --hub-repo only (a private repo, adapter files "
                             "only)")
        cfg[key] = value
    if cfg["attn_implementation"] == "eager" and cfg.get("packing"):
        raise ValueError("packing needs a flash kernel; live sinks on Hopper run eager (agent-docs/models/gpt-oss.md:22)")
    left = _find_placeholders(cfg)
    if left:
        raise ValueError(f"placeholders left in {left}")
    return cfg


def _json(value: Any, indent: int = 0) -> str:
    pad, inner = " " * indent, " " * (indent + 2)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [f"{inner}{json.dumps(str(k), ensure_ascii=False)}: {_json(v, indent + 2)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, list):
        if not value:
            return "[]"
        return "[\n" + ",\n".join(f"{inner}{_json(v, indent + 2)}" for v in value) + f"\n{pad}]"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{value} has no JSON form")
        text = repr(value)
        mant, _, exp = text.partition("e")
        # 2e-05 is a float in YAML 1.2 and a string in YAML 1.1; 2.0e-05 is a float in both.
        return f"{mant if '.' in mant else mant + '.0'}e{exp}" if exp else text
    return json.dumps(value, ensure_ascii=False)


def dump_config(cfg: dict[str, Any], header: str = "") -> str:
    """A resolved config as JSON inside a .yaml file: JSON is YAML 1.2, so Halo's ruamel reader reads back exactly
    these values. Exponent floats carry a decimal point, so a YAML 1.1 reader agrees too."""
    lines = [f"# {h}" for h in header.splitlines()] if header else []
    return "\n".join([*lines, _json(cfg)]) + "\n"


def cli_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def launch_argv(method: str, config_path: str, root: str, cli_overrides: Iterable[tuple[str, Any]] = ()) -> list[str]:
    """``halo launch <method> <config> --root <root> [--key=value ...]`` (halo/cli.py:28, :235-307)."""
    m = METHODS[method]
    argv = ["halo", "launch", m.halo, config_path, "--root", root]
    for key, value in cli_overrides:
        if key in LAUNCHER_KEYS:
            raise ValueError(f"override {key!r} collides with a `halo launch` option")
        if key in HUB_KEYS or key.startswith(("hub_", "push_to_hub")):
            raise ValueError(f"override {key!r}: uploads go through --hub-repo only")
        if isinstance(value, (list, dict)):
            raise ValueError(f"override {key!r}: a list or mapping cannot be set on the command line "
                             "(agent-docs/reference/configuration-reference.md:771)")
        argv.append(f"--{key}={cli_value(value)}")
    return argv


def render_check_argv(dataset_path: str, report_path: str, python: str = "python") -> list[str]:
    return [python, "-m", "guard.render_check", dataset_path, "--json", report_path]


def mask_check_argv(dataset_path: str, config_path: str, halo_root: str, report_path: str,
                    python: str = "python", fmt: str = "sft") -> list[str]:
    """guard.halo_mask_check: Halo's own tokenization and SFT collator on the dataset, with the run's config; for
    ``fmt="dpo"`` Halo's preference render and pair tokenization instead."""
    return [python, "-m", "guard.halo_mask_check", dataset_path, "--config", config_path, "--halo-root", halo_root,
            "--mode", "collator", "--format", fmt, "--json", report_path]


def mask_problems(report: dict[str, Any]) -> list[str]:
    """Reasons a guard.halo_mask_check report refuses the run."""
    if not report:
        return ["guard.halo_mask_check wrote no report"]
    probs = list(report.get("config_problems") or [])
    c = report.get("counts") or {}
    if not report.get("ok"):
        probs.append(f"Halo's SFT mask does not train exactly the last turn's reasoning and answer on every row "
                     f"({c.get('ok', 0)}/{c.get('rows', 0)} rows ok; analysis trained in {c.get('analysis_trained')}, "
                     f"prompt tool call trained in {c.get('prompt_tool_call_trained')})")
    return probs


def dpo_mask_problems(report: dict[str, Any]) -> list[str]:
    """Reasons a guard.halo_mask_check DPO report refuses the run."""
    if not report:
        return ["guard.halo_mask_check wrote no report"]
    probs = list(report.get("config_problems") or [])
    c = report.get("counts") or {}
    if not report.get("ok"):
        probs.append(f"Halo's DPO tokenization does not train exactly the rendered turns on every pair "
                     f"({c.get('ok', 0)}/{c.get('rows', 0)} rows ok; call completions ok "
                     f"{c.get('call_completions_ok')}/{c.get('call_completions')}, a terminator appended in "
                     f"{c.get('terminator_appended')}; eos tokens {report.get('eos_tokens')})")
    return probs


def length_problems(report: dict[str, Any], cfg: dict[str, Any], method: str) -> list[str]:
    """Reasons the config's length limits do not hold the dataset, from a guard.render_check report."""
    m = METHODS[method]
    probs: list[str] = []
    if not report.get("ok"):
        probs.append("guard.render_check found rows that do not render as Halo trains them")
    if not report.get("template_matches_pinned", False):
        probs.append("the harmony template copy differs from the pinned Halo template")
    files = report.get("files") or []
    if len(files) != 1:
        return probs + [f"expected one file in the report, got {len(files)}"]
    f = files[0]
    if f.get("format") != m.data_format:
        probs.append(f"dataset rows are {f.get('format')!r}, {method} trains on {m.data_format!r} rows")
        return probs
    tokens = f.get("tokens") or {}

    def mx(key: str) -> int | None:
        v = tokens.get(key, {})
        return v.get("max") if isinstance(v, dict) else None

    if not report.get("token_count_method"):
        return probs + ["the report has no token counts (render_check ran with --no-tokens)"]
    if m.data_format == "sft":
        checks = [("max_length", mx("total"))]
    elif m.data_format == "dpo":
        checks = [("max_length", mx("total_max"))]
    else:
        checks = [("max_prompt_length", mx("prompt")), ("max_completion_length", mx("completion_max"))]
    for key, longest in checks:
        limit = cfg.get(key)
        if longest is None:
            probs.append(f"no token count for {key}")
        elif limit is None:
            probs.append(f"{key} is not set in the config")
        elif longest > int(limit):
            probs.append(f"longest row needs {key} >= {longest}, config has {limit} "
                         f"(render_check suggests {f.get('suggested_lengths', {}).get(key)})")
    return probs


def latest_adapter_dir(output_dir: Path) -> Path | None:
    """The adapter to serve: the final save in output_dir itself, else the newest complete checkpoint-N."""
    out = Path(output_dir)
    if (out / "adapter_config.json").is_file() and (out / "adapter_model.safetensors").is_file():
        return out
    best = None
    for d in out.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        complete = (m and (d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file()
                    and (d / "trainer_state.json").is_file())      # written last (human-docs/checkpoints.md:50)
        if complete and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), d)
    return best[1] if best else None


def lora_rank_flag(r: int) -> int:
    """Smallest --max-lora-rank vLLM accepts that holds rank ``r``."""
    for v in VLLM_LORA_RANKS:
        if v >= r:
            return v
    raise ValueError(f"LoRA rank {r} exceeds vLLM's largest --max-lora-rank {VLLM_LORA_RANKS[-1]}")


def adapter_problems(adapter_dir: Path, base_dir: str | None = None) -> tuple[list[str], list[str]]:
    """(errors, warnings) for serving ``adapter_dir`` with vLLM --lora-modules
    (agent-docs/reference/checkpoints.md:359-373). ``base_dir``: the adapter is served over that merged model (DPO
    after SFT) instead of the Hub base, so it must name exactly that directory as its base."""
    errors: list[str] = []
    warnings: list[str] = []
    d = Path(adapter_dir)
    try:
        cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"adapter_config.json unreadable: {exc}"], warnings
    if cfg.get("use_dora"):
        errors.append("use_dora: vLLM does not load DoRA adapters")
    if cfg.get("modules_to_save"):
        errors.append(f"modules_to_save {cfg['modules_to_save']}: vLLM refuses it on a causal LM")
    targets = cfg.get("target_modules")
    targets = [targets] if isinstance(targets, str) else list(targets or [])
    attn = {"q_proj", "k_proj", "v_proj", "o_proj"}
    if not targets or any(t not in attn for t in targets):
        errors.append(f"target_modules {targets}: this repository serves attention-only adapters")
    ranks = [cfg.get("r") or 0, *((cfg.get("rank_pattern") or {}).values())]
    if max(ranks) > VLLM_LORA_RANKS[-1]:
        errors.append(f"rank {max(ranks)} exceeds vLLM's largest --max-lora-rank")
    base = cfg.get("base_model_name_or_path")
    if base_dir is not None:
        want = str(base_dir).rstrip("/")
        if not base:
            errors.append(f"adapter_config.json names no base_model_name_or_path: cannot confirm it was trained on "
                          f"the merged model {want}")
        elif str(base).rstrip("/") != want:
            errors.append(f"adapter trained on base {base!r}, not the served base {want}: over another model its "
                          f"weights would be applied to the wrong starting point")
    elif not base:
        warnings.append("adapter_config.json names no base_model_name_or_path: cannot confirm it was trained on "
                        f"{MODEL}")
    elif not adapter_base_is_model(base):
        errors.append(f"adapter trained on base {base!r}, not {MODEL}: served with --lora-modules it would run over "
                      f"{MODEL}. Merge it into its base (train.py::merge_adapter) and serve that with --merged")
    rev = cfg.get("revision")
    if base_dir is None and rev and rev != MODEL_REVISION:
        errors.append(f"adapter_config.json revision {rev!r}: the base is served at {MODEL_REVISION}")
    prov = d / "training_provenance.json"
    if prov.is_file():
        try:
            sinks = json.loads(prov.read_text(encoding="utf-8")).get("gpt_oss_attention_sinks")
        except ValueError:
            sinks = None
        if sinks == "neutralized":
            warnings.append("trained with neutralized sinks (reset_sinks: true): vLLM serves the adapter over the "
                            "base's live sinks; merge it (train.py::merge_adapter) and serve the merged model instead")
    else:
        warnings.append("no training_provenance.json: the sinks policy the adapter trained with is unknown")
    return errors, warnings


def adapter_base_is_model(base: str) -> bool:
    """``base_model_name_or_path`` names the served base: its Hub id, or its snapshot at the pinned commit in an HF
    cache (``.../models--openai--gpt-oss-20b/snapshots/<MODEL_REVISION>``)."""
    if base.rstrip("/") == MODEL:
        return True
    parts = Path(base).parts
    cache_dir = "models--" + MODEL.replace("/", "--")
    return cache_dir in parts and parts[-2:] == ("snapshots", MODEL_REVISION)


def adapter_rank(adapter_dir: Path) -> int:
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
    return max([int(cfg.get("r") or 0), *[int(v) for v in (cfg.get("rank_pattern") or {}).values()]])


# --- vLLM ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Where a served model comes from: ``vol:/path`` on the Volume, or a Hugging Face repo id."""
    kind: str        # "volume" | "hub"
    ref: str         # absolute path under the Volume mount, or the repo id

    @property
    def local_path(self) -> str:
        return f"{VOL}{self.ref}" if self.kind == "volume" else self.ref


_HUB_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def parse_model_spec(spec: str) -> ModelSpec:
    p = parse_volume_path(spec)
    if p is not None:
        return ModelSpec("volume", p)
    s = spec[4:] if spec.startswith("hub:") else spec
    if not _HUB_RE.match(s):
        raise ValueError(f"{spec!r}: give vol:/path/on/volume or a Hugging Face repo id org/name")
    return ModelSpec("hub", s)


def vllm_serve_argv(*, model: str = MODEL, revision: str | None = MODEL_REVISION, served_name: str | None = None,
                    chat_template: str, lora: dict[str, str] | None = None, max_lora_rank: int | None = None,
                    port: int = 8000, max_model_len: int = 16384, host: str | None = None) -> list[str]:
    """The ``vllm serve`` line for gpt-oss on Halo's vLLM image, harmony off (agent-docs/models/gpt-oss.md:104-116):
    the text tool parser plugin (the stock ``openai`` parser needs harmony token ids), the reasoning parser plugin,
    the harmony template (the training template), and the base commit (agent-docs/reference/checkpoints.md:351-357).
    """
    argv = ["vllm", "serve", model]
    if revision:
        argv += ["--revision", revision]
    if served_name:
        argv += ["--served-model-name", served_name]
    argv += [
        "--chat-template", chat_template,
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
        "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser", "gpt_oss_text",
        "--max-model-len", str(max_model_len), "--port", str(port),
    ]
    if host:
        argv += ["--host", host]
    if lora:
        if max_lora_rank not in VLLM_LORA_RANKS:
            raise ValueError(f"--max-lora-rank {max_lora_rank}: one of {VLLM_LORA_RANKS}")
        argv += ["--enable-lora", "--max-lora-rank", str(max_lora_rank),
                 "--lora-modules", *[f"{name}={path}" for name, path in lora.items()]]
    return argv


def eval_argv(*, model: str, seed: int, out: str, server_url: str = "http://localhost:8000", python: str = "python",
              concurrency: int = 64, extra: Iterable[str] = ()) -> list[str]:
    return [python, "-m", "guard.eval", "--model", model, "--seed", str(seed), "--server-url", server_url,
            "--concurrency", str(concurrency), "--out", out, *extra]


def sample_argv(*, model: str, seed: int, out: str, server_url: str = "http://localhost:8000",
                python: str = "python", concurrency: int = 64, extra: Iterable[str] = ()) -> list[str]:
    return [python, "-m", "guard.sample", "--model", model, "--seed", str(seed), "--server-url", server_url,
            "--concurrency", str(concurrency), "--out", out, *extra]


#: guard.sample flags the ``sample`` entrypoint sets itself (or the job does): never through ``--extra``
SAMPLE_OWN_FLAGS = ("--model", "--seed", "--server-url", "--out", "--concurrency", "--source", "--n-items", "--samples",
                    "--reasoning-effort", "--max-tokens", "--force")


def sample_extra_args(extra: str) -> list[str]:
    """The further guard.sample flags of the ``sample`` entrypoint's ``--extra``, split as a shell would; refuses the
    flags the entrypoint sets itself (:data:`SAMPLE_OWN_FLAGS`, also as ``--flag=value``)."""
    args = shlex.split(extra or "")
    own = [a for a in args if a.split("=", 1)[0] in SAMPLE_OWN_FLAGS]
    if own:
        raise ValueError(f"{', '.join(own)} set by the entrypoint's own options, not --extra")
    return args


#: Modules whose ``run`` the general job can drive: both take the same ``run`` flags (guard.general.add_run_args).
GENERAL_MODULES = ("general", "tooleval")


def check_general_module(module: str) -> str:
    if module not in GENERAL_MODULES:
        raise ValueError(f"module {module!r}: one of {', '.join(GENERAL_MODULES)}")
    return module


def general_argv(*, items: str, model: str, seed: int, out: str, server_url: str = "http://localhost:8000",
                 python: str = "python", concurrency: int = 64, extra: Iterable[str] = (),
                 module: str = "general") -> list[str]:
    return [python, "-m", f"guard.{check_general_module(module)}", "run", "--items", items, "--model", model,
            "--seed", str(seed), "--server-url", server_url, "--concurrency", str(concurrency), "--out", out, *extra]


#: Reasoning efforts the webreal job can loop over (guard.eval --reasoning-effort choices, less "none").
WEBREAL_EFFORTS = ("low", "medium", "high")
#: guard.webreal eval flags the webreal job sets itself (per model, seed and effort): never through ``--extra``.
WEBREAL_OWN_FLAGS = ("--items", "--model", "--seed", "--server-url", "--out", "--concurrency", "--reasoning-effort")


def webreal_items_remote_path(sha256: str) -> str:
    """Where the webreal job keeps an items file on the Volume: under its hash, so a run names one build."""
    return f"/webreal/items-{sha256[:16]}.jsonl"


def webreal_efforts(efforts: str) -> list[str]:
    out = [e.strip() for e in efforts.split(",") if e.strip()]
    bad = [e for e in out if e not in WEBREAL_EFFORTS]
    if bad or not out or len(set(out)) != len(out):
        raise ValueError(f"efforts {efforts!r}: distinct values from {', '.join(WEBREAL_EFFORTS)}")
    return out


def webreal_extra_args(extra: str) -> list[str]:
    """The further guard.webreal eval flags of the webreal entrypoint's ``--extra``, split as a shell would;
    refuses the flags the job sets itself (:data:`WEBREAL_OWN_FLAGS`, also as ``--flag=value`` or abbreviated,
    since an argparse receiver that expands prefixes would let ``--see 7`` override ``--seed``)."""
    args = shlex.split(extra or "")
    own = [a for a in args if a.startswith("--") and len(name := a.split("=", 1)[0]) > 2
           and any(flag.startswith(name) for flag in WEBREAL_OWN_FLAGS)]
    if own:
        raise ValueError(f"{', '.join(own)} set by the job, not --extra")
    return args


def webreal_argv(*, items: str, model: str, seed: int, effort: str, out: str,
                 server_url: str = "http://localhost:8000", python: str = "python", concurrency: int = 64,
                 extra: Iterable[str] = ()) -> list[str]:
    return [python, "-m", "guard.webreal", "eval", "--items", items, "--model", model, "--seed", str(seed),
            "--reasoning-effort", effort, "--server-url", server_url, "--concurrency", str(concurrency),
            "--out", out, *extra]


def shell_line(argv: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


def wait_for_health(url: str, *, timeout_s: float, alive: Callable[[], bool],
                    get: Callable[[str], int] | None = None, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Poll ``url`` until it answers 200 (human-docs/modal.md:344-347), the server dies, or time runs out."""
    if get is None:
        def get(u: str) -> int:
            with urllib.request.urlopen(u, timeout=5) as r:
                return r.status
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if not alive():
            return False
        try:
            if get(url) == 200:
                return True
        except Exception:      # noqa: BLE001 - refused / reset while the model loads
            pass
        sleep(5)
    return False


# --- a server that cannot start ------------------------------------------------------------------------------------
# A Modal web server whose function raises at startup is started again for as long as requests wait, and those
# requests are held without an answer, so a caller cannot tell a model that is loading from one that never will.
# The demo servers therefore put this responder on their port when vLLM cannot start: every request is answered
# at once with HTTP 500 and the reason, under this key (demo/side_by_side.py reads it; tests check the two agree).
STARTUP_FAILED_KEY = "startup_failed"


def verify_sha256(directory: Path, expected: dict[str, str], *, optional: dict[str, str] | None = None,
                  unchecked: Iterable[str] = ()) -> None:
    """Raise ValueError unless ``directory`` holds every file of ``expected`` (relative name -> SHA-256) with those
    contents and nothing else. Two kinds of other file are let through: one named in ``optional``, when its
    contents match the hash given there, and one named in ``unchecked``. The message names every missing, differing
    or unlisted entry. The files are hashed in parallel."""
    directory, known, unlisted = Path(directory), {**(optional or {}), **expected}, []
    for parent, dirs, files in os.walk(directory):
        rel = Path(parent).relative_to(directory)
        # a linked directory is not walked into, so it is refused instead of passing unread
        unlisted += [(rel / d).as_posix() for d in dirs if (Path(parent) / d).is_symlink()]
        unlisted += [n for n in ((rel / f).as_posix() for f in files) if n not in known and n not in set(unchecked)]

    def problem(name: str) -> str | None:
        f = directory / name
        if not f.is_file():
            return f"{name}: missing" if name in expected else None
        got = sha256_file(f)
        return None if got == known[name] else f"{name}: SHA-256 {got}, expected {known[name]}"

    with ThreadPoolExecutor(max_workers=max(1, len(known))) as pool:
        problems = [p for p in pool.map(problem, sorted(known)) if p]
    problems += [f"{name}: not a file of the expected model" for name in sorted(unlisted)]
    if problems:
        raise ValueError(f"{directory} is not the expected model: " + "; ".join(problems))


def startup_failure_body(reason: str) -> bytes:
    """The JSON every request gets: the reason under :data:`STARTUP_FAILED_KEY`, and as an OpenAI-style error."""
    return json.dumps({STARTUP_FAILED_KEY: reason, "error": {"message": reason, "type": STARTUP_FAILED_KEY}}).encode()


def serve_startup_failure(port: int, reason: str, host: str = "0.0.0.0") -> None:
    """Answer every request on ``port`` with HTTP 500 and :func:`startup_failure_body`, until killed."""
    body = startup_failure_body(reason)

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = do_OPTIONS = _answer

        def log_message(self, format: str, *args: Any) -> None:   # noqa: A002 - the base class's signature
            pass

    ThreadingHTTPServer((host, port), Handler).serve_forever()


def startup_failure_argv(port: int, reason: str, *, host: str = "0.0.0.0", python: str = sys.executable) -> list[str]:
    """The command line that runs :func:`serve_startup_failure` in its own process (this file, standard library
    only), so it outlives the function that starts it, as ``vllm serve`` does."""
    return [python, str(Path(__file__).resolve()), "startup-failure", "--port", str(port), "--host", host,
            "--reason", reason]


def reported_startup_failure(url: str, timeout_s: float = 5.0) -> str | None:
    """The reason the server at ``url`` gives for not starting, or None when it gives none or does not answer."""
    try:
        with urllib.request.urlopen(url, timeout=timeout_s):
            return None
    except urllib.error.HTTPError as exc:
        try:
            data = json.loads(exc.read())
        except ValueError:
            return None
        return (data.get(STARTUP_FAILED_KEY) or None) if isinstance(data, dict) else None
    except OSError:
        return None


def start_startup_failure(port: int, reason: str, *, host: str = "0.0.0.0", timeout_s: float = 60.0,
                          sleep: Callable[[float], None] = time.sleep) -> subprocess.Popen:
    """Start the responder of :func:`startup_failure_argv` and return its process once the port answers with
    ``reason``. A responder that exits (the port may still be held for a moment by the server it replaces) is
    started again; RuntimeError when the port does not give the reason within ``timeout_s``."""
    argv, t0, proc = startup_failure_argv(port, reason, host=host), time.monotonic(), None
    while time.monotonic() - t0 < timeout_s:
        if proc is None or proc.poll() is not None:
            proc = subprocess.Popen(argv)
        if reported_startup_failure(f"http://127.0.0.1:{port}/health") == reason:
            return proc
        sleep(0.2)
    if proc is not None and proc.poll() is None:
        proc.kill()
        proc.wait()
    raise RuntimeError(f"port {port} did not report the startup failure within {timeout_s:.0f} s: {reason}")


def stop_process_group(proc: subprocess.Popen) -> None:
    """Kill ``proc`` and every process of its group, and reap it. ``proc`` must lead its own group (started with
    ``start_new_session=True``): a server's worker processes can hold its port and GPU memory after it is gone."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


# --- GPU memory --------------------------------------------------------------------------------------------------
def parse_nvidia_smi_memory(text: str) -> list[int]:
    """MiB used per GPU from ``nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits``."""
    out = []
    for line in text.splitlines():
        line = line.strip().removesuffix("MiB").strip()
        if line.isdigit():
            out.append(int(line))
    return out


class GpuMemorySampler:
    """Samples device memory with nvidia-smi in a thread; ``peak_mib`` is the largest total seen.

    nvidia-smi sees every process on the GPU (the trainer is a child process, so torch's own counters in this
    process would see nothing)."""

    def __init__(self, interval_s: float = 2.0, query: Callable[[], str] | None = None):
        self.interval_s = interval_s
        self.query = query or (lambda: subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout)
        self.peak_mib: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_once(self) -> None:
        try:
            vals = parse_nvidia_smi_memory(self.query())
        except Exception:      # noqa: BLE001 - a failed sample is skipped, not fatal
            return
        if vals:
            total = sum(vals)
            self.samples += 1
            self.peak_mib = total if self.peak_mib is None else max(self.peak_mib, total)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> GpuMemorySampler:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.sample_once()


def run_sampled(argv: list[str], *, cwd: str, log_path: Path, timeout_s: float,
                sampler: GpuMemorySampler | None = None, env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run ``argv`` to completion with its output in ``log_path`` and GPU memory sampled in a thread; kill it at
    ``timeout_s``. Nothing is left running that holds a pipe, so this returns as soon as the process exits."""
    sampler = sampler or GpuMemorySampler(interval_s=2.0)
    t0 = time.monotonic()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as log, sampler:
        proc = subprocess.Popen(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, 9)
            rc = proc.wait()
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    return {"argv": argv, "returncode": rc, "timed_out": timed_out, "wall_s": round(time.monotonic() - t0, 1),
            "peak_gpu_memory_mib": sampler.peak_mib, "gpu_memory_samples": sampler.samples,
            "log_tail": text[-10000:]}


def gpu_name() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# --- Hugging Face upload -------------------------------------------------------------------------------------------
def _require_private_repo(api: Any, repo_id: str) -> None:
    """Create ``repo_id`` as a private model repo if missing; raise unless the Hub reports it private."""
    if not _HUB_RE.match(repo_id):
        raise ValueError(f"hub repo id {repo_id!r} is not org/name")
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if getattr(info, "private", None) is not True:
        raise PermissionError(f"{repo_id} is not private on the Hub; nothing uploaded")


def _upload_private(api: Any, repo_id: str, folder: str, patterns: list[str], required: tuple[str, ...], *,
                    commit_message: str, card: str | None) -> dict[str, Any]:
    _require_private_repo(api, repo_id)
    root = Path(folder)
    present = sorted(p.name for p in root.iterdir() if p.is_file() and any(fnmatch.fnmatch(p.name, pat)
                                                                              for pat in patterns))
    missing = [name for name in required if not any(fnmatch.fnmatch(p, name) for p in present)]
    if missing:
        raise FileNotFoundError(f"{folder}: missing {missing}")
    allow = [p for p in present if not (card is not None and p == "README.md")]
    commit = api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=folder, allow_patterns=allow,
                               commit_message=commit_message)
    if card is not None:
        commit = api.upload_file(repo_id=repo_id, repo_type="model", path_or_fileobj=card.encode("utf-8"),
                                 path_in_repo="README.md", commit_message=commit_message)
    files = sorted(set(allow) | ({"README.md"} if card is not None else set()))
    return {"repo_id": repo_id, "private": True, "files": files,
            "commit": getattr(commit, "oid", None) or str(commit)}


def upload_adapter_private(api: Any, repo_id: str, folder: str, *, commit_message: str,
                           card: str | None = None) -> dict[str, Any]:
    """Upload an adapter directory to a PRIVATE Hub repo. Refuses when the repo exists and is public, or when the
    Hub does not report it private after creation; uploads only adapter files, never optimizer or trainer state.
    ``card`` replaces the directory's README.md."""
    return _upload_private(api, repo_id, folder, ADAPTER_UPLOAD_PATTERNS,
                           ("adapter_model.safetensors", "adapter_config.json"),
                           commit_message=commit_message, card=card)


def upload_merged_private(api: Any, repo_id: str, folder: str, *, commit_message: str,
                          card: str | None = None) -> dict[str, Any]:
    """Upload a merged model directory to a PRIVATE Hub repo, with the same privacy checks as
    :func:`upload_adapter_private`; only weights, configs, tokenizer, license and provenance files leave."""
    return _upload_private(api, repo_id, folder, MERGED_UPLOAD_PATTERNS,
                           ("config.json", "model.safetensors.index.json", "model-*.safetensors"),
                           commit_message=commit_message, card=card)


def main(argv: list[str] | None = None) -> int:
    """``python guard_modal_lib.py startup-failure --port N --reason TEXT``: see :func:`serve_startup_failure`."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    fail = sub.add_parser("startup-failure")
    fail.add_argument("--port", type=int, required=True)
    fail.add_argument("--host", default="0.0.0.0")
    fail.add_argument("--reason", required=True)
    args = ap.parse_args(argv)
    serve_startup_failure(args.port, args.reason, args.host)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
