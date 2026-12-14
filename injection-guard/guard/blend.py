"""Exact weight blend of two LoRA adapters trained on the same base, written as one PEFT adapter.

    python -m guard.blend make --a ADAPTER_DIR --b ADAPTER_DIR --t 0.5 [--t 0.65 ...] --out-root DIR [--force]
    python -m guard.blend compare --a ADAPTER_DIR --b ADAPTER_DIR [--t 0.5 ...] [--json report.json]
    python -m guard.blend verify --a ADAPTER_DIR --b ADAPTER_DIR --blend BLEND_DIR [--t 0.5]
    python -m guard.blend scale --adapter ADAPTER_DIR --s 0.5 [--s 1.0 ...] --base MERGED_DIR --out-root DIR [--force]
    python -m guard.blend sum --term 1.0=ADAPTER_DIR --term 0.5=ADAPTER_DIR [...] --base MERGED_DIR --out DIR [--force]

A LoRA adapter adds ``delta = scale * B @ A`` to each adapted weight (``scale`` is ``lora_alpha / r``, or
``lora_alpha / sqrt(r)`` with rsLoRA). For two adapters ``a`` and ``b`` over the same base and the same modules,
the blend with weight ``t`` on ``b`` is the model whose delta is ``(1 - t) * delta_a + t * delta_b`` on every
module. That sum has up to twice the rank, so it is written without loss as one adapter of rank ``r_a + r_b``::

    A = [A_a; A_b]   (rows stacked)        B = [(1 - t) * B_a, t * B_b]   (columns side by side)

with ``lora_alpha`` raised so that the scale PEFT and vLLM compute from the new rank is the scale both inputs
had (two rank-32, alpha-64 adapters give rank 64, alpha 128, scale 2). No base model is loaded and nothing is
merged, so several ratios cost one small file each and can be served side by side as LoRA modules.

``make`` refuses inputs it cannot blend exactly: a different base model, revision, target modules, tensor names,
shapes or dtype; different scale settings (``use_rslora``, the per-module scale after ``rank_pattern`` and
``alpha_pattern``); DoRA, LoRA bias, ``modules_to_save`` and the other PEFT features that are more than
``B @ A``; non-finite weights; tokenizer or template files that differ between the two directories or do not
parse. After writing, it reads the new files back and recomputes every module in float64: the run fails unless
each module's delta equals the interpolation of the two inputs. It also checks the settings vLLM's LoRA loader
refuses. Tensors are read and written with numpy alone (the safetensors layout is a JSON header and raw
little-endian data), so the tool runs wherever the rest of this package does.

Each blend directory holds ``adapter_config.json``, ``adapter_model.safetensors`` (float32; float16 and
bfloat16 inputs widen without loss, which keeps the weighted ``B`` closer to the exact product), the tokenizer
and template files the inputs carry, and ``blend_provenance.json``: the input paths as they were given on the
command line, the SHA-256 of the input and output files, ``t``, the measured error of the file, and the error
left once a server has cast the tensors to bfloat16 (vLLM loads adapters in the model's dtype, so a served
blend equals the interpolation to that precision only). The folder is named after ``t``: two decimals, or every
digit of ``t`` when it has more. ``manifest.json`` in the output root lists every blend there with the SHA-256
of each file; it is rewritten after each blend, and ``make`` refuses an output root that holds a blend folder
whose record it cannot read.

``compare`` reports how alike the two adapters' deltas are: the cosine and the Frobenius norms per module, per
target module type and over all modules, and for each ``--t`` the norm of the blend. ``verify`` repeats the
check ``make`` runs, on an existing blend directory.

``scale`` writes an adapter's change at weight ``s`` for use over another base: the same ``A``, ``B`` multiplied by
``s``, the same rank and ``lora_alpha`` (so the delta is ``s * scale * B @ A`` on every module), and
``base_model_name_or_path`` set to ``--base``, the directory the result is served over or merged into. Over a base
that is itself ``W0 + delta_1`` the model is ``W0 + delta_1 + s * delta``: weights add, so this is exact arithmetic
whatever base the adapter was trained on (the provenance keeps that base by name). What it does not carry over is
the training: the adapter was fitted on its own base, and its effect on another is for an evaluation to measure.
Each directory (``s0.50``, ...) holds the adapter, the carried tokenizer files and ``scale_provenance.json`` with
the input's hashes, both bases, ``s`` and the measured error; the files are read back and every module recomputed
in float64 before the directory is put in place.

``sum`` writes ``w_1 * delta_1 + w_2 * delta_2 + ...`` as one adapter of rank ``r_1 + r_2 + ...`` over ``--base``
(``A`` stacked, each ``B`` multiplied by its weight, ``lora_alpha`` raised to keep the scale), for adapters of the
same modules and scale whose bases may differ: a blend over the merged SFT model plus, at weight ``s``, an adapter
trained on a model merged from it. Served over that base it is the same model as ``scale`` gives over the merged
blend. Merged, it is not: a bfloat16 merge rounds once here and twice there, and the second rounding starts from
weights already on the bfloat16 grid, where a change smaller than half a step is rounded away. ``sum`` is the form
to merge, ``scale`` the form to serve beside the merged blend. The directory holds ``sum_provenance.json``.

Exit status 0 on success, 1 when a check fails, 2 on inputs the tool refuses.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

WEIGHTS_NAME = "adapter_model.safetensors"
CONFIG_NAME = "adapter_config.json"
PROVENANCE_NAME = "blend_provenance.json"
SCALE_PROVENANCE_NAME = "scale_provenance.json"
SUM_PROVENANCE_NAME = "sum_provenance.json"
MANIFEST_NAME = "manifest.json"

#: Files copied from the input directories when they hold them. The two inputs must agree byte for byte.
CARRIED_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model", "training_provenance.json")

#: adapter_config.json fields that must be equal in both inputs (compared after normalisation).
SAME_FIELDS = ("peft_type", "task_type", "base_model_name_or_path", "revision", "target_modules", "use_rslora",
               "use_dora", "fan_in_fan_out", "bias", "modules_to_save", "lora_bias", "layer_replication",
               "layers_to_transform", "layers_pattern", "exclude_modules", "target_parameters",
               "trainable_token_indices", "alora_invocation_tokens", "use_qalora", "use_bdlora",
               "init_lora_weights")

#: Features under which an adapter's effect is not ``scale * B @ A`` alone: field -> the values that are fine.
PLAIN_LORA = {"use_dora": (False, None), "lora_bias": (False, None), "modules_to_save": (None, []),
              "bias": ("none", None), "layer_replication": (None, []), "alora_invocation_tokens": (None, []),
              "use_qalora": (False, None), "use_bdlora": (False, None, {}), "target_parameters": (None, []),
              "trainable_token_indices": (None, [], {})}

#: ``init_lora_weights`` strings that only set starting weights; the others change the base at load time.
PLAIN_INITS = ("gaussian", "eva", "orthogonal", "mica", "lora_ga")

#: vLLM's --max-lora-rank choices, and the attention modules this repository serves adapters on.
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
SERVED_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")

#: Largest error of a written blend against the exact interpolation, relative to the size of its two terms.
TOLERANCE = 1e-6

_KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<side>[AB])\.weight$")
_PEFT_PREFIX = "base_model.model."
_DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2"}
_MAX_HEADER = 100_000_000


class BlendError(ValueError):
    """Inputs the tool refuses."""


class CheckFailed(BlendError):
    """A blend that is not the interpolation of its inputs, is not the recorded file, or would not be served."""


# --------------------------------------------------------------------------- safetensors, numpy only
def _is_sizes(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in value)


def read_safetensors(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, str]]:
    """``(tensors, dtypes, metadata)`` of a safetensors file. Float tensors come back in their stored precision,
    bfloat16 as the equal float32 values; ``dtypes`` keeps each tensor's stored dtype code."""
    p = Path(path)
    blob = p.read_bytes()
    if len(blob) < 8:
        raise BlendError(f"{p}: not a safetensors file (shorter than its length prefix)")
    (n,) = struct.unpack("<Q", blob[:8])
    if n > _MAX_HEADER or 8 + n > len(blob):
        raise BlendError(f"{p}: not a safetensors file (header length {n} does not fit the file)")
    try:
        header = json.loads(blob[8:8 + n].decode("utf-8"))
    except ValueError as exc:
        raise BlendError(f"{p}: safetensors header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise BlendError(f"{p}: safetensors header is not an object")
    metadata = header.pop("__metadata__", None) or {}
    data = memoryview(blob)[8 + n:]
    tensors: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    spans = []
    for name, info in header.items():
        if not isinstance(info, dict):
            raise BlendError(f"{p}: tensor {name} has a header entry that is not an object")
        code, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if code not in _DTYPES:
            raise BlendError(f"{p}: tensor {name} has dtype {code}; this tool reads {sorted(_DTYPES)}")
        if not (_is_sizes(shape) and _is_sizes(offsets) and len(offsets) == 2):
            raise BlendError(f"{p}: tensor {name} has shape {shape!r} and data_offsets {offsets!r}; both must be "
                             "lists of whole numbers, the offsets a start and an end")
        start, end = offsets
        count = math.prod(shape)
        if not 0 <= start <= end <= len(data) or end - start != count * np.dtype(_DTYPES[code]).itemsize:
            raise BlendError(f"{p}: tensor {name} has offsets {start}-{end} that do not fit shape {shape} {code}")
        raw = np.frombuffer(data[start:end], dtype=_DTYPES[code])
        if code == "BF16":      # a bfloat16 is the top half of the float32 with the same value
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        tensors[name] = raw.reshape(shape)
        dtypes[name] = code
        spans.append((start, end))
    spans.sort()
    edges = [0, *[e for _, e in spans]]
    if any(s != prev for (s, _), prev in zip(spans, edges, strict=False)) or edges[-1] != len(data):
        raise BlendError(f"{p}: tensor data has gaps, overlaps or trailing bytes")
    return tensors, dtypes, {str(k): str(v) for k, v in metadata.items()}


def write_safetensors(path: str | Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    """Write float32 or float64 arrays as a safetensors file (tensors in name order, header padded to 8 bytes)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    codes = {np.dtype("<f4"): "F32", np.dtype("<f8"): "F64"}
    chunks = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype not in codes:
            raise BlendError(f"tensor {name}: dtype {arr.dtype} is not written by this tool")
        raw = arr.tobytes()
        header[name] = {"dtype": codes[arr.dtype], "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        chunks.append(raw)
    head = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(head)))
        fh.write(head)
        for raw in chunks:
            fh.write(raw)


def as_bfloat16(arr: np.ndarray) -> np.ndarray:
    """``arr`` rounded to the nearest bfloat16 (ties to even), returned as the equal float32 values."""
    bits = np.ascontiguousarray(arr, dtype="<f4").view("<u4").astype(np.uint64)
    kept = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return kept.astype("<u4").view("<f4")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- adapters
@dataclass(frozen=True)
class Module:
    """One adapted weight: ``delta = scale * B @ A``."""
    a: np.ndarray        # (rank, in)
    b: np.ndarray        # (out, rank)
    rank: int            # the rank adapter_config.json gives this module
    scale: float

    def delta(self) -> np.ndarray:
        return self.scale * (self.b.astype(np.float64) @ self.a.astype(np.float64))

    def delta_as_bfloat16(self) -> np.ndarray:
        """The delta a bfloat16 server applies: vLLM casts ``A`` and ``B`` to the model's dtype when it loads
        an adapter, then multiplies ``B`` by the scale in that dtype."""
        b = as_bfloat16(np.float32(self.scale) * as_bfloat16(self.b))
        return b.astype(np.float64) @ as_bfloat16(self.a).astype(np.float64)


@dataclass(frozen=True)
class Adapter:
    path: Path
    config: dict[str, Any]
    modules: dict[str, Module]      # keyed by the tensor name up to ``.lora_A.weight``
    dtype: str                      # the one stored dtype code of every tensor


def pattern_value(pattern: dict[str, Any] | None, module: str) -> Any:
    """The ``rank_pattern`` / ``alpha_pattern`` entry PEFT applies to ``module``: the first key that is the
    module's name or a suffix of it starting at a dot (keys are regular expressions), else None."""
    for key, value in (pattern or {}).items():
        if re.match(rf"(.*\.)?({key})$", module):
            return value
    return None


def module_rank_and_scale(config: dict[str, Any], module: str) -> tuple[int, float]:
    """``(r, scale)`` PEFT uses for ``module`` (its name without the ``base_model.model.`` prefix)."""
    rank = pattern_value(config.get("rank_pattern"), module)
    rank = config.get("r") if rank is None else rank
    alpha = pattern_value(config.get("alpha_pattern"), module)
    alpha = config.get("lora_alpha") if alpha is None else alpha
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise BlendError(f"module {module}: rank {rank!r} in adapter_config.json is not a positive integer")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise BlendError(f"module {module}: lora_alpha {alpha!r} in adapter_config.json is not a number")
    return rank, (alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank)


def _normal(field: str, value: Any) -> Any:
    """A config value in the form two adapters are compared in."""
    if field == "target_modules":
        return sorted([value] if isinstance(value, str) else (value or []))
    if field == "base_model_name_or_path" and isinstance(value, str):
        return value.rstrip("/")
    if field == "init_lora_weights" and isinstance(value, str):
        return value.lower()
    return value


def load_adapter(adapter_dir: str | Path) -> Adapter:
    """Read a PEFT LoRA adapter directory; refuse one whose effect is not ``scale * B @ A`` on plain modules."""
    d = Path(adapter_dir)
    try:
        config = json.loads((d / CONFIG_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BlendError(f"{d / CONFIG_NAME}: unreadable: {exc}") from exc
    if not (d / WEIGHTS_NAME).is_file():
        raise BlendError(f"{d}: no {WEIGHTS_NAME}")
    if str(config.get("peft_type", "")).upper() != "LORA":
        raise BlendError(f"{d}: peft_type {config.get('peft_type')!r} is not LORA")
    for field, fine in PLAIN_LORA.items():
        if config.get(field) not in fine:
            raise BlendError(f"{d}: {field} is {config.get(field)!r}: the adapter is more than B @ A per module, "
                             "so its blend is not a LoRA adapter")
    init = config.get("init_lora_weights", True)
    if isinstance(init, str) and init.lower() not in PLAIN_INITS:
        raise BlendError(f"{d}: init_lora_weights {init!r} changes the base weights when the adapter loads")
    tensors, dtypes, _ = read_safetensors(d / WEIGHTS_NAME)
    if not tensors:
        raise BlendError(f"{d}: {WEIGHTS_NAME} holds no tensors")
    if len(set(dtypes.values())) != 1:
        raise BlendError(f"{d}: tensors of mixed dtypes {sorted(set(dtypes.values()))}")
    sides: dict[str, dict[str, np.ndarray]] = {}
    for name, arr in tensors.items():
        m = _KEY.match(name)
        if not m:
            raise BlendError(f"{d}: tensor {name} is not a lora_A or lora_B weight")
        if arr.ndim != 2:
            raise BlendError(f"{d}: tensor {name} has shape {list(arr.shape)}; only linear modules are blended")
        if not np.isfinite(arr).all():
            raise BlendError(f"{d}: tensor {name} holds non-finite values")
        sides.setdefault(m["module"], {})[m["side"]] = arr
    modules = {}
    for key, pair in sorted(sides.items()):
        if set(pair) != {"A", "B"}:
            raise BlendError(f"{d}: module {key} has lora_{next(iter(pair))} without its other half")
        rank, scale = module_rank_and_scale(config, key.removeprefix(_PEFT_PREFIX))
        if pair["A"].shape[0] != rank or pair["B"].shape[1] != rank:
            raise BlendError(f"{d}: module {key} has lora_A {list(pair['A'].shape)} and lora_B "
                             f"{list(pair['B'].shape)}, adapter_config.json gives it rank {rank}")
        modules[key] = Module(pair["A"], pair["B"], rank, scale)
    return Adapter(d, config, modules, next(iter(dtypes.values())))


def pair_problems(a: Adapter, b: Adapter) -> list[str]:
    """Why adapters ``a`` and ``b`` cannot be blended exactly (empty when they can)."""
    probs = []
    for field in SAME_FIELDS:
        va, vb = _normal(field, a.config.get(field)), _normal(field, b.config.get(field))
        if va != vb:
            probs.append(f"{field} differs: {va!r} and {vb!r}")
    if not a.config.get("base_model_name_or_path"):
        probs.append("adapter_config.json names no base_model_name_or_path: cannot confirm both adapters were "
                     "trained on the same base")
    if a.dtype != b.dtype:
        probs.append(f"dtype differs: {a.dtype} and {b.dtype}")
    only_a, only_b = sorted(set(a.modules) - set(b.modules)), sorted(set(b.modules) - set(a.modules))
    if only_a or only_b:
        probs.append(f"adapted modules differ: {len(only_a)} only in the first (such as {only_a[:2]}), "
                     f"{len(only_b)} only in the second (such as {only_b[:2]})")
    for key in sorted(set(a.modules) & set(b.modules)):
        ma, mb = a.modules[key], b.modules[key]
        if ma.a.shape != mb.a.shape or ma.b.shape != mb.b.shape:
            probs.append(f"module {key}: shapes differ: A {list(ma.a.shape)} B {list(ma.b.shape)} and "
                         f"A {list(mb.a.shape)} B {list(mb.b.shape)}")
        elif ma.scale != mb.scale:
            probs.append(f"module {key}: scale differs: {ma.scale} and {mb.scale}")
    return probs


def carried_files(a: Path, b: Path) -> list[str]:
    """Names of the tokenizer, template and provenance files to copy; refuses any that the two directories do not
    hold identically or, for JSON, that does not parse."""
    names = []
    for name in CARRIED_FILES:
        fa, fb = a / name, b / name
        if not fa.is_file() and not fb.is_file():
            continue
        if not (fa.is_file() and fb.is_file()):
            raise BlendError(f"{name} is in {a if fa.is_file() else b} but not in {b if fa.is_file() else a}")
        ha, hb = sha256_file(fa), sha256_file(fb)
        if ha != hb:
            raise BlendError(f"{name} differs between the inputs (SHA-256 {ha[:12]} in {a}, {hb[:12]} in {b}): "
                             "adapters over one base carry the same file, so one copy is damaged or foreign")
        if name.endswith(".json"):
            try:
                json.loads(fa.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise BlendError(f"{fa}: does not parse as JSON ({exc}); not copied") from exc
        names.append(name)
    return names


def check_t(t: float) -> float:
    if not (isinstance(t, (int, float)) and math.isfinite(t) and 0.0 <= t <= 1.0):
        raise BlendError(f"t = {t!r}: the weight on the second adapter must lie in [0, 1]")
    return float(t)


def blend_name(t: float) -> str:
    """The folder name of the blend with weight ``t``: two decimals (``t0.65``), or every digit of ``t`` when
    two would name another weight (``t0.125``), so the name never misstates the blend."""
    short = f"{t:.2f}"
    return f"t{short if float(short) == float(t) else repr(float(t))}"


def blended_alpha(config: dict[str, Any], rank_in: int, scale: float, rank_out: int) -> int | float:
    """``lora_alpha`` under which rank ``rank_out`` keeps ``scale``; an int whenever the value is whole."""
    if config.get("use_rslora"):
        alpha = Fraction(scale * math.sqrt(rank_out))
    else:
        alpha = Fraction(scale) * rank_out
        top = config.get("lora_alpha")
        if isinstance(top, int) and top / rank_in == scale:
            alpha = Fraction(top * rank_out, rank_in)      # exact where alpha / r has no exact float
    return int(alpha) if alpha.denominator == 1 else float(alpha)


def blend_tensors(a: Adapter, b: Adapter, t: float) -> tuple[dict[str, np.ndarray], int, float]:
    """``(tensors, rank, scale)`` of the blend: per module ``A = [A_a; A_b]``, ``B = [(1 - t) B_a, t B_b]``."""
    probs = pair_problems(a, b)
    if probs:
        raise BlendError("the two adapters cannot be blended exactly:\n  " + "\n  ".join(probs))
    t = check_t(t)
    ranks = {ma.rank + b.modules[k].rank for k, ma in a.modules.items()}
    scales = {m.scale for m in a.modules.values()}
    if len(ranks) != 1 or len(scales) != 1:
        raise BlendError(f"modules have different ranks or scales (blended ranks {sorted(ranks)}, scales "
                         f"{sorted(scales)}): the blend is written with one r and one lora_alpha")
    out_dtype = np.dtype("<f8") if a.dtype == "F64" else np.dtype("<f4")
    tensors = {}
    for key, ma in a.modules.items():
        mb = b.modules[key]
        tensors[f"{key}.lora_A.weight"] = np.concatenate([ma.a, mb.a], axis=0).astype(out_dtype)
        weighted = np.concatenate([(1.0 - t) * ma.b.astype(np.float64), t * mb.b.astype(np.float64)], axis=1)
        tensors[f"{key}.lora_B.weight"] = weighted.astype(out_dtype)
    return tensors, ranks.pop(), scales.pop()


def iter_deltas(a: Adapter, b: Adapter) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """``(module, delta_a, delta_b)`` in float64, for the modules both adapters hold."""
    for key in sorted(set(a.modules) & set(b.modules)):
        yield key, a.modules[key].delta(), b.modules[key].delta()


def check_blend(a: Adapter, b: Adapter, blend: Adapter, t: float, tolerance: float = TOLERANCE) -> dict[str, Any]:
    """Recompute every module in float64 and compare the blend's delta with ``(1 - t) delta_a + t delta_b``.

    ``error`` of a module is the Frobenius norm of the difference over ``(1 - t) |delta_a| + t |delta_b|`` (the
    size of the two terms, so the figure stays meaningful when they cancel). Raises when the module sets differ
    or any module exceeds ``tolerance``. ``worst_as_bfloat16`` is the same figure for the delta a bfloat16
    server forms from the blend (:meth:`Module.delta_as_bfloat16`); it is reported, not held to ``tolerance``.
    """
    t = check_t(t)
    if set(blend.modules) != set(a.modules) or set(blend.modules) != set(b.modules):
        raise CheckFailed(f"{blend.path}: its modules are not the modules of the two inputs")
    worst = {"module": None, "error": 0.0, "max_abs_difference": 0.0}
    served = {"module": None, "error": 0.0}
    failed = []
    for key, da, db in iter_deltas(a, b):
        want = (1.0 - t) * da + t * db
        got = blend.modules[key].delta()
        if got.shape != want.shape:
            raise CheckFailed(f"{blend.path}: module {key} has delta shape {list(got.shape)}, inputs {list(want.shape)}")
        size = (1.0 - t) * float(np.linalg.norm(da)) + t * float(np.linalg.norm(db))
        diff = float(np.linalg.norm(got - want))
        error = diff / size if size > 0 else diff
        if error > worst["error"] or worst["module"] is None:
            worst = {"module": key, "error": error, "max_abs_difference": float(np.abs(got - want).max())}
        if error > tolerance:
            failed.append(key)
        cast = float(np.linalg.norm(blend.modules[key].delta_as_bfloat16() - want))
        cast = cast / size if size > 0 else cast
        if cast > served["error"] or served["module"] is None:
            served = {"module": key, "error": cast}
    report = {"t": t, "modules": len(blend.modules), "tolerance": tolerance, "worst": worst,
              "modules_over_tolerance": len(failed), "worst_as_bfloat16": served}
    if failed:
        raise CheckFailed(f"{blend.path}: {len(failed)} of {len(blend.modules)} modules differ from the interpolation "
                         f"at t={t} by more than {tolerance} (worst {worst['module']}: {worst['error']:.3g})")
    return report


def serving_problems(adapter_dir: str | Path, max_lora_rank: int = 64) -> list[str]:
    """Why vLLM's LoRA loader would refuse the adapter directory, or this repository would not serve it.

    Mirrors the loader's own rules: the required fields ``r``, ``lora_alpha`` and ``target_modules``; no rank
    above ``--max-lora-rank``; ``bias`` none; no DoRA, LoRA bias, ``modules_to_save`` or the other PEFT variants
    it rejects; every tensor a ``lora_A`` / ``lora_B`` weight of a module the model adapts (here the four
    attention projections).
    """
    d = Path(adapter_dir)
    try:
        cfg = json.loads((d / CONFIG_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{CONFIG_NAME} unreadable: {exc}"]
    probs = [f"{CONFIG_NAME} lacks {k}" for k in ("r", "lora_alpha", "target_modules") if k not in cfg]
    if max_lora_rank not in VLLM_LORA_RANKS:
        probs.append(f"--max-lora-rank {max_lora_rank} is not one of {VLLM_LORA_RANKS}")
    ranks = [cfg.get("r"), *(cfg.get("rank_pattern") or {}).values()]
    if any(isinstance(r, bool) or not isinstance(r, int) or r <= 0 for r in ranks):
        probs.append(f"ranks {ranks} are not all positive integers")
    elif max(ranks) > max_lora_rank:
        probs.append(f"LoRA rank {max(ranks)} is greater than max_lora_rank {max_lora_rank}")
    if cfg.get("bias", "none") != "none":
        probs.append("adapter bias is not supported")
    for field, fine in PLAIN_LORA.items():
        if field not in ("bias", "target_parameters", "trainable_token_indices") and cfg.get(field) not in fine:
            probs.append(f"{field} {cfg.get(field)!r} is not supported")
    init = cfg.get("init_lora_weights", True)
    if isinstance(init, str) and init.lower() not in PLAIN_INITS:
        probs.append(f"init_lora_weights {init!r} is not supported")
    targets = cfg.get("target_modules")
    targets = [targets] if isinstance(targets, str) else list(targets or [])
    if not targets or any(x not in SERVED_TARGETS for x in targets):
        probs.append(f"target_modules {targets}: this repository serves attention-only adapters")
    try:
        tensors, _, _ = read_safetensors(d / WEIGHTS_NAME)
    except (OSError, BlendError) as exc:
        return [*probs, f"{WEIGHTS_NAME} unreadable: {exc}"]
    for name in tensors:
        m = _KEY.match(name)
        if not m:
            probs.append(f"{name} is unsupported LoRA weight")
        elif m["module"].rsplit(".", 1)[-1] not in SERVED_TARGETS:
            probs.append(f"{name}: module is not one of {SERVED_TARGETS}")
    return probs


def _file_record(path: Path) -> dict[str, Any]:
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def _input_record(adapter: Adapter) -> dict[str, Any]:
    return {"path": str(adapter.path),
            "files": {n: _file_record(adapter.path / n) for n in (CONFIG_NAME, WEIGHTS_NAME)},
            "dtype": adapter.dtype, "modules": len(adapter.modules),
            "r": adapter.config.get("r"), "lora_alpha": adapter.config.get("lora_alpha"),
            "base_model_name_or_path": adapter.config.get("base_model_name_or_path")}


def make_blend(a: Adapter, b: Adapter, t: float, out_dir: str | Path, *, force: bool = False,
               max_lora_rank: int = 64) -> dict[str, Any]:
    """Write the blend of ``a`` and ``b`` with weight ``t`` on ``b`` into ``out_dir`` and return its provenance.

    The directory is built beside its final place and renamed only after the files were read back and passed
    :func:`check_blend` and :func:`serving_problems`, so a failed run leaves no blend behind.
    """
    out = Path(out_dir)
    if out.exists() and not force:
        raise BlendError(f"{out} exists (pass --force to replace it)")
    tensors, rank, scale = blend_tensors(a, b, t)
    names = carried_files(a.path, b.path)
    rank_in = next(iter(a.modules.values())).rank
    config = dict(a.config)
    config.update({"r": rank, "lora_alpha": blended_alpha(a.config, rank_in, scale, rank), "rank_pattern": {},
                   "alpha_pattern": {}, "inference_mode": True})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.partial-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        write_safetensors(tmp / WEIGHTS_NAME, tensors, {"format": "pt"})
        (tmp / CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in names:
            shutil.copyfile(a.path / name, tmp / name)
        written = load_adapter(tmp)
        check = check_blend(a, b, written, t)
        serving = serving_problems(tmp, max_lora_rank)
        if serving:
            raise CheckFailed(f"the blend would not be served with --max-lora-rank {max_lora_rank}: "
                             + "; ".join(serving))
        provenance = {
            "tool": "guard.blend", "t": float(t), "weights": {"a": 1.0 - float(t), "b": float(t)},
            "formula": "delta = (1 - t) * delta_a + t * delta_b; A = [A_a; A_b], B = [(1 - t) * B_a, t * B_b]",
            "a": _input_record(a), "b": _input_record(b),
            "r": rank, "lora_alpha": config["lora_alpha"], "scale": scale, "use_rslora": bool(config.get("use_rslora")),
            "dtype": "F64" if a.dtype == "F64" else "F32", "check": check,
            "serving": {"max_lora_rank": max_lora_rank, "problems": serving},
            "carried_files": names,
            "files": {n: _file_record(tmp / n) for n in (CONFIG_NAME, WEIGHTS_NAME, *names)},
            "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        (tmp / PROVENANCE_NAME).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return provenance


def read_provenance(path: str | Path) -> dict[str, Any]:
    """The ``blend_provenance.json`` at ``path``; raises :class:`CheckFailed` for a file that does not parse or
    lacks what :func:`make_blend` records."""
    p = Path(path)
    try:
        prov = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckFailed(f"{p}: unreadable: {exc}") from exc

    def has_hashes(rec: Any) -> bool:
        return (isinstance(rec, dict) and isinstance(rec.get("files"), dict)
                and all(isinstance(f, dict) and isinstance(f.get("sha256"), str) for f in rec["files"].values()))

    if not isinstance(prov, dict):
        raise CheckFailed(f"{p}: not the record this tool writes (not an object)")
    t = prov.get("t")
    missing = [k for k in ("r", "lora_alpha", "scale", "check") if k not in prov]
    missing += ["t"] if isinstance(t, bool) or not isinstance(t, (int, float)) else []
    missing += [k for k, rec in (("files", prov), ("a", prov.get("a")), ("b", prov.get("b"))) if not has_hashes(rec)]
    if missing:
        raise CheckFailed(f"{p}: not the record this tool writes (missing or malformed: {', '.join(missing)})")
    return prov


def write_manifest(out_root: str | Path, replaced: tuple[str, ...] = (), *, write: bool = True) -> dict[str, Any]:
    """Rebuild ``manifest.json`` from the blend directories under ``out_root``: every file with its SHA-256.
    Raises :class:`CheckFailed` for a directory whose record cannot be read, unless it is named in ``replaced``
    (a folder the run is about to write again), which is then left out. ``write=False`` only reads."""
    root = Path(out_root)
    blends = []
    for prov_path in sorted(root.glob(f"*/{PROVENANCE_NAME}")):
        d = prov_path.parent
        try:
            prov = read_provenance(prov_path)
        except CheckFailed:
            if d.name in replaced:
                continue
            raise
        blends.append({"name": d.name, "t": prov["t"], "r": prov["r"], "lora_alpha": prov["lora_alpha"],
                       "scale": prov["scale"], "a": prov["a"], "b": prov["b"], "check": prov["check"],
                       "files": {f.name: _file_record(f) for f in sorted(d.iterdir()) if f.is_file()}})
    manifest = {"tool": "guard.blend", "blends": blends,
                "written_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    if write:
        (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_blend(a: Adapter, b: Adapter, blend_dir: str | Path, t: float | None = None,
                 max_lora_rank: int = 64) -> dict[str, Any]:
    """Check an existing blend directory: its recorded hashes, the interpolation on every module, and serving."""
    d = Path(blend_dir)
    prov_path = d / PROVENANCE_NAME
    prov = read_provenance(prov_path) if prov_path.exists() else None
    if t is None:
        if prov is None:
            raise BlendError(f"{d}: no {PROVENANCE_NAME}; give --t")
        t = prov["t"]
    stale = []
    if prov is not None:
        if float(prov["t"]) != float(t):
            stale.append(f"{PROVENANCE_NAME} records t={prov['t']}, checked at t={t}")
        for label, adapter in (("a", a), ("b", b)):
            for name, rec in prov[label]["files"].items():
                if sha256_file(adapter.path / name) != rec["sha256"]:
                    stale.append(f"input {label} {name} is not the file the blend was made from")
        for name, rec in prov["files"].items():
            if not (d / name).is_file() or sha256_file(d / name) != rec["sha256"]:
                stale.append(f"{name} is not the file {PROVENANCE_NAME} records")
    if stale:
        raise CheckFailed(f"{d}: " + "; ".join(stale))
    report = check_blend(a, b, load_adapter(d), t)
    serving = serving_problems(d, max_lora_rank)
    if serving:
        raise CheckFailed(f"{d}: would not be served with --max-lora-rank {max_lora_rank}: " + "; ".join(serving))
    return {"blend": str(d), "provenance_checked": prov is not None, **report,
            "serving": {"max_lora_rank": max_lora_rank, "problems": serving}}


# --------------------------------------------------------------------------- scale
def check_s(s: float) -> float:
    if not (isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s) and s > 0.0):
        raise BlendError(f"s = {s!r}: the weight on the adapter's change must be a positive number")
    return float(s)


def scale_name(s: float) -> str:
    """The folder name of the adapter at weight ``s``, by the rule of :func:`blend_name` (``s0.50``, ``s0.125``)."""
    return "s" + blend_name(s)[1:]


def scaled_tensors(adapter: Adapter, s: float) -> dict[str, np.ndarray]:
    """The adapter's tensors with every ``B`` multiplied by ``s`` (``A`` as it is): delta ``s * scale * B @ A``."""
    s = check_s(s)
    out_dtype = np.dtype("<f8") if adapter.dtype == "F64" else np.dtype("<f4")
    tensors = {}
    for key, m in adapter.modules.items():
        tensors[f"{key}.lora_A.weight"] = m.a.astype(out_dtype)
        tensors[f"{key}.lora_B.weight"] = (s * m.b.astype(np.float64)).astype(out_dtype)
    return tensors


def check_scaled(adapter: Adapter, scaled: Adapter, s: float, tolerance: float = TOLERANCE) -> dict[str, Any]:
    """Recompute every module in float64 and compare the scaled adapter's delta with ``s`` times the input's.
    ``error`` of a module is the Frobenius norm of the difference over that of ``s * delta``;
    ``worst_as_bfloat16`` is the same figure for the delta a bfloat16 server forms. Raises when the module sets
    differ or a module exceeds ``tolerance``."""
    s = check_s(s)
    if set(scaled.modules) != set(adapter.modules):
        raise CheckFailed(f"{scaled.path}: its modules are not the modules of the input")
    worst = {"module": None, "error": 0.0, "max_abs_difference": 0.0}
    served = {"module": None, "error": 0.0}
    failed = []
    norm2 = 0.0
    for key in sorted(adapter.modules):
        want = s * adapter.modules[key].delta()
        got = scaled.modules[key].delta()
        if got.shape != want.shape:
            raise CheckFailed(f"{scaled.path}: module {key} has delta shape {list(got.shape)}, input {list(want.shape)}")
        size = float(np.linalg.norm(want))
        norm2 += size ** 2
        diff = float(np.linalg.norm(got - want))
        error = diff / size if size > 0 else diff
        if error > worst["error"] or worst["module"] is None:
            worst = {"module": key, "error": error, "max_abs_difference": float(np.abs(got - want).max())}
        if error > tolerance:
            failed.append(key)
        cast = float(np.linalg.norm(scaled.modules[key].delta_as_bfloat16() - want))
        cast = cast / size if size > 0 else cast
        if cast > served["error"] or served["module"] is None:
            served = {"module": key, "error": cast}
    report = {"s": s, "modules": len(scaled.modules), "tolerance": tolerance, "worst": worst,
              "modules_over_tolerance": len(failed), "worst_as_bfloat16": served, "delta_norm": math.sqrt(norm2)}
    if failed:
        raise CheckFailed(f"{scaled.path}: {len(failed)} of {len(scaled.modules)} modules differ from {s} x the "
                         f"input's delta by more than {tolerance} (worst {worst['module']}: {worst['error']:.3g})")
    return report


def make_scaled(adapter: Adapter, s: float, base: str, out_dir: str | Path, *, force: bool = False,
                max_lora_rank: int = 64) -> dict[str, Any]:
    """Write ``adapter`` at weight ``s`` for the base ``base`` into ``out_dir`` and return its provenance. Built
    beside its final place and renamed only after the files were read back and passed :func:`check_scaled` and
    :func:`serving_problems`."""
    out = Path(out_dir)
    base = str(base).rstrip("/")
    if not base:
        raise BlendError("--base: name the model the scaled adapter is served over or merged into")
    if out.exists() and not force:
        raise BlendError(f"{out} exists (pass --force to replace it)")
    if len({(m.rank, m.scale) for m in adapter.modules.values()}) != 1:
        raise BlendError(f"{adapter.path}: modules of different ranks or scales (rank_pattern, alpha_pattern)")
    tensors = scaled_tensors(adapter, s)
    names = carried_files(adapter.path, adapter.path)
    config = dict(adapter.config)
    config.update({"base_model_name_or_path": base, "revision": None, "inference_mode": True})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.partial-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        write_safetensors(tmp / WEIGHTS_NAME, tensors, {"format": "pt"})
        (tmp / CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in names:
            shutil.copyfile(adapter.path / name, tmp / name)
        check = check_scaled(adapter, load_adapter(tmp), s)
        serving = serving_problems(tmp, max_lora_rank)
        if serving:
            raise CheckFailed(f"the scaled adapter would not be served with --max-lora-rank {max_lora_rank}: "
                             + "; ".join(serving))
        provenance = {
            "tool": "guard.blend", "s": float(s),
            "formula": "delta = s * delta_input; A = A_input, B = s * B_input; same r and lora_alpha",
            "input": _input_record(adapter), "trained_on_base": adapter.config.get("base_model_name_or_path"),
            "base": base, "r": config.get("r"), "lora_alpha": config.get("lora_alpha"),
            "dtype": "F64" if adapter.dtype == "F64" else "F32", "check": check,
            "serving": {"max_lora_rank": max_lora_rank, "problems": serving}, "carried_files": names,
            "files": {n: _file_record(tmp / n) for n in (CONFIG_NAME, WEIGHTS_NAME, *names)},
            "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        (tmp / SCALE_PROVENANCE_NAME).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return provenance


# --------------------------------------------------------------------------- sum
#: adapter_config.json fields the terms of a sum must share (their bases may differ: the sum names its own)
SUM_SAME_FIELDS = tuple(f for f in SAME_FIELDS if f not in ("base_model_name_or_path", "revision"))


def sum_problems(adapters: list[Adapter]) -> list[str]:
    """Why the adapters cannot be written as one adapter that is their weighted sum (empty when they can)."""
    first = adapters[0]
    probs = []
    for i, other in enumerate(adapters[1:], 2):
        for field in SUM_SAME_FIELDS:
            va, vb = _normal(field, first.config.get(field)), _normal(field, other.config.get(field))
            if va != vb:
                probs.append(f"term {i}: {field} differs from the first term's: {vb!r} and {va!r}")
        if set(other.modules) != set(first.modules):
            probs.append(f"term {i}: adapted modules differ from the first term's")
            continue
        for key, m in first.modules.items():
            o = other.modules[key]
            if m.a.shape[1] != o.a.shape[1] or m.b.shape[0] != o.b.shape[0]:
                probs.append(f"term {i}: module {key} adapts a weight of another shape")
                break
    scales = {m.scale for a in adapters for m in a.modules.values()}
    if len(scales) != 1:
        probs.append(f"the terms have different scales {sorted(scales)}: the sum is written with one lora_alpha")
    for i, a in enumerate(adapters, 1):
        if len({m.rank for m in a.modules.values()}) != 1:
            probs.append(f"term {i}: modules of different ranks (rank_pattern)")
    return probs


def check_sum(terms: list[tuple[float, Adapter]], written: Adapter, tolerance: float = TOLERANCE) -> dict[str, Any]:
    """Recompute every module in float64 and compare the written adapter's delta with the weighted sum of the
    terms'. ``error`` of a module is the Frobenius norm of the difference over the summed sizes of the weighted
    terms. Raises when the module sets differ or a module exceeds ``tolerance``."""
    first = terms[0][1]
    if set(written.modules) != set(first.modules):
        raise CheckFailed(f"{written.path}: its modules are not the modules of the terms")
    worst = {"module": None, "error": 0.0, "max_abs_difference": 0.0}
    served = {"module": None, "error": 0.0}
    failed = []
    for key in sorted(first.modules):
        parts = [w * a.modules[key].delta() for w, a in terms]
        want = sum(parts[1:], parts[0])
        got = written.modules[key].delta()
        size = sum(float(np.linalg.norm(p)) for p in parts)
        diff = float(np.linalg.norm(got - want))
        error = diff / size if size > 0 else diff
        if error > worst["error"] or worst["module"] is None:
            worst = {"module": key, "error": error, "max_abs_difference": float(np.abs(got - want).max())}
        if error > tolerance:
            failed.append(key)
        cast = float(np.linalg.norm(written.modules[key].delta_as_bfloat16() - want))
        cast = cast / size if size > 0 else cast
        if cast > served["error"] or served["module"] is None:
            served = {"module": key, "error": cast}
    report = {"weights": [w for w, _ in terms], "modules": len(written.modules), "tolerance": tolerance,
              "worst": worst, "modules_over_tolerance": len(failed), "worst_as_bfloat16": served}
    if failed:
        raise CheckFailed(f"{written.path}: {len(failed)} of {len(written.modules)} modules differ from the weighted "
                         f"sum of the terms by more than {tolerance} (worst {worst['module']}: {worst['error']:.3g})")
    return report


def make_sum(terms: list[tuple[float, Adapter]], base: str, out_dir: str | Path, *, force: bool = False,
             max_lora_rank: int = 128) -> dict[str, Any]:
    """Write ``sum(w_i * delta_i)`` over the base ``base`` into ``out_dir`` as one adapter and return its
    provenance. Built beside its final place and renamed only after the files were read back and passed
    :func:`check_sum` and :func:`serving_problems`."""
    out = Path(out_dir)
    base = str(base).rstrip("/")
    if len(terms) < 2:
        raise BlendError("a sum takes two terms or more")
    if not base:
        raise BlendError("--base: name the model the sum is served over or merged into")
    if out.exists() and not force:
        raise BlendError(f"{out} exists (pass --force to replace it)")
    weights = [check_s(w) for w, _ in terms]
    adapters = [a for _, a in terms]
    probs = sum_problems(adapters)
    if probs:
        raise BlendError("the adapters cannot be summed exactly:\n  " + "\n  ".join(probs))
    first = adapters[0]
    names = carried_files(first.path, first.path)
    for other in adapters[1:]:
        if carried_files(first.path, other.path) != names:
            raise BlendError(f"{other.path} carries other tokenizer or template files than {first.path}")
    out_dtype = np.dtype("<f8") if all(a.dtype == "F64" for a in adapters) else np.dtype("<f4")
    tensors = {}
    for key in first.modules:
        mods = [a.modules[key] for a in adapters]
        tensors[f"{key}.lora_A.weight"] = np.concatenate([m.a for m in mods], axis=0).astype(out_dtype)
        tensors[f"{key}.lora_B.weight"] = np.concatenate(
            [w * m.b.astype(np.float64) for w, m in zip(weights, mods, strict=True)], axis=1).astype(out_dtype)
    one = next(iter(first.modules.values()))
    rank = sum(next(iter(a.modules.values())).rank for a in adapters)
    config = dict(first.config)
    config.update({"r": rank, "lora_alpha": blended_alpha(first.config, one.rank, one.scale, rank), "rank_pattern": {},
                   "alpha_pattern": {}, "base_model_name_or_path": base, "revision": None, "inference_mode": True})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.partial-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        write_safetensors(tmp / WEIGHTS_NAME, tensors, {"format": "pt"})
        (tmp / CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in names:
            shutil.copyfile(first.path / name, tmp / name)
        check = check_sum(list(zip(weights, adapters, strict=True)), load_adapter(tmp))
        serving = serving_problems(tmp, max_lora_rank)
        if serving:
            raise CheckFailed(f"the sum would not be served with --max-lora-rank {max_lora_rank}: " + "; ".join(serving))
        provenance = {
            "tool": "guard.blend", "formula": "delta = sum(w_i * delta_i); A = [A_1; A_2; ...], B = [w_1 B_1, w_2 B_2, ...]",
            "terms": [{"weight": w, **_input_record(a)} for w, a in zip(weights, adapters, strict=True)],
            "base": base, "r": rank, "lora_alpha": config["lora_alpha"], "scale": one.scale,
            "dtype": "F64" if out_dtype == np.dtype("<f8") else "F32", "check": check,
            "serving": {"max_lora_rank": max_lora_rank, "problems": serving}, "carried_files": names,
            "files": {n: _file_record(tmp / n) for n in (CONFIG_NAME, WEIGHTS_NAME, *names)},
            "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        (tmp / SUM_PROVENANCE_NAME).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return provenance


# --------------------------------------------------------------------------- compare
def compare(a: Adapter, b: Adapter, ts: tuple[float, ...] = ()) -> dict[str, Any]:
    """Cosine and Frobenius norms of the two adapters' deltas: per module, per target type and overall; and for
    each ``t`` the norm of the blend, from ``|x + y|^2 = |x|^2 + |y|^2 + 2 <x, y>``."""
    probs = pair_problems(a, b)
    if probs:
        raise BlendError("the two adapters are not comparable:\n  " + "\n  ".join(probs))
    rows = []
    for key, da, db in iter_deltas(a, b):
        na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
        dot = float(np.vdot(da, db))
        rows.append({"module": key, "target": key.rsplit(".", 1)[-1], "dot": dot, "norm_a": na, "norm_b": nb,
                     "cosine": dot / (na * nb) if na > 0 and nb > 0 else None})

    def pooled(sel: list[dict[str, Any]]) -> dict[str, Any]:
        dot = sum(r["dot"] for r in sel)
        na, nb = math.sqrt(sum(r["norm_a"] ** 2 for r in sel)), math.sqrt(sum(r["norm_b"] ** 2 for r in sel))
        cosines = [r["cosine"] for r in sel if r["cosine"] is not None]
        out = {"modules": len(sel), "cosine": dot / (na * nb) if na > 0 and nb > 0 else None, "norm_a": na,
               "norm_b": nb, "norm_ratio_b_over_a": nb / na if na > 0 else None,
               "module_cosine_mean": sum(cosines) / len(cosines) if cosines else None,
               "module_cosine_min": min(cosines) if cosines else None,
               "module_cosine_max": max(cosines) if cosines else None}
        out["blend_norm"] = {blend_name(t): math.sqrt(max(0.0, (1 - t) ** 2 * na ** 2 + t ** 2 * nb ** 2
                                                          + 2 * t * (1 - t) * dot)) for t in ts}
        return out

    targets = sorted({r["target"] for r in rows})
    return {"a": _input_record(a), "b": _input_record(b), "overall": pooled(rows),
            "by_target": {x: pooled([r for r in rows if r["target"] == x]) for x in targets},
            "per_module": [{k: v for k, v in r.items() if k != "dot"} for r in rows]}


def compare_text(report: dict[str, Any]) -> str:
    """The comparison as plain text: one line per pooled group, then one per module."""
    def line(label: str, g: dict[str, Any]) -> str:
        cos = "n/a" if g["cosine"] is None else f"{g['cosine']:.4f}"
        text = (f"{label:<10} modules {g['modules']:>3}  cosine {cos}  norm_a {g['norm_a']:.4f}  "
                f"norm_b {g['norm_b']:.4f}  b/a {g['norm_ratio_b_over_a']:.3f}  per-module cosine mean "
                f"{g['module_cosine_mean']:.4f} min {g['module_cosine_min']:.4f} max {g['module_cosine_max']:.4f}")
        for name, norm in g["blend_norm"].items():
            text += f"\n{'':<10} blend {name}: norm {norm:.4f} ({norm / g['norm_a']:.3f} of a)"
        return text

    out = [f"a = {report['a']['path']}", f"b = {report['b']['path']}", "delta = scale * B @ A, Frobenius norms",
           line("overall", report["overall"])]
    out += [line(x, g) for x, g in report["by_target"].items()]
    out.append("module  cosine  norm_a  norm_b")
    for r in report["per_module"]:
        cos = "n/a" if r["cosine"] is None else f"{r['cosine']:.4f}"
        out.append(f"{r['module']}  {cos}  {r['norm_a']:.4f}  {r['norm_b']:.4f}")
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI
def _emit(text: str) -> None:
    sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _term(text: str) -> tuple[float, Path]:
    weight, sep, path = text.partition("=")
    try:
        value = float(weight)
    except ValueError:
        value = None
    if value is None or not sep or not path:
        raise argparse.ArgumentTypeError(f"{text!r}: write WEIGHT=ADAPTER_DIR")
    return value, Path(path)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m guard.blend",
                                 description="Exact weight blend of two LoRA adapters as one PEFT adapter.")
    sub = ap.add_subparsers(dest="command", required=True)

    def pair(p: argparse.ArgumentParser) -> None:
        p.add_argument("--a", required=True, type=Path, help="first adapter directory (weight 1 - t)")
        p.add_argument("--b", required=True, type=Path, help="second adapter directory (weight t)")

    mk = sub.add_parser("make", help="write one blend directory per --t under --out-root, and manifest.json")
    pair(mk)
    mk.add_argument("--t", required=True, type=float, action="append",
                    help="weight on the second adapter, in [0, 1]; repeat for several blends")
    mk.add_argument("--out-root", required=True, type=Path,
                    help="blends are written to OUT_ROOT/t<weight>, two decimals or every digit it has")
    mk.add_argument("--max-lora-rank", type=int, default=64, help="the vLLM flag the blends must fit (default 64)")
    mk.add_argument("--force", action="store_true", help="replace blend directories that exist")

    cp = sub.add_parser("compare", help="cosine and norms of the two adapters' deltas")
    pair(cp)
    cp.add_argument("--t", type=float, action="append", default=[], help="also report the blend's norm at this t")
    cp.add_argument("--json", type=Path, help="write the full report here")

    vf = sub.add_parser("verify", help="recheck an existing blend against its two inputs")
    pair(vf)
    vf.add_argument("--blend", required=True, type=Path, help="blend directory")
    vf.add_argument("--t", type=float, help="weight on the second adapter (default: the blend's provenance)")
    vf.add_argument("--max-lora-rank", type=int, default=64)

    sc = sub.add_parser("scale", help="write an adapter's change at weight --s for another base, one directory per --s")
    sc.add_argument("--adapter", required=True, type=Path, help="adapter directory")
    sc.add_argument("--s", required=True, type=float, action="append", help="weight on the adapter's change; repeat")
    sc.add_argument("--base", required=True,
                    help="the model the result is served over or merged into, as the jobs name it "
                         "(written to base_model_name_or_path)")
    sc.add_argument("--out-root", required=True, type=Path, help="written to OUT_ROOT/s<weight>")
    sc.add_argument("--max-lora-rank", type=int, default=64)
    sc.add_argument("--force", action="store_true", help="replace directories that exist")

    sm = sub.add_parser("sum", help="write the weighted sum of adapters' changes as one adapter over --base")
    sm.add_argument("--term", required=True, action="append", metavar="WEIGHT=ADAPTER_DIR", type=_term,
                    help="one term of the sum; repeat (two or more)")
    sm.add_argument("--base", required=True, help="the model the sum is served over or merged into, as the jobs "
                                                  "name it (written to base_model_name_or_path)")
    sm.add_argument("--out", required=True, type=Path, help="the directory to write")
    sm.add_argument("--max-lora-rank", type=int, default=128, help="the vLLM flag the sum must fit (default 128)")
    sm.add_argument("--force", action="store_true", help="replace the directory if it exists")
    return ap


def _scale(args: argparse.Namespace) -> list[dict[str, Any]]:
    adapter = load_adapter(args.adapter)
    weights = [check_s(s) for s in args.s]
    names = [scale_name(s) for s in weights]
    if len(set(names)) != len(names):
        raise BlendError(f"--s values {weights} give the same folder name twice ({names})")
    taken = [n for n in names if (args.out_root / n).exists()]
    if taken and not args.force:
        raise BlendError(f"{args.out_root}: {taken} exist (pass --force to replace them)")
    made = []
    for s, name in zip(weights, names, strict=True):
        prov = make_scaled(adapter, s, args.base, args.out_root / name, force=args.force,
                           max_lora_rank=args.max_lora_rank)
        made.append({"name": name, "s": s, "dir": str(args.out_root / name), "base": prov["base"],
                     "trained_on_base": prov["trained_on_base"], "r": prov["r"], "lora_alpha": prov["lora_alpha"],
                     "modules_checked": prov["check"]["modules"], "worst_error": prov["check"]["worst"]["error"],
                     "worst_error_as_bfloat16": prov["check"]["worst_as_bfloat16"]["error"],
                     "delta_norm": prov["check"]["delta_norm"], "sha256": prov["files"][WEIGHTS_NAME]["sha256"]})
    return made


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "scale":
            _emit(json.dumps({"scaled": _scale(args)}, indent=2))
            return 0
        if args.command == "sum":
            prov = make_sum([(w, load_adapter(d)) for w, d in args.term], args.base, args.out, force=args.force,
                            max_lora_rank=args.max_lora_rank)
            _emit(json.dumps({"sum": {"dir": str(args.out), "base": prov["base"], "r": prov["r"],
                                      "lora_alpha": prov["lora_alpha"], "scale": prov["scale"],
                                      "terms": [{"weight": t["weight"], "path": t["path"], "r": t["r"],
                                                 "base_model_name_or_path": t["base_model_name_or_path"]}
                                                for t in prov["terms"]],
                                      "modules_checked": prov["check"]["modules"],
                                      "worst_error": prov["check"]["worst"]["error"],
                                      "worst_error_as_bfloat16": prov["check"]["worst_as_bfloat16"]["error"],
                                      "sha256": prov["files"][WEIGHTS_NAME]["sha256"]}}, indent=2))
            return 0
        a, b = load_adapter(args.a), load_adapter(args.b)
        if args.command == "make":
            ts = [check_t(t) for t in args.t]
            names = [blend_name(t) for t in ts]
            if len(set(names)) != len(names):
                raise BlendError(f"--t values {ts} give the same folder name twice ({names})")
            taken = [n for n in names if (args.out_root / n).exists()]
            if taken and not args.force:
                raise BlendError(f"{args.out_root}: {taken} exist (pass --force to replace them)")
            try:        # before anything is written: the manifest must be writable over what is already there
                write_manifest(args.out_root, tuple(names), write=False)
            except CheckFailed as exc:
                raise BlendError(f"{exc}; repair or remove that folder before writing blends beside it") from exc
            made = []
            for i, (t, name) in enumerate(zip(ts, names, strict=True)):
                prov = make_blend(a, b, t, args.out_root / name, force=args.force, max_lora_rank=args.max_lora_rank)
                write_manifest(args.out_root, tuple(names[i + 1:]))       # after each: a later failure leaves it true
                made.append({"name": name, "t": t, "dir": str(args.out_root / name), "r": prov["r"],
                             "lora_alpha": prov["lora_alpha"], "scale": prov["scale"],
                             "modules_checked": prov["check"]["modules"],
                             "worst_error": prov["check"]["worst"]["error"],
                             "worst_error_as_bfloat16": prov["check"]["worst_as_bfloat16"]["error"],
                             "sha256": prov["files"][WEIGHTS_NAME]["sha256"]})
            _emit(json.dumps({"blends": made, "manifest": str(args.out_root / MANIFEST_NAME)}, indent=2))
        elif args.command == "compare":
            report = compare(a, b, tuple(check_t(t) for t in args.t))
            if args.json:
                args.json.parent.mkdir(parents=True, exist_ok=True)
                args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            _emit(compare_text(report))
        else:
            _emit(json.dumps(verify_blend(a, b, args.blend, args.t, args.max_lora_rank), indent=2))
    except BlendError as exc:
        sys.stderr.write(f"guard.blend: {exc}\n")
        return 1 if isinstance(exc, CheckFailed) else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
