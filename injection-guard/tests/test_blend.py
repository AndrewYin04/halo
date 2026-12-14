"""guard.blend: the rank-doubling blend of two LoRA adapters equals the interpolation of their deltas on every
module, keeps the inputs' scale, refuses pairs it cannot blend exactly, and writes what vLLM's loader accepts."""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from guard import blend as B

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib  # noqa: E402

BASE = "/mnt/halo/checkpoints/sft-medium-1/merged"
TARGETS = {"q_proj": (12, 16), "k_proj": (12, 6), "v_proj": (12, 6), "o_proj": (16, 12)}      # name -> (in, out)
LAYERS = 2
NP_DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16}


def raw_bytes(arr: np.ndarray, code: str) -> bytes:
    """The stored bytes of ``arr`` in dtype ``code``; bfloat16 keeps the top half of each float32."""
    if code == "BF16":
        return (np.ascontiguousarray(arr, dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes()
    return np.ascontiguousarray(arr, dtype=NP_DTYPES[code]).tobytes()


def write_st(path: Path, tensors: dict[str, np.ndarray], code: str, codes: dict[str, str] | None = None) -> None:
    """A safetensors file written by hand from the format's definition (not with the module under test);
    ``codes`` gives single tensors another dtype than ``code``."""
    header, chunks, offset = {"__metadata__": {"format": "pt"}}, [], 0
    for name, arr in tensors.items():
        own = (codes or {}).get(name, code)
        raw = raw_bytes(arr, own)
        header[name] = {"dtype": own, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        chunks.append(raw)
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(chunks))


def stored(arr: np.ndarray, code: str) -> np.ndarray:
    """``arr`` rounded to what dtype ``code`` stores, as float64."""
    if code == "BF16":
        return ((arr.astype("<f4").view("<u4") >> 16) << 16).view("<f4").astype(np.float64)
    return arr.astype(NP_DTYPES[code]).astype(np.float64)


def config(r: int = 4, alpha: float = 8, **over) -> dict:
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": BASE, "revision": None,
           "r": r, "lora_alpha": alpha, "target_modules": ["k_proj", "v_proj", "o_proj", "q_proj"],
           "rank_pattern": {}, "alpha_pattern": {}, "use_rslora": False, "use_dora": False, "bias": "none",
           "fan_in_fan_out": False, "modules_to_save": None, "lora_bias": False, "init_lora_weights": True,
           "inference_mode": True, "lora_dropout": 0.0, "peft_version": "0.22.0"}
    cfg.update(over)
    return cfg


def make_adapter(d: Path, seed: int, *, r: int = 4, code: str = "BF16", cfg: dict | None = None,
                 tokenizer: bytes = b'{"version": "1.0"}', extra: dict[str, np.ndarray] | None = None,
                 targets: dict[str, tuple[int, int]] | None = None) -> dict[str, np.ndarray]:
    """Write a synthetic adapter directory; returns its tensors as stored (float64)."""
    rng = np.random.default_rng(seed)
    tensors = {}
    for layer in range(LAYERS):
        for name, (n_in, n_out) in (targets or TARGETS).items():
            key = f"base_model.model.model.layers.{layer}.self_attn.{name}"
            tensors[f"{key}.lora_A.weight"] = rng.normal(0, 0.3, (r, n_in))
            tensors[f"{key}.lora_B.weight"] = rng.normal(0, 0.05, (n_out, r))
    tensors.update(extra or {})
    d.mkdir(parents=True)
    write_st(d / "adapter_model.safetensors", tensors, code)
    (d / "adapter_config.json").write_text(json.dumps(cfg or config(r=r, alpha=2 * r), indent=2))
    (d / "tokenizer.json").write_bytes(tokenizer)
    (d / "tokenizer_config.json").write_text('{"eos_token": "<|return|>"}')
    (d / "chat_template.jinja").write_text("{{ messages }}")
    (d / "training_provenance.json").write_text('{"gpt_oss_attention_sinks": "live"}')
    (d / "README.md").write_text("card")
    (d / "scheduler.pt").write_bytes(b"\x00state")
    return {k: stored(v, code) for k, v in tensors.items()}


def deltas(tensors: dict[str, np.ndarray], scale: float) -> dict[str, np.ndarray]:
    """Per module ``scale * B @ A``, computed here from the raw tensors."""
    mods = sorted({k.rsplit(".lora_", 1)[0] for k in tensors})
    return {m: scale * tensors[f"{m}.lora_B.weight"] @ tensors[f"{m}.lora_A.weight"] for m in mods}


def read_with_scale(d: Path) -> dict[str, np.ndarray]:
    """Deltas of a written adapter the way PEFT forms them: its tensors, and ``lora_alpha / r`` from its config."""
    cfg = json.loads((d / "adapter_config.json").read_text())
    tensors, _, _ = B.read_safetensors(d / "adapter_model.safetensors")
    scale = cfg["lora_alpha"] / (math.sqrt(cfg["r"]) if cfg["use_rslora"] else cfg["r"])
    return deltas({k: v.astype(np.float64) for k, v in tensors.items()}, scale)


@pytest.fixture
def pair(tmp_path):
    ta = make_adapter(tmp_path / "a", 1)
    tb = make_adapter(tmp_path / "b", 2)
    return tmp_path, ta, tb


def run_cli(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    return subprocess.run([sys.executable, "-m", "guard.blend", *args], cwd=cwd, env=env, capture_output=True,
                          text=True, timeout=300)


def rewrite_config(d: Path, **over) -> None:
    """Change (or with ``...`` as the value, drop) fields of an adapter directory's adapter_config.json."""
    cfg = json.loads((d / "adapter_config.json").read_text())
    cfg.update(over)
    (d / "adapter_config.json").write_text(json.dumps({k: v for k, v in cfg.items() if v is not ...}))


def nearest_bf16(arr: np.ndarray) -> np.ndarray:
    """``arr`` rounded to the nearest bfloat16, ties to the even mantissa: written from the definition, by
    choosing between the two neighbours, not with the bit arithmetic of the module under test."""
    x = arr.astype("<f4")
    low = ((x.view("<u4") >> 16) << 16).view("<f4").astype(np.float64)                  # towards zero
    high = ((((x.view("<u4") >> 16) + 1) << 16).astype("<u4")).view("<f4").astype(np.float64)   # away from zero
    d_low, d_high = np.abs(x - low), np.abs(high - x)
    low_is_even = ((x.view("<u4") >> 16) & 1) == 0
    return np.where((d_low < d_high) | ((d_low == d_high) & low_is_even), low, high)


# --------------------------------------------------------------------------- the file format
def test_reader_decodes_each_float_dtype_exactly(tmp_path):
    values = np.array([[1.0, -2.5, 0.15625], [3.0e-3, -7.0, 1024.0]])
    for code in ("F64", "F32", "F16", "BF16"):
        write_st(tmp_path / f"{code}.safetensors", {"x.lora_A.weight": values}, code)
        tensors, dtypes, meta = B.read_safetensors(tmp_path / f"{code}.safetensors")
        assert dtypes == {"x.lora_A.weight": code} and meta == {"format": "pt"}
        assert np.array_equal(tensors["x.lora_A.weight"].astype(np.float64), stored(values, code))
    bf16 = B.read_safetensors(tmp_path / "BF16.safetensors")[0]["x.lora_A.weight"]
    assert bf16[0, 2] == 0.15625 and bf16[1, 0] != np.float32(3.0e-3)       # 3e-3 is rounded by 16 bits, 5/32 not


def test_writer_round_trips_and_lays_tensors_out_without_gaps(tmp_path):
    rng = np.random.default_rng(0)
    tensors = {"m.lora_B.weight": rng.normal(size=(5, 3)).astype("<f4"),
               "m.lora_A.weight": rng.normal(size=(3, 7)).astype("<f4")}
    path = tmp_path / "w.safetensors"
    B.write_safetensors(path, tensors, {"format": "pt"})
    blob = path.read_bytes()
    (n,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + n])
    assert n % 8 == 0 and header["__metadata__"] == {"format": "pt"}
    assert header["m.lora_A.weight"] == {"dtype": "F32", "shape": [3, 7], "data_offsets": [0, 84]}
    assert header["m.lora_B.weight"]["data_offsets"] == [84, 144] and len(blob) == 8 + n + 144
    back, dtypes, _ = B.read_safetensors(path)
    assert set(dtypes.values()) == {"F32"} and all(np.array_equal(back[k], v) for k, v in tensors.items())


@pytest.mark.parametrize("damage,message", [
    ("short", "shorter than its length prefix"), ("header", "header length .* does not fit the file"),
    ("offsets", "offsets 0-20 that do not fit shape"), ("trailing", "gaps, overlaps or trailing bytes"),
    ("gap", "gaps, overlaps or trailing bytes"), ("dtype", "has dtype I64"),
    ("no_offsets", "data_offsets None; both must be lists"), ("shape", "has shape 'wide'"),
    ("negative", r"has shape \[2, -3\]"), ("entry", "header entry that is not an object"),
    ("not_json", "header is not JSON"), ("list", "header is not an object")])
def test_reader_refuses_a_damaged_file(tmp_path, damage, message):
    path = tmp_path / "x.safetensors"
    write_st(path, {"m.lora_A.weight": np.ones((2, 3)), "m.lora_B.weight": np.ones((3, 2))}, "F32")
    blob = path.read_bytes()
    (n,) = struct.unpack("<Q", blob[:8])
    header, data = json.loads(blob[8:8 + n]), blob[8 + n:]
    entry = header["m.lora_A.weight"]
    if damage == "short":
        blob = blob[:5]
    elif damage == "header":
        blob = struct.pack("<Q", len(blob) * 2) + blob[8:]
    elif damage == "trailing":
        blob += b"\x00" * 4
    elif damage == "not_json":
        blob = blob[:8] + b"{" * n + data
    else:
        if damage == "offsets":
            entry["data_offsets"] = [0, 20]
        elif damage == "gap":                           # four unclaimed bytes between the two tensors
            header["m.lora_B.weight"]["data_offsets"] = [28, 52]
            data = data[:24] + b"\x00" * 4 + data[24:]
        elif damage == "dtype":
            entry["dtype"] = "I64"
        elif damage == "no_offsets":
            del entry["data_offsets"]
        elif damage == "shape":
            entry["shape"] = "wide"
        elif damage == "negative":
            entry["shape"] = [2, -3]
        elif damage == "entry":
            header["m.lora_A.weight"] = [0, 24]
        elif damage == "list":
            header = [header]
        head = json.dumps(header).encode()
        blob = struct.pack("<Q", len(head)) + head + data
    path.write_bytes(blob)
    with pytest.raises(B.BlendError, match=message):
        B.read_safetensors(path)


def test_the_safetensors_library_reads_the_written_blend(pair, tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    root, _, _ = pair
    B.make_blend(B.load_adapter(root / "a"), B.load_adapter(root / "b"), 0.3, tmp_path / "out")
    theirs = st.load_file(str(tmp_path / "out" / "adapter_model.safetensors"))
    ours, _, _ = B.read_safetensors(tmp_path / "out" / "adapter_model.safetensors")
    assert set(theirs) == set(ours) and all(np.array_equal(theirs[k], ours[k]) for k in ours)


# --------------------------------------------------------------------------- the blend is the interpolation
@pytest.mark.parametrize("code", ["BF16", "F16", "F32", "F64"])
@pytest.mark.parametrize("t", [0.0, 0.5, 0.65, 0.8, 0.9, 1.0])
def test_blend_delta_is_the_interpolation_on_every_module(tmp_path, code, t):
    ta = make_adapter(tmp_path / "a", 1, code=code)
    tb = make_adapter(tmp_path / "b", 2, code=code)
    prov = B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), t, tmp_path / "out")
    da, db, got = deltas(ta, 2.0), deltas(tb, 2.0), read_with_scale(tmp_path / "out")
    assert len(got) == LAYERS * len(TARGETS) == prov["check"]["modules"] and set(got) == set(da)
    limit = 1e-13 if code == "F64" else 2e-7        # the weighted B is stored in float32 unless the inputs are float64
    for m in got:
        want = (1 - t) * da[m] + t * db[m]
        assert got[m].shape == want.shape
        assert np.linalg.norm(got[m] - want) <= limit * ((1 - t) * np.linalg.norm(da[m]) + t * np.linalg.norm(db[m]))
    assert prov["check"]["worst"]["error"] <= limit and prov["check"]["modules_over_tolerance"] == 0


def test_blend_layout_is_a_stacked_and_b_weighted_columns(pair, tmp_path):
    root, ta, tb = pair
    B.make_blend(B.load_adapter(root / "a"), B.load_adapter(root / "b"), 0.25, tmp_path / "out")
    out, dtypes, _ = B.read_safetensors(tmp_path / "out" / "adapter_model.safetensors")
    assert set(dtypes.values()) == {"F32"} and set(out) == set(ta)
    assert B.read_safetensors(tmp_path / "out" / "adapter_model.safetensors")[2] == {"format": "pt"}
    key = "base_model.model.model.layers.1.self_attn.q_proj"
    a_out, b_out = out[f"{key}.lora_A.weight"], out[f"{key}.lora_B.weight"]
    assert a_out.shape == (8, 12) and b_out.shape == (16, 8)
    assert np.array_equal(a_out[:4], ta[f"{key}.lora_A.weight"]) and np.array_equal(a_out[4:], tb[f"{key}.lora_A.weight"])
    assert np.array_equal(b_out[:, :4], (0.75 * ta[f"{key}.lora_B.weight"]).astype(np.float32))
    assert np.array_equal(b_out[:, 4:], (0.25 * tb[f"{key}.lora_B.weight"]).astype(np.float32))


def test_config_doubles_rank_and_alpha_and_keeps_the_rest(pair, tmp_path):
    root, _, _ = pair
    prov = B.make_blend(B.load_adapter(root / "a"), B.load_adapter(root / "b"), 0.5, tmp_path / "out")
    cfg = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    src = json.loads((root / "a" / "adapter_config.json").read_text())
    assert (cfg["r"], cfg["lora_alpha"]) == (8, 16) and isinstance(cfg["lora_alpha"], int)
    assert cfg["lora_alpha"] / cfg["r"] == src["lora_alpha"] / src["r"] == prov["scale"] == 2.0
    changed = {k for k in cfg if cfg[k] != src.get(k)}
    assert changed == {"r", "lora_alpha"} and cfg["base_model_name_or_path"] == BASE


def test_the_shipped_shape_gives_rank_64_alpha_128(tmp_path):
    """Two rank-32, alpha-64 adapters: rank 64, alpha 128, served under --max-lora-rank 64."""
    make_adapter(tmp_path / "a", 1, r=32)
    make_adapter(tmp_path / "b", 2, r=32)
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.65, tmp_path / "out")
    cfg = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert (cfg["r"], cfg["lora_alpha"]) == (64, 128)
    assert lib.adapter_rank(tmp_path / "out") == 64 and lib.lora_rank_flag(64) == 64
    errors, warnings = lib.adapter_problems(tmp_path / "out", base_dir=BASE)
    assert errors == [] and warnings == []
    assert B.serving_problems(tmp_path / "out", 64) == []
    assert any("greater than max_lora_rank 32" in p for p in B.serving_problems(tmp_path / "out", 32))
    with pytest.raises(B.CheckFailed, match="max_lora_rank 32"):
        B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.65, tmp_path / "out32",
                     max_lora_rank=32)
    assert not (tmp_path / "out32").exists() and not list(tmp_path.glob(".out32*"))


def test_rslora_scale_is_kept(tmp_path):
    cfg = config(r=4, alpha=8, use_rslora=True)                 # scale 8 / sqrt(4) = 4
    ta = make_adapter(tmp_path / "a", 1, cfg=cfg)
    tb = make_adapter(tmp_path / "b", 2, cfg=cfg)
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.4, tmp_path / "out")
    out = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert out["r"] == 8 and out["lora_alpha"] == pytest.approx(4 * math.sqrt(8), rel=1e-15)
    da, db, got = deltas(ta, 4.0), deltas(tb, 4.0), read_with_scale(tmp_path / "out")
    for m in got:
        assert np.allclose(got[m], 0.6 * da[m] + 0.4 * db[m], rtol=0, atol=2e-7 * np.abs(da[m]).max())


def test_patterns_that_give_one_rank_and_scale_are_read_as_peft_reads_them(tmp_path):
    """rank_pattern / alpha_pattern keys match a module name or a dotted suffix of it; the first match wins."""
    cfg = config(r=2, alpha=99, rank_pattern={"self_attn.q_proj": 4, "[kvo]_proj": 4}, alpha_pattern={"_proj": 1.0,
                 r"layers\.\d+\.self_attn\.[qkvo]_proj": 6})
    assert B.module_rank_and_scale(cfg, "model.layers.0.self_attn.q_proj") == (4, 1.5)
    assert B.pattern_value({"proj": 1}, "model.layers.0.self_attn.q_proj") is None       # not at a dot boundary
    ta = make_adapter(tmp_path / "a", 1, cfg=cfg)
    tb = make_adapter(tmp_path / "b", 2, cfg=cfg)
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5, tmp_path / "out")
    out = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert (out["r"], out["lora_alpha"], out["rank_pattern"], out["alpha_pattern"]) == (8, 12, {}, {})
    da, db, got = deltas(ta, 1.5), deltas(tb, 1.5), read_with_scale(tmp_path / "out")
    assert all(np.allclose(got[m], 0.5 * (da[m] + db[m]), rtol=0, atol=1e-7) for m in got)


# --------------------------------------------------------------------------- refusals
def test_refuses_a_different_base_model(tmp_path):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "b", 2, cfg=config(base_model_name_or_path="openai/gpt-oss-20b"))
    with pytest.raises(B.BlendError, match="base_model_name_or_path differs"):
        B.blend_tensors(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5)


def test_refuses_adapters_that_name_no_base(tmp_path):
    for name in ("a", "b"):
        make_adapter(tmp_path / name, 1, cfg=config(base_model_name_or_path=None))
    with pytest.raises(B.BlendError, match="names no base_model_name_or_path"):
        B.blend_tensors(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5)


@pytest.mark.parametrize("field,value,message", [
    ("target_modules", ["q_proj", "v_proj"], "target_modules differs"),
    ("use_rslora", True, "use_rslora differs"),
    ("revision", "abc", "revision differs"),
    ("fan_in_fan_out", True, "fan_in_fan_out differs"),
    ("lora_alpha", 16, "scale differs"),
    ("alpha_pattern", {"q_proj": 4}, "scale differs"),
    ("init_lora_weights", "gaussian", "init_lora_weights differs: True and 'gaussian'"),
    ("exclude_modules", ["lm_head"], "exclude_modules differs"),
    ("layers_to_transform", [0, 1], "layers_to_transform differs"),
    ("task_type", "SEQ_CLS", "task_type differs"),
])
def test_refuses_config_differences(tmp_path, field, value, message):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "b", 2, cfg=config(**{field: value}))
    with pytest.raises(B.BlendError, match=message):
        B.blend_tensors(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5)


def test_a_trailing_slash_and_target_order_are_not_differences(tmp_path):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "b", 2, cfg=config(base_model_name_or_path=BASE + "/",
                                               target_modules=["q_proj", "o_proj", "v_proj", "k_proj"]))
    assert B.pair_problems(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b")) == []


@pytest.mark.parametrize("field,value", [("use_dora", True), ("lora_bias", True), ("modules_to_save", ["lm_head"]),
                                         ("bias", "all"), ("init_lora_weights", "pissa"), ("peft_type", "LOHA"),
                                         ("layer_replication", [[0, 2]]), ("use_qalora", True),
                                         ("alora_invocation_tokens", [5, 6]), ("use_bdlora", {"n_adapters": 2}),
                                         ("target_parameters", ["model.embed.weight"]),
                                         ("trainable_token_indices", [1, 2])])
def test_refuses_adapters_that_are_more_than_b_times_a(tmp_path, field, value):
    make_adapter(tmp_path / "a", 1, cfg=config(**{field: value}))
    with pytest.raises(B.BlendError, match=field):
        B.load_adapter(tmp_path / "a")


def test_refuses_different_dtypes(tmp_path):
    make_adapter(tmp_path / "a", 1, code="BF16")
    make_adapter(tmp_path / "b", 2, code="F32")
    with pytest.raises(B.BlendError, match="dtype differs: BF16 and F32"):
        B.blend_tensors(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5)


def test_refuses_different_module_shapes_and_ranks(tmp_path):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "wide", 2, targets={**TARGETS, "q_proj": (12, 20)})
    make_adapter(tmp_path / "r8", 3, r=8)                         # alpha 16: the same scale, another rank
    make_adapter(tmp_path / "deep", 4, targets={**TARGETS, "k_proj": (14, 6)})       # only lora_A differs
    a = B.load_adapter(tmp_path / "a")
    with pytest.raises(B.BlendError, match=r"q_proj: shapes differ"):
        B.blend_tensors(a, B.load_adapter(tmp_path / "wide"), 0.5)
    with pytest.raises(B.BlendError, match=r"k_proj: shapes differ: A \[4, 12\] B \[6, 4\] and A \[4, 14\] B \[6, 4\]"):
        B.blend_tensors(a, B.load_adapter(tmp_path / "deep"), 0.5)
    with pytest.raises(B.BlendError, match="shapes differ"):
        B.blend_tensors(a, B.load_adapter(tmp_path / "r8"), 0.5)


def test_refuses_different_module_sets(tmp_path):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "b", 2, targets={k: v for k, v in TARGETS.items() if k != "o_proj"})
    with pytest.raises(B.BlendError, match="adapted modules differ: 2 only in the first"):
        B.blend_tensors(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5)


def test_refuses_tensors_that_are_not_plain_lora_pairs(tmp_path):
    key = "base_model.model.model.layers.0.self_attn.q_proj"
    make_adapter(tmp_path / "magnitude", 1, extra={f"{key}.lora_magnitude_vector": np.ones((16, 1))})
    with pytest.raises(B.BlendError, match="not a lora_A or lora_B weight"):
        B.load_adapter(tmp_path / "magnitude")
    make_adapter(tmp_path / "half", 1, extra={"base_model.model.model.extra.q_proj.lora_A.weight": np.ones((4, 12))})
    with pytest.raises(B.BlendError, match="without its other half"):
        B.load_adapter(tmp_path / "half")
    make_adapter(tmp_path / "rank", 1, cfg=config(r=8, alpha=16))          # the tensors have rank 4
    with pytest.raises(B.BlendError, match="gives it rank 8"):
        B.load_adapter(tmp_path / "rank")
    make_adapter(tmp_path / "nan", 1, extra={f"{key}.lora_B.weight": np.full((16, 4), np.nan)})
    with pytest.raises(B.BlendError, match="non-finite"):
        B.load_adapter(tmp_path / "nan")
    make_adapter(tmp_path / "rank_b", 1, extra={f"{key}.lora_B.weight": np.ones((16, 6))})     # only one half is off
    with pytest.raises(B.BlendError, match=r"lora_A \[4, 12\] and lora_B \[16, 6\], adapter_config.json gives it rank 4"):
        B.load_adapter(tmp_path / "rank_b")
    make_adapter(tmp_path / "rank_a", 1, extra={f"{key}.lora_A.weight": np.ones((6, 12))})
    with pytest.raises(B.BlendError, match=r"lora_A \[6, 12\] and lora_B \[16, 4\], adapter_config.json gives it rank 4"):
        B.load_adapter(tmp_path / "rank_a")
    conv = "base_model.model.model.conv"
    make_adapter(tmp_path / "conv", 1, extra={f"{conv}.lora_A.weight": np.ones((4, 3, 1)),
                                              f"{conv}.lora_B.weight": np.ones((5, 4, 1))})
    with pytest.raises(B.BlendError, match=r"conv.lora_A.weight has shape \[4, 3, 1\]; only linear modules"):
        B.load_adapter(tmp_path / "conv")


def test_refuses_a_file_of_mixed_dtypes_and_a_file_without_tensors(tmp_path):
    tensors = make_adapter(tmp_path / "mixed", 1)
    odd = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    write_st(tmp_path / "mixed" / "adapter_model.safetensors", tensors, "BF16", codes={odd: "F32"})
    with pytest.raises(B.BlendError, match=r"tensors of mixed dtypes \['BF16', 'F32'\]"):
        B.load_adapter(tmp_path / "mixed")
    make_adapter(tmp_path / "empty", 1)
    write_st(tmp_path / "empty" / "adapter_model.safetensors", {}, "BF16")
    with pytest.raises(B.BlendError, match="holds no tensors"):
        B.load_adapter(tmp_path / "empty")
    make_adapter(tmp_path / "bare", 1)
    (tmp_path / "bare" / "adapter_model.safetensors").unlink()
    with pytest.raises(B.BlendError, match="no adapter_model.safetensors"):
        B.load_adapter(tmp_path / "bare")


def test_refuses_modules_of_unequal_rank_or_scale(tmp_path):
    """One r and one lora_alpha are written, so a per-module rank that the patterns make uneven is refused."""
    cfg = config(r=4, alpha=8, rank_pattern={"q_proj": 2}, alpha_pattern={"q_proj": 4})       # q_proj: rank 2, scale 2
    for name, seed in (("a", 1), ("b", 2)):
        make_adapter(tmp_path / name, seed, cfg=cfg)
        path = tmp_path / name / "adapter_model.safetensors"
        tensors, _, _ = B.read_safetensors(path)
        cut = {k: (v[:2] if k.endswith("q_proj.lora_A.weight") else v[:, :2] if k.endswith("q_proj.lora_B.weight") else v)
               for k, v in tensors.items()}
        write_st(path, cut, "BF16")
    with pytest.raises(B.BlendError, match="different ranks or scales"):
        B.blend_tensors(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5)
    even_rank = config(r=4, alpha=8, alpha_pattern={"q_proj": 4})           # one rank everywhere, q_proj at scale 1
    for name, seed in (("c", 1), ("d", 2)):
        make_adapter(tmp_path / name, seed, cfg=even_rank)
    with pytest.raises(B.BlendError, match=r"blended ranks \[8\], scales \[1.0, 2.0\]"):
        B.blend_tensors(B.load_adapter(tmp_path / "c"), B.load_adapter(tmp_path / "d"), 0.5)


@pytest.mark.parametrize("t", [-0.1, 1.01, float("nan"), float("inf")])
def test_refuses_a_weight_outside_zero_to_one(pair, t):
    root, _, _ = pair
    with pytest.raises(B.BlendError, match="must lie in"):
        B.blend_tensors(B.load_adapter(root / "a"), B.load_adapter(root / "b"), t)


def test_refuses_tokenizer_files_that_differ_are_missing_or_do_not_parse(tmp_path):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "b", 2, tokenizer=b'{"version": "2.0"}')
    a, b = B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b")
    with pytest.raises(B.BlendError, match="tokenizer.json differs between the inputs"):
        B.make_blend(a, b, 0.5, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    (tmp_path / "b" / "tokenizer.json").unlink()
    with pytest.raises(B.BlendError, match="tokenizer.json is in .*a but not in .*b"):
        B.make_blend(a, b, 0.5, tmp_path / "out")
    for name in ("a", "b"):
        (tmp_path / name / "tokenizer.json").write_bytes(b'{"version": \x00\x00\x00')
    with pytest.raises(B.BlendError, match="does not parse as JSON"):
        B.make_blend(a, b, 0.5, tmp_path / "out")
    (tmp_path / "b" / "training_provenance.json").write_text('{"gpt_oss_attention_sinks": "neutralized"}')
    for name in ("a", "b"):
        (tmp_path / name / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(B.BlendError, match="training_provenance.json differs"):
        B.make_blend(a, b, 0.5, tmp_path / "out")


def test_refuses_to_replace_a_blend_without_force(pair, tmp_path):
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    B.make_blend(a, b, 0.5, tmp_path / "out")
    first = B.sha256_file(tmp_path / "out" / "adapter_model.safetensors")
    with pytest.raises(B.BlendError, match="exists"):
        B.make_blend(a, b, 0.9, tmp_path / "out")
    assert B.sha256_file(tmp_path / "out" / "adapter_model.safetensors") == first
    B.make_blend(a, b, 0.9, tmp_path / "out", force=True)
    assert json.loads((tmp_path / "out" / "blend_provenance.json").read_text())["t"] == 0.9
    assert B.sha256_file(tmp_path / "out" / "adapter_model.safetensors") != first


# --------------------------------------------------------------------------- files, provenance, manifest
def test_blend_directory_carries_tokenizer_files_and_provenance(pair, tmp_path):
    root, _, _ = pair
    prov = B.make_blend(B.load_adapter(root / "a"), B.load_adapter(root / "b"), 0.65, tmp_path / "out")
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == [
        "adapter_config.json", "adapter_model.safetensors", "blend_provenance.json", "chat_template.jinja",
        "tokenizer.json", "tokenizer_config.json", "training_provenance.json"]         # no card, no trainer state
    assert not any(p.is_symlink() for p in out.iterdir())
    for name in prov["carried_files"]:
        assert (out / name).read_bytes() == (root / "a" / name).read_bytes()
    assert prov == json.loads((out / "blend_provenance.json").read_text())
    assert prov["t"] == 0.65 and prov["weights"] == {"a": 0.35, "b": 0.65}
    for label in ("a", "b"):
        rec = prov[label]
        assert rec["path"] == str(root / label) and rec["dtype"] == "BF16" and rec["modules"] == 8
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            assert rec["files"][name]["sha256"] == B.sha256_file(root / label / name)
    for name, rec in prov["files"].items():
        assert rec == {"sha256": B.sha256_file(out / name), "bytes": (out / name).stat().st_size}
    assert prov["a"]["files"]["adapter_model.safetensors"]["sha256"] != prov["b"]["files"]["adapter_model.safetensors"]["sha256"]


def test_the_blend_is_the_same_bytes_on_a_second_run(pair, tmp_path):
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    B.make_blend(a, b, 0.8, tmp_path / "one")
    B.make_blend(a, b, 0.8, tmp_path / "two")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


def test_verify_catches_a_changed_blend_a_wrong_t_and_a_swapped_input(pair, tmp_path):
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    out = tmp_path / "out"
    B.make_blend(a, b, 0.5, out)
    report = B.verify_blend(a, b, out)
    assert report["t"] == 0.5 and report["modules"] == 8 and report["provenance_checked"] is True
    with pytest.raises(B.CheckFailed, match="records t=0.5, checked at t=0.6"):
        B.verify_blend(a, b, out, t=0.6)
    with pytest.raises(B.CheckFailed, match="input a adapter_model.safetensors is not the file"):
        B.verify_blend(b, a, out)
    tensors, _, _ = B.read_safetensors(out / "adapter_model.safetensors")
    key = "base_model.model.model.layers.1.self_attn.v_proj.lora_B.weight"
    changed = {k: v.copy() for k, v in tensors.items()}
    changed[key][0, 0] += 0.01
    B.write_safetensors(out / "adapter_model.safetensors", changed, {"format": "pt"})
    with pytest.raises(B.CheckFailed, match="adapter_model.safetensors is not the file blend_provenance.json records"):
        B.verify_blend(a, b, out)
    (out / "blend_provenance.json").unlink()            # without the record, the recomputation alone must catch it
    with pytest.raises(B.CheckFailed, match=r"1 of 8 modules differ .*layers\.1\.self_attn\.v_proj"):
        B.verify_blend(a, b, out, t=0.5)
    with pytest.raises(B.BlendError, match="give --t"):
        B.verify_blend(a, b, out)


def test_check_fails_when_the_blend_is_not_the_interpolation(pair):
    """An average of B alone at the inputs' rank is close but not the interpolation: the check must tell."""
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    near = B.Adapter(a.path, a.config, {k: B.Module(m.a, (0.5 * m.b + 0.5 * b.modules[k].b), m.rank, m.scale)
                                        for k, m in a.modules.items()}, a.dtype)
    with pytest.raises(B.CheckFailed, match="8 of 8 modules differ"):
        B.check_blend(a, b, near, 0.5)
    assert B.check_blend(a, b, a, 0.0)["worst"]["error"] == 0.0


# --------------------------------------------------------------------------- compare
def test_compare_reports_cosine_and_norms(pair):
    root, ta, tb = pair
    report = B.compare(B.load_adapter(root / "a"), B.load_adapter(root / "b"), (0.5,))
    da, db = deltas(ta, 2.0), deltas(tb, 2.0)
    assert [r["module"] for r in report["per_module"]] == sorted(da)
    for row in report["per_module"]:
        x, y = da[row["module"]], db[row["module"]]
        assert row["cosine"] == pytest.approx(float((x * y).sum() / np.linalg.norm(x) / np.linalg.norm(y)), abs=1e-12)
        assert row["norm_a"] == pytest.approx(np.linalg.norm(x)) and row["norm_b"] == pytest.approx(np.linalg.norm(y))
    flat_a, flat_b = (np.concatenate([d[m].ravel() for m in sorted(d)]) for d in (da, db))
    overall = report["overall"]
    assert overall["modules"] == 8
    assert overall["cosine"] == pytest.approx(float(flat_a @ flat_b / np.linalg.norm(flat_a) / np.linalg.norm(flat_b)))
    assert overall["norm_ratio_b_over_a"] == pytest.approx(np.linalg.norm(flat_b) / np.linalg.norm(flat_a))
    assert overall["blend_norm"]["t0.50"] == pytest.approx(np.linalg.norm(0.5 * flat_a + 0.5 * flat_b))
    cosines = [r["cosine"] for r in report["per_module"]]
    assert len(set(cosines)) == 8 and overall["module_cosine_mean"] == pytest.approx(sum(cosines) / 8, abs=1e-15)
    assert (overall["module_cosine_min"], overall["module_cosine_max"]) == (min(cosines), max(cosines))
    assert min(cosines) < overall["module_cosine_mean"] < max(cosines)
    assert set(report["by_target"]) == set(TARGETS) and report["by_target"]["q_proj"]["modules"] == LAYERS
    same = B.compare(B.load_adapter(root / "a"), B.load_adapter(root / "a"))
    assert same["overall"]["cosine"] == pytest.approx(1.0) and same["overall"]["module_cosine_min"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- the command line
def test_cli_make_writes_one_blend_per_t_and_a_manifest(pair, tmp_path):
    root, ta, tb = pair
    out = tmp_path / "blends"
    p = run_cli("make", "--a", str(root / "a"), "--b", str(root / "b"), "--t", "0.5", "--t", "0.9",
                "--out-root", str(out))
    assert p.returncode == 0, p.stderr
    printed = json.loads(p.stdout)
    assert [b["name"] for b in printed["blends"]] == ["t0.50", "t0.90"]
    assert all(b["r"] == 8 and b["lora_alpha"] == 16 and b["modules_checked"] == 8 for b in printed["blends"])
    for b in printed["blends"]:
        check = json.loads((out / b["name"] / "blend_provenance.json").read_text())["check"]
        assert b["worst_error"] == check["worst"]["error"] < 2e-7
        assert b["worst_error_as_bfloat16"] == check["worst_as_bfloat16"]["error"]
    assert printed["blends"][0]["worst_error_as_bfloat16"] == 0.0 < 1e-4 < printed["blends"][1]["worst_error_as_bfloat16"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert [b["name"] for b in manifest["blends"]] == ["t0.50", "t0.90"]
    for entry in manifest["blends"]:
        d = out / entry["name"]
        assert set(entry["files"]) == {p.name for p in d.iterdir()}
        assert all(rec["sha256"] == B.sha256_file(d / name) for name, rec in entry["files"].items())
        got, t = read_with_scale(d), entry["t"]
        da, db = deltas(ta, 2.0), deltas(tb, 2.0)
        assert all(np.allclose(got[m], (1 - t) * da[m] + t * db[m], rtol=0, atol=1e-7) for m in got)
    before = (out / "manifest.json").read_bytes()
    for order in (("0.9", "0.65"), ("0.65", "0.9")):           # the folder that exists is found before any write
        again = run_cli("make", "--a", str(root / "a"), "--b", str(root / "b"), "--t", order[0], "--t", order[1],
                        "--out-root", str(out))
        assert again.returncode == 2 and "['t0.90'] exist (pass --force" in again.stderr
        assert not (out / "t0.65").exists() and (out / "manifest.json").read_bytes() == before
    more = run_cli("make", "--a", str(root / "a"), "--b", str(root / "b"), "--t", "0.65", "--out-root", str(out))
    assert more.returncode == 0, more.stderr
    assert [b["name"] for b in json.loads((out / "manifest.json").read_text())["blends"]] == ["t0.50", "t0.65", "t0.90"]


def test_cli_verify_and_compare(pair, tmp_path):
    root, _, _ = pair
    out = tmp_path / "blends"
    assert run_cli("make", "--a", str(root / "a"), "--b", str(root / "b"), "--t", "0.8", "--out-root", str(out)).returncode == 0
    ok = run_cli("verify", "--a", str(root / "a"), "--b", str(root / "b"), "--blend", str(out / "t0.80"))
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["modules_over_tolerance"] == 0
    swapped = run_cli("verify", "--a", str(root / "b"), "--b", str(root / "a"), "--blend", str(out / "t0.80"))
    assert swapped.returncode == 1 and "is not the file the blend was made from" in swapped.stderr
    cmp_run = run_cli("compare", "--a", str(root / "a"), "--b", str(root / "b"), "--t", "0.8",
                      "--json", str(tmp_path / "cmp.json"))
    assert cmp_run.returncode == 0, cmp_run.stderr
    assert cmp_run.stdout.splitlines()[3].startswith("overall    modules   8  cosine ")
    assert "blend t0.80: norm" in cmp_run.stdout
    assert len(json.loads((tmp_path / "cmp.json").read_text())["per_module"]) == 8


def test_cli_refuses_with_status_2_and_writes_nothing(tmp_path):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "b", 2, cfg=config(base_model_name_or_path="openai/gpt-oss-20b"))
    out = tmp_path / "blends"
    p = run_cli("make", "--a", str(tmp_path / "a"), "--b", str(tmp_path / "b"), "--t", "0.5", "--out-root", str(out))
    assert p.returncode == 2 and "base_model_name_or_path differs" in p.stderr and p.stdout == ""
    assert not out.exists() or not any(out.iterdir())
    dup = run_cli("make", "--a", str(tmp_path / "a"), "--b", str(tmp_path / "a"), "--t", "0.5", "--t", "0.50",
                  "--out-root", str(out))
    assert dup.returncode == 2 and "same folder name twice" in dup.stderr and not out.exists()
    cmp_run = run_cli("compare", "--a", str(tmp_path / "a"), "--b", str(tmp_path / "b"))
    assert cmp_run.returncode == 2 and cmp_run.stdout == ""
    assert "not comparable" in cmp_run.stderr and "base_model_name_or_path differs" in cmp_run.stderr
    with pytest.raises(B.BlendError, match="not comparable"):
        B.compare(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"))


# --------------------------------------------------------------------------- the check make runs on itself
def test_make_fails_and_leaves_nothing_when_the_written_file_is_not_the_blend(pair, tmp_path, monkeypatch):
    """One module's B off by one part in 10^5 on its way to disk: make must refuse and leave no folder."""
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    key = "base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight"
    real_write = B.write_safetensors

    def off_by_a_little(path, tensors, metadata=None):
        real_write(path, {**tensors, key: (tensors[key] * np.float32(1 + 1e-5)).astype(tensors[key].dtype)}, metadata)

    monkeypatch.setattr(B, "write_safetensors", off_by_a_little)
    with pytest.raises(B.CheckFailed, match=r"1 of 8 modules differ .*layers\.1\.self_attn\.o_proj") as caught:
        B.make_blend(a, b, 0.65, tmp_path / "out")
    assert "by more than 1e-06" in str(caught.value)
    assert not (tmp_path / "out").exists() and not list(tmp_path.glob(".out*"))
    monkeypatch.undo()
    assert B.make_blend(a, b, 0.65, tmp_path / "out")["check"]["tolerance"] == 1e-6


def _scaled_blend(a: B.Adapter, b: B.Adapter, t: float, factor: float) -> B.Adapter:
    """The float64 blend of ``a`` and ``b`` with every delta multiplied by ``factor``."""
    mods = {k: B.Module(np.concatenate([m.a, b.modules[k].a]).astype(np.float64),
                        factor * np.concatenate([(1 - t) * m.b.astype(np.float64),
                                                 t * b.modules[k].b.astype(np.float64)], axis=1),
                        2 * m.rank, m.scale) for k, m in a.modules.items()}
    return B.Adapter(a.path, a.config, mods, "F64")


def test_check_tolerance_sits_between_float32_rounding_and_a_real_difference(pair):
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    assert B.TOLERANCE == 1e-6
    exact = B.check_blend(a, b, _scaled_blend(a, b, 0.65, 1.0), 0.65)
    assert exact["worst"]["error"] < 1e-15 and exact["modules"] == 8 and exact["tolerance"] == 1e-6
    close = B.check_blend(a, b, _scaled_blend(a, b, 0.65, 1 + 1e-8), 0.65)       # below float32 rounding: passes
    assert 1e-9 < close["worst"]["error"] < 1e-7 and close["modules_over_tolerance"] == 0
    with pytest.raises(B.CheckFailed, match="8 of 8 modules differ"):           # one part in 10^5: fails
        B.check_blend(a, b, _scaled_blend(a, b, 0.65, 1 + 3e-5), 0.65)
    assert B.check_blend(a, b, _scaled_blend(a, b, 0.65, 1 + 3e-5), 0.65, tolerance=1e-3)["modules_over_tolerance"] == 0


def test_check_refuses_a_blend_with_a_module_more_or_a_module_less(pair):
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    good = _scaled_blend(a, b, 0.5, 1.0)
    first = sorted(good.modules)[0]
    more = B.Adapter(good.path, good.config, {**good.modules, "base_model.model.model.extra.q_proj": good.modules[first]},
                     good.dtype)
    less = B.Adapter(good.path, good.config, {k: m for k, m in good.modules.items() if k != first}, good.dtype)
    for bad in (more, less):
        with pytest.raises(B.CheckFailed, match="its modules are not the modules of the two inputs"):
            B.check_blend(a, b, bad, 0.5)
    row = B.Module(good.modules[first].a, good.modules[first].b[:1], 8, 2.0)        # one output row: it would broadcast
    with pytest.raises(B.CheckFailed, match=r"k_proj has delta shape \[1, 12\], inputs \[6, 12\]"):
        B.check_blend(a, b, B.Adapter(good.path, good.config, {**good.modules, first: row}, good.dtype), 0.5)


# --------------------------------------------------------------------------- what a bfloat16 server makes of it
def test_as_bfloat16_rounds_to_nearest_with_ties_to_even():
    def f32(bits: int) -> np.float32:
        return np.array([bits], dtype="<u4").view("<f4")[0]

    cases = [(0x3F80_0000, 0x3F80_0000),           # 1.0 is kept
             (0x3F80_7FFF, 0x3F80_0000),           # below the half: down
             (0x3F80_8001, 0x3F81_0000),           # above the half: up
             (0x3F80_8000, 0x3F80_0000),           # the half, even below: down
             (0x3F81_8000, 0x3F82_0000),           # the half, odd below: up
             (0xBF81_8000, 0xBF82_0000),           # the same, negative
             (0x3FFF_FFFF, 0x4000_0000),           # carries into the exponent
             (0x0000_0000, 0x0000_0000)]
    got = B.as_bfloat16(np.array([f32(x) for x, _ in cases]))
    assert got.dtype == np.dtype("<f4") and [int(v) for v in got.view("<u4")] == [y for _, y in cases]
    rng = np.random.default_rng(5)
    values = np.concatenate([rng.normal(0, 1, 4000), rng.normal(0, 1e-4, 4000), rng.normal(0, 300, 4000)])
    values = values.astype("<f4").reshape(3, 4000)
    assert np.array_equal(B.as_bfloat16(values).astype(np.float64), nearest_bf16(values))
    assert not np.array_equal(B.as_bfloat16(values), stored(values, "BF16"))            # it is not truncation


def test_torch_casts_to_bfloat16_the_same_way():
    torch = pytest.importorskip("torch")
    values = np.random.default_rng(6).normal(0, 0.05, (64, 33)).astype("<f4")
    theirs = torch.from_numpy(values).to(torch.bfloat16).to(torch.float32).numpy()
    assert np.array_equal(B.as_bfloat16(values), theirs)


@pytest.mark.parametrize("t,exact", [(0.5, True), (0.65, False), (0.9, False)])
def test_provenance_records_the_error_left_after_a_bfloat16_cast(pair, tmp_path, t, exact):
    """bfloat16 inputs: the float32 file is the interpolation to float32 rounding; cast back to bfloat16, as a
    bfloat16 server holds it, the weighted B is rounded again unless the weights are powers of two."""
    root, ta, tb = pair
    prov = B.make_blend(B.load_adapter(root / "a"), B.load_adapter(root / "b"), t, tmp_path / "out")
    out, _, _ = B.read_safetensors(tmp_path / "out" / "adapter_model.safetensors")
    da, db = deltas(ta, 2.0), deltas(tb, 2.0)
    worst = ("", -1.0)
    for m in sorted(da):
        cast_b = nearest_bf16(2.0 * nearest_bf16(out[f"{m}.lora_B.weight"]))
        got = cast_b @ nearest_bf16(out[f"{m}.lora_A.weight"])
        err = np.linalg.norm(got - ((1 - t) * da[m] + t * db[m])) / ((1 - t) * np.linalg.norm(da[m]) + t * np.linalg.norm(db[m]))
        worst = max(worst, (m, float(err)), key=lambda x: x[1])
    rec = prov["check"]["worst_as_bfloat16"]
    assert rec["module"] == worst[0] and rec["error"] == pytest.approx(worst[1], rel=1e-9, abs=1e-18)
    if exact:
        assert rec["error"] == 0.0 == prov["check"]["worst"]["error"]
    else:
        assert 1e-4 < rec["error"] < 1e-2 and prov["check"]["worst"]["error"] < 2e-7
    assert B.verify_blend(B.load_adapter(root / "a"), B.load_adapter(root / "b"), tmp_path / "out")["worst_as_bfloat16"] == rec


def test_bfloat16_delta_applies_the_scale_in_bfloat16(tmp_path):
    """A scale that is not a power of two rounds B once more, the way the server multiplies it after the cast."""
    rng = np.random.default_rng(9)
    m = B.Module(rng.normal(0, 0.3, (4, 12)).astype("<f4"), rng.normal(0, 0.05, (16, 4)).astype("<f4"), 4, 1.5)
    want = nearest_bf16(np.float32(1.5) * nearest_bf16(m.b).astype("<f4")) @ nearest_bf16(m.a)
    assert np.array_equal(m.delta_as_bfloat16(), want)
    assert not np.array_equal(m.delta_as_bfloat16(), 1.5 * (nearest_bf16(m.b) @ nearest_bf16(m.a)))


# --------------------------------------------------------------------------- the serving rules, one by one
@pytest.mark.parametrize("change,max_rank,message", [
    ({"bias": "all"}, 64, "adapter bias is not supported"),
    ({"use_dora": True}, 64, "use_dora True is not supported"),
    ({"lora_bias": True}, 64, "lora_bias True is not supported"),
    ({"modules_to_save": ["lm_head"]}, 64, r"modules_to_save \['lm_head'\] is not supported"),
    ({"alora_invocation_tokens": [5]}, 64, r"alora_invocation_tokens \[5\] is not supported"),
    ({"layer_replication": [[0, 2]]}, 64, "layer_replication .* is not supported"),
    ({"use_qalora": True}, 64, "use_qalora True is not supported"),
    ({"use_bdlora": {"n": 2}}, 64, "use_bdlora .* is not supported"),
    ({"init_lora_weights": "pissa"}, 64, "init_lora_weights 'pissa' is not supported"),
    ({"target_modules": ["q_proj", "gate_proj"]}, 64, "this repository serves attention-only adapters"),
    ({"target_modules": []}, 64, r"target_modules \[\]: this repository serves"),
    ({"r": ...}, 64, "adapter_config.json lacks r$"),
    ({"lora_alpha": ...}, 64, "adapter_config.json lacks lora_alpha"),
    ({"target_modules": ...}, 64, "adapter_config.json lacks target_modules"),
    ({"r": 0}, 64, r"ranks \[0\] are not all positive integers"),
    ({"r": True}, 64, "are not all positive integers"),
    ({"rank_pattern": {"q_proj": 128}}, 64, "LoRA rank 128 is greater than max_lora_rank 64"),
    ({}, 48, r"--max-lora-rank 48 is not one of \(1, 8, 16, 32, 64, 128, 256, 320, 512\)"),
    ({}, 16, "LoRA rank 64 is greater than max_lora_rank 16"),
])
def test_serving_problems_names_each_setting_the_loader_refuses(tmp_path, change, max_rank, message):
    make_adapter(tmp_path / "a", 1, r=32)
    make_adapter(tmp_path / "b", 2, r=32)
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5, tmp_path / "out")
    assert B.serving_problems(tmp_path / "out", 64) == [] == B.serving_problems(tmp_path / "out", 128)
    rewrite_config(tmp_path / "out", **change)
    probs = B.serving_problems(tmp_path / "out", max_rank)
    assert 1 <= len(probs) <= 2, probs          # a missing r is also not a rank, rank 48 is also below 64
    assert any(re.search(message, p) for p in probs), probs


def test_serving_problems_names_tensors_the_loader_would_not_place(pair, tmp_path):
    root, _, _ = pair
    out = tmp_path / "out"
    B.make_blend(B.load_adapter(root / "a"), B.load_adapter(root / "b"), 0.5, out, max_lora_rank=8)
    assert B.serving_problems(out, 8) == []
    tensors, _, _ = B.read_safetensors(out / "adapter_model.safetensors")
    vector = "base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector"
    mlp = "base_model.model.model.layers.0.mlp.gate_proj"
    B.write_safetensors(out / "adapter_model.safetensors", {
        **tensors, vector: np.ones((16, 1), "<f4"), f"{mlp}.lora_A.weight": np.ones((8, 12), "<f4"),
        f"{mlp}.lora_B.weight": np.ones((16, 8), "<f4")})
    assert B.serving_problems(out, 8) == [
        f"{mlp}.lora_A.weight: module is not one of ('q_proj', 'k_proj', 'v_proj', 'o_proj')",
        f"{mlp}.lora_B.weight: module is not one of ('q_proj', 'k_proj', 'v_proj', 'o_proj')",
        f"{vector} is unsupported LoRA weight"]
    (out / "adapter_model.safetensors").write_bytes(b"\x01\x02")
    assert [p.split(":")[0] for p in B.serving_problems(out, 8)] == ["adapter_model.safetensors unreadable"]
    (out / "adapter_config.json").write_text("{")
    assert [p.split(":")[0] for p in B.serving_problems(out, 8)] == ["adapter_config.json unreadable"]


def test_verify_fails_a_blend_the_server_would_not_load(pair, tmp_path):
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    B.make_blend(a, b, 0.5, tmp_path / "out", max_lora_rank=8)
    assert B.verify_blend(a, b, tmp_path / "out", max_lora_rank=8)["serving"] == {"max_lora_rank": 8, "problems": []}
    with pytest.raises(B.CheckFailed, match="would not be served with --max-lora-rank 1: LoRA rank 8 is greater"):
        B.verify_blend(a, b, tmp_path / "out", max_lora_rank=1)


def test_cli_max_lora_rank_reaches_make_and_verify(tmp_path):
    make_adapter(tmp_path / "a", 1, r=8)
    make_adapter(tmp_path / "b", 2, r=8)
    pair_args = ["--a", str(tmp_path / "a"), "--b", str(tmp_path / "b")]
    out = tmp_path / "blends"
    small = run_cli("make", *pair_args, "--t", "0.5", "--out-root", str(out), "--max-lora-rank", "8")
    assert small.returncode == 1 and small.stdout == ""
    assert "would not be served with --max-lora-rank 8: LoRA rank 16 is greater than max_lora_rank 8" in small.stderr
    assert not (out / "t0.50").exists() and not list(out.glob(".t0.50*")) and not (out / "manifest.json").exists()
    fits = run_cli("make", *pair_args, "--t", "0.5", "--out-root", str(out), "--max-lora-rank", "16")
    assert fits.returncode == 0, fits.stderr
    prov = json.loads((out / "t0.50" / "blend_provenance.json").read_text())
    assert prov["serving"] == {"max_lora_rank": 16, "problems": []}
    assert run_cli("verify", *pair_args, "--blend", str(out / "t0.50"), "--max-lora-rank", "16").returncode == 0
    low = run_cli("verify", *pair_args, "--blend", str(out / "t0.50"), "--max-lora-rank", "8")
    assert low.returncode == 1 and "would not be served with --max-lora-rank 8" in low.stderr


# --------------------------------------------------------------------------- names, records, carried files
def test_blend_name_never_misstates_the_weight():
    assert [B.blend_name(t) for t in (0.0, 0.5, 0.65, 0.8, 0.9, 1.0)] == ["t0.00", "t0.50", "t0.65", "t0.80", "t0.90",
                                                                         "t1.00"]
    assert [B.blend_name(t) for t in (0.125, 0.655, 0.501, 0.499)] == ["t0.125", "t0.655", "t0.501", "t0.499"]
    for t in (0.125, 0.655, 0.65, 1 / 3):
        assert float(B.blend_name(t)[1:]) == t


def test_cli_names_a_folder_with_every_digit_of_t(pair, tmp_path):
    root, _, _ = pair
    out = tmp_path / "blends"
    p = run_cli("make", "--a", str(root / "a"), "--b", str(root / "b"), "--t", "0.125", "--t", "0.655", "--t", "0.5",
                "--out-root", str(out))
    assert p.returncode == 0, p.stderr
    assert [(b["name"], b["t"]) for b in json.loads(p.stdout)["blends"]] == [("t0.125", 0.125), ("t0.655", 0.655),
                                                                           ("t0.50", 0.5)]
    assert sorted(d.name for d in out.iterdir()) == ["manifest.json", "t0.125", "t0.50", "t0.655"]
    for entry in json.loads((out / "manifest.json").read_text())["blends"]:
        assert float(entry["name"][1:]) == entry["t"]


def test_records_hold_the_input_paths_as_given_not_resolved(pair):
    """Run beside the inputs with relative paths: no file of the blend names the machine's directories."""
    root, _, _ = pair
    p = run_cli("make", "--a", "a", "--b", "./b", "--t", "0.65", "--out-root", "blends", cwd=root)
    assert p.returncode == 0, p.stderr
    prov = json.loads((root / "blends" / "t0.65" / "blend_provenance.json").read_text())
    assert (prov["a"]["path"], prov["b"]["path"]) == ("a", "b")
    for path in [root / "blends" / "manifest.json", *(root / "blends" / "t0.65").iterdir()]:
        assert str(root).encode() not in path.read_bytes(), path
    assert json.loads(p.stdout)["blends"][0]["dir"] == "blends/t0.65"
    assert run_cli("verify", "--a", "a", "--b", "b", "--blend", "blends/t0.65", cwd=root).returncode == 0


def test_every_tokenizer_file_the_inputs_hold_is_carried(tmp_path):
    files = {"chat_template.jinja": b"{{ messages }}", "tokenizer.json": b'{"version": "1.0"}',
             "tokenizer_config.json": b"{}", "special_tokens_map.json": b'{"eos_token": "<|return|>"}',
             "added_tokens.json": b'{"<|call|>": 200012}', "vocab.json": b'{"a": 0}', "merges.txt": b"#version: 0.2\na b\n",
             "tokenizer.model": b"\x00\x01binary", "training_provenance.json": b'{"gpt_oss_attention_sinks": "live"}'}
    assert set(B.CARRIED_FILES) == set(files)
    for name, seed in (("a", 1), ("b", 2)):
        make_adapter(tmp_path / name, seed)
        for fname, body in files.items():
            (tmp_path / name / fname).write_bytes(body)
    a, b = B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b")
    prov = B.make_blend(a, b, 0.5, tmp_path / "out")
    assert sorted(prov["carried_files"]) == sorted(files)
    assert all((tmp_path / "out" / fname).read_bytes() == body for fname, body in files.items())
    for fname in files:
        kept = (tmp_path / "b" / fname).read_bytes()
        (tmp_path / "b" / fname).write_bytes(kept + b" ")
        with pytest.raises(B.BlendError, match=f"{fname} differs between the inputs"):
            B.make_blend(a, b, 0.5, tmp_path / "again")
        (tmp_path / "b" / fname).write_bytes(kept)
    assert not (tmp_path / "again").exists()


def test_anchored_pattern_keys_are_matched_against_the_name_without_the_peft_prefix(tmp_path):
    """PEFT matches rank_pattern / alpha_pattern keys against the module's name in the model, so a key anchored
    at ``model.`` applies although the tensor is stored under ``base_model.model.model.``."""
    cfg = config(r=4, alpha=99, alpha_pattern={r"^model\.layers\.\d+\.self_attn\.[qkvo]_proj": 6})
    ta = make_adapter(tmp_path / "a", 1, cfg=cfg)
    tb = make_adapter(tmp_path / "b", 2, cfg=cfg)
    a = B.load_adapter(tmp_path / "a")
    assert {m.scale for m in a.modules.values()} == {1.5}
    prov = B.make_blend(a, B.load_adapter(tmp_path / "b"), 0.5, tmp_path / "out")
    assert (prov["r"], prov["lora_alpha"], prov["scale"]) == (8, 12, 1.5)
    da, db, got = deltas(ta, 1.5), deltas(tb, 1.5), read_with_scale(tmp_path / "out")
    assert all(np.allclose(got[m], 0.5 * (da[m] + db[m]), rtol=0, atol=1e-7) for m in got)


def test_alpha_is_whole_where_the_scale_has_no_exact_float(tmp_path):
    """r 3, alpha 1: the scale 1/3 is not a float, but the blend's alpha is exactly 2."""
    cfg = config(r=3, alpha=1)
    alpha = B.blended_alpha(cfg, 3, 1 / 3, 6)
    assert alpha == 2 and isinstance(alpha, int)
    assert isinstance(B.blended_alpha(config(r=3, alpha=1.5), 3, 0.5, 6), int)          # a float alpha, whole result
    assert B.blended_alpha(config(r=4, alpha=1), 4, 0.25, 6) == 1.5
    make_adapter(tmp_path / "a", 1, r=3, cfg=cfg)
    make_adapter(tmp_path / "b", 2, r=3, cfg=cfg)
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.5, tmp_path / "out")
    out = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert (out["r"], out["lora_alpha"]) == (6, 2) and isinstance(out["lora_alpha"], int)


# --------------------------------------------------------------------------- damaged records, partial runs
@pytest.mark.parametrize("body,message", [
    ("{", "blend_provenance.json: unreadable"),
    ("[]", "not the record this tool writes \\(not an object\\)"),
    ('{"t": 0.5}', "missing or malformed: r, lora_alpha, scale, check, files, a, b"),
    ('{"t": "0.5", "r": 8, "lora_alpha": 16, "scale": 2.0, "check": {}, "files": {}, "a": {"files": {}}, '
     '"b": {"files": {"adapter_config.json": {"bytes": 3}}}}', r"missing or malformed: t, b\)$"),
])
def test_verify_reports_a_damaged_record_instead_of_raising_something_else(pair, tmp_path, body, message):
    root, _, _ = pair
    a, b = B.load_adapter(root / "a"), B.load_adapter(root / "b")
    out = tmp_path / "blends"
    B.make_blend(a, b, 0.5, out / "t0.50")
    (out / "t0.50" / "blend_provenance.json").write_text(body)
    with pytest.raises(B.CheckFailed, match=message):
        B.verify_blend(a, b, out / "t0.50")
    with pytest.raises(B.CheckFailed, match=message):
        B.verify_blend(a, b, out / "t0.50", t=0.5)             # a record that is there is never passed over
    with pytest.raises(B.CheckFailed, match=message):
        B.write_manifest(out)
    assert not (out / "manifest.json").exists()
    p = run_cli("verify", "--a", str(root / "a"), "--b", str(root / "b"), "--blend", str(out / "t0.50"))
    assert p.returncode == 1 and p.stderr.startswith("guard.blend: ") and "Traceback" not in p.stderr


def test_cli_make_refuses_an_output_root_with_a_damaged_record_before_writing(pair, tmp_path):
    root, _, _ = pair
    out = tmp_path / "blends"
    args = ["--a", str(root / "a"), "--b", str(root / "b"), "--out-root", str(out)]
    assert run_cli("make", *args, "--t", "0.5", "--t", "0.8").returncode == 0
    manifest = (out / "manifest.json").read_bytes()
    (out / "t0.50" / "blend_provenance.json").write_text("{")
    p = run_cli("make", *args, "--t", "0.9")
    assert p.returncode == 2 and "Traceback" not in p.stderr and p.stdout == ""
    assert "t0.50/blend_provenance.json: unreadable" in p.stderr and "repair or remove that folder" in p.stderr
    assert not (out / "t0.90").exists() and (out / "manifest.json").read_bytes() == manifest
    forced = run_cli("make", *args, "--t", "0.5", "--t", "0.9", "--force")       # rewriting the damaged one is the repair
    assert forced.returncode == 0, forced.stderr
    assert [b["name"] for b in json.loads((out / "manifest.json").read_text())["blends"]] == ["t0.50", "t0.80", "t0.90"]
    assert run_cli("verify", *args[:4], "--blend", str(out / "t0.50")).returncode == 0


def test_cli_force_replaces_a_blend_and_the_manifest_follows(pair, tmp_path):
    root, _, _ = pair
    out = tmp_path / "blends"
    assert run_cli("make", "--a", str(root / "a"), "--b", str(root / "b"), "--t", "0.5", "--out-root", str(out)).returncode == 0
    first = B.sha256_file(out / "t0.50" / "adapter_model.safetensors")
    swapped = ["make", "--a", str(root / "b"), "--b", str(root / "a"), "--t", "0.5", "--out-root", str(out)]
    kept = run_cli(*swapped)
    assert kept.returncode == 2 and B.sha256_file(out / "t0.50" / "adapter_model.safetensors") == first
    forced = run_cli(*swapped, "--force")
    assert forced.returncode == 0, forced.stderr
    second = B.sha256_file(out / "t0.50" / "adapter_model.safetensors")
    assert second != first and json.loads(forced.stdout)["blends"][0]["sha256"] == second
    entry = json.loads((out / "manifest.json").read_text())["blends"][0]
    assert entry["files"]["adapter_model.safetensors"]["sha256"] == second and entry["a"]["path"] == str(root / "b")


def test_manifest_lists_the_blends_written_before_a_later_one_fails(pair, tmp_path, monkeypatch, capsys):
    root, _, _ = pair
    out = tmp_path / "blends"
    real_make = B.make_blend

    def fail_at_08(a, b, t, out_dir, **kwargs):
        if t == 0.8:
            raise B.CheckFailed("the second blend is not the interpolation")
        return real_make(a, b, t, out_dir, **kwargs)

    monkeypatch.setattr(B, "make_blend", fail_at_08)
    rc = B.main(["make", "--a", str(root / "a"), "--b", str(root / "b"), "--t", "0.5", "--t", "0.8", "--t", "0.9",
                 "--out-root", str(out)])
    assert rc == 1 and "the second blend is not the interpolation" in capsys.readouterr().err
    assert sorted(d.name for d in out.iterdir()) == ["manifest.json", "t0.50"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert [b["name"] for b in manifest["blends"]] == ["t0.50"]
    assert manifest["blends"][0]["files"]["adapter_model.safetensors"]["sha256"] == B.sha256_file(
        out / "t0.50" / "adapter_model.safetensors")


# --------------------------------------------------------------------------- PEFT itself, where it is installed
def test_peft_loads_the_blend_and_merges_the_interpolated_weights(tmp_path):
    """PEFT's own loader and merge on a small model: merged weights of the blend are the interpolation."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name, (n_in, n_out) in TARGETS.items():
                setattr(self, name, torch.nn.Linear(n_in, n_out))

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer() for _ in range(LAYERS)])

    def base() -> torch.nn.Module:
        torch.manual_seed(0)
        return Net()

    def merged(adapter_dir: Path) -> dict[str, np.ndarray]:
        model = peft.PeftModel.from_pretrained(base(), str(adapter_dir)).merge_and_unload()
        return {k: v.detach().double().numpy() for k, v in model.state_dict().items() if k.endswith("_proj.weight")}

    for name, seed in (("a", 1), ("b", 2)):
        model = peft.get_peft_model(base(), peft.LoraConfig(r=4, lora_alpha=8, target_modules=list(TARGETS)))
        torch.manual_seed(seed)
        for key, param in model.named_parameters():
            if "lora_" in key:
                torch.nn.init.normal_(param, std=0.2)
        model.save_pretrained(str(tmp_path / name))
        cfg_path = tmp_path / name / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["base_model_name_or_path"] = BASE
        cfg_path.write_text(json.dumps(cfg))
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.65, tmp_path / "out")
    loaded = peft.LoraConfig.from_pretrained(str(tmp_path / "out"))
    assert (loaded.r, loaded.lora_alpha) == (8, 16)
    w0 = {k: v.double().numpy() for k, v in base().state_dict().items() if k.endswith("_proj.weight")}
    wa, wb, got = merged(tmp_path / "a"), merged(tmp_path / "b"), merged(tmp_path / "out")
    assert len(got) == LAYERS * len(TARGETS)
    for key in got:
        want = w0[key] + 0.35 * (wa[key] - w0[key]) + 0.65 * (wb[key] - w0[key])
        assert np.abs(wa[key] - wb[key]).max() > 0.01                      # the two adapters do differ
        assert np.allclose(got[key], want, rtol=0, atol=2e-6)
