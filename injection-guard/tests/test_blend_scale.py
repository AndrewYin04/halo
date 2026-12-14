"""guard.blend scale: an adapter's change at weight ``s`` for another base. Its delta is ``s`` times the input's on
every module; added to a base that already holds a blend it gives exactly ``W0 + (1 - t) d_a + t d_b + s d_w``; the
directory names the base it is served over, which the serving checks require; and it refuses what it cannot write."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from guard import blend as B
from tests.test_blend import BASE, LAYERS, TARGETS, config, deltas, make_adapter, read_with_scale, run_cli

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib  # noqa: E402

BLEND_BASE = "/mnt/halo/checkpoints/blend080/merged"
TRAINED_ON = "/mnt/halo/checkpoints/dpo-r6-ser/merged"


def base_weights(seed: int = 9) -> dict[str, np.ndarray]:
    """A random weight per adapted module, shaped (out, in) as the deltas are."""
    rng = np.random.default_rng(seed)
    return {f"base_model.model.model.layers.{layer}.self_attn.{name}": rng.normal(0, 1.0, (n_out, n_in))
            for layer in range(LAYERS) for name, (n_in, n_out) in TARGETS.items()}


@pytest.mark.parametrize("code", ["F64", "F32", "BF16"])
@pytest.mark.parametrize("s", [0.5, 1.0, 0.3])
def test_scaled_delta_is_s_times_the_input_on_every_module(tmp_path, code, s):
    tw = make_adapter(tmp_path / "w", 3, code=code, cfg=config(r=4, alpha=8, base_model_name_or_path=TRAINED_ON))
    prov = B.make_scaled(B.load_adapter(tmp_path / "w"), s, BLEND_BASE, tmp_path / "out")
    want = deltas(tw, 2.0)
    got = read_with_scale(tmp_path / "out")                       # read the way PEFT forms the delta
    assert set(got) == set(want) and len(got) == LAYERS * len(TARGETS)
    tol = 1e-13 if code == "F64" else 2e-7
    for m in want:
        assert np.linalg.norm(got[m] - s * want[m]) <= tol * np.linalg.norm(s * want[m]), m
    cfg = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert (cfg["r"], cfg["lora_alpha"], cfg["base_model_name_or_path"]) == (4, 8, BLEND_BASE)
    assert prov["trained_on_base"] == TRAINED_ON and prov["base"] == BLEND_BASE and prov["s"] == s
    assert prov["check"]["modules"] == 8 and prov["check"]["modules_over_tolerance"] == 0
    # A is the input's, bit for bit; only B moves
    a_in, _, _ = B.read_safetensors(tmp_path / "w" / "adapter_model.safetensors")
    a_out, _, _ = B.read_safetensors(tmp_path / "out" / "adapter_model.safetensors")
    for name in a_in:
        if ".lora_A." in name:
            assert np.array_equal(a_in[name].astype(np.float64), a_out[name].astype(np.float64)), name
        elif s in (0.5, 1.0):                                     # a power of two scales a float without rounding
            assert np.array_equal(s * a_in[name].astype(np.float64), a_out[name].astype(np.float64)), name


@pytest.mark.parametrize(("t", "s"), [(0.8, 0.5), (0.8, 1.0), (0.65, 0.25)])
def test_over_a_merged_blend_the_weights_are_the_three_term_sum(tmp_path, t, s):
    """The model the candidates are: merged blend plus the scaled adapter, against the sum computed directly from
    the three inputs' raw tensors."""
    ta = make_adapter(tmp_path / "a", 1, code="F64")
    tb = make_adapter(tmp_path / "b", 2, code="F64")
    tw = make_adapter(tmp_path / "w", 3, code="F64", cfg=config(r=4, alpha=8, base_model_name_or_path=TRAINED_ON))
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), t, tmp_path / "blend")
    B.make_scaled(B.load_adapter(tmp_path / "w"), s, BLEND_BASE, tmp_path / "scaled")
    w0 = base_weights()
    merged = {m: w0[m] + d for m, d in read_with_scale(tmp_path / "blend").items()}         # the merged blend
    final = {m: merged[m] + d for m, d in read_with_scale(tmp_path / "scaled").items()}     # + the scaled adapter
    da, db, dw = deltas(ta, 2.0), deltas(tb, 2.0), deltas(tw, 2.0)
    for m in w0:
        direct = w0[m] + (1 - t) * da[m] + t * db[m] + s * dw[m]
        assert np.abs(final[m] - direct).max() < 1e-13, m
        assert np.abs(final[m] - merged[m]).max() > 1e-4          # and the adapter does move the weights


def test_the_serving_checks_take_it_over_the_new_base_and_refuse_the_input_there(tmp_path):
    make_adapter(tmp_path / "w", 3, cfg=config(r=4, alpha=8, base_model_name_or_path=TRAINED_ON))
    B.make_scaled(B.load_adapter(tmp_path / "w"), 0.5, BLEND_BASE + "/", tmp_path / "out")
    errors, warnings = lib.adapter_problems(tmp_path / "out", base_dir=BLEND_BASE)
    assert errors == [] and warnings == []                        # the sinks record travels with it
    errors, _ = lib.adapter_problems(tmp_path / "w", base_dir=BLEND_BASE)
    assert len(errors) == 1 and "not the served base" in errors[0]
    assert lib.adapter_rank(tmp_path / "out") == 4 and B.serving_problems(tmp_path / "out", 8) == []
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "adapter_config.json", "adapter_model.safetensors", "chat_template.jinja", "scale_provenance.json",
        "tokenizer.json", "tokenizer_config.json", "training_provenance.json"]


def test_check_fails_on_a_file_that_is_not_s_times_the_input(tmp_path):
    make_adapter(tmp_path / "w", 3, code="F32")
    adapter = B.load_adapter(tmp_path / "w")
    B.make_scaled(adapter, 0.5, BLEND_BASE, tmp_path / "half")
    half = B.load_adapter(tmp_path / "half")
    assert B.check_scaled(adapter, half, 0.5)["worst"]["error"] < 1e-7
    with pytest.raises(B.CheckFailed, match="8 of 8 modules differ from 1.0 x"):
        B.check_scaled(adapter, half, 1.0)
    with pytest.raises(B.CheckFailed, match="8 of 8 modules differ from 0.5 x"):
        B.check_scaled(adapter, adapter, 0.5)
    make_adapter(tmp_path / "other", 4, code="F32")                # another adapter of the same shape
    with pytest.raises(B.CheckFailed, match="modules differ"):
        B.check_scaled(adapter, B.load_adapter(tmp_path / "other"), 1.0)


def test_cli_writes_one_directory_per_weight_and_refuses_bad_input(tmp_path):
    make_adapter(tmp_path / "w", 3, cfg=config(r=4, alpha=8, base_model_name_or_path=TRAINED_ON))
    common = ("--adapter", str(tmp_path / "w"), "--base", BLEND_BASE, "--out-root", str(tmp_path / "out"))
    p = run_cli("scale", *common, "--s", "0.5", "--s", "1.0")
    assert p.returncode == 0, p.stderr
    made = json.loads(p.stdout)["scaled"]
    assert [(m["name"], m["s"], m["base"], m["trained_on_base"]) for m in made] == [
        ("s0.50", 0.5, BLEND_BASE, TRAINED_ON), ("s1.00", 1.0, BLEND_BASE, TRAINED_ON)]
    assert made[0]["delta_norm"] == pytest.approx(0.5 * made[1]["delta_norm"], rel=1e-9) and made[1]["delta_norm"] > 0
    prov = json.loads((tmp_path / "out" / "s0.50" / "scale_provenance.json").read_text())
    assert prov["input"]["files"]["adapter_model.safetensors"]["sha256"] == B.sha256_file(
        tmp_path / "w" / "adapter_model.safetensors")
    assert prov["files"]["adapter_model.safetensors"]["sha256"] == made[0]["sha256"]
    # at s = 1 the weights are the input's; the directory differs in the base it names
    one, _, _ = B.read_safetensors(tmp_path / "out" / "s1.00" / "adapter_model.safetensors")
    src, _, _ = B.read_safetensors(tmp_path / "w" / "adapter_model.safetensors")
    assert all(np.array_equal(one[k], src[k].astype(np.float32)) for k in src)
    p = run_cli("scale", *common, "--s", "0.5")
    assert p.returncode == 2 and "exist (pass --force" in p.stderr
    assert run_cli("scale", *common, "--s", "0.5", "--force").returncode == 0
    for bad in ("0", "-0.5", "nan", "inf"):
        p = run_cli("scale", *common, f"--s={bad}", "--force")
        assert p.returncode == 2 and "positive number" in p.stderr, bad
    p = run_cli("scale", *common, "--s", "0.5", "--s", "0.50", "--force")
    assert p.returncode == 2 and "same folder name twice" in p.stderr
    p = run_cli("scale", "--adapter", str(tmp_path / "w"), "--base", "", "--out-root", str(tmp_path / "o2"), "--s", "1")
    assert p.returncode == 2 and not (tmp_path / "o2").exists()


def test_scale_refuses_an_adapter_that_is_more_than_b_times_a(tmp_path):
    make_adapter(tmp_path / "dora", 3, cfg=config(use_dora=True))
    p = run_cli("scale", "--adapter", str(tmp_path / "dora"), "--base", BASE, "--out-root", str(tmp_path / "o"),
                "--s", "0.5")
    assert p.returncode == 2 and "use_dora" in p.stderr and not (tmp_path / "o").exists()
    make_adapter(tmp_path / "pat", 3, cfg=config(alpha_pattern={"q_proj": 16}))
    p = run_cli("scale", "--adapter", str(tmp_path / "pat"), "--base", BASE, "--out-root", str(tmp_path / "o"),
                "--s", "0.5")
    assert p.returncode == 2 and "different ranks or scales" in p.stderr


# --------------------------------------------------------------------------- PEFT itself, where it is installed
def test_peft_merges_the_scaled_adapter_over_the_merged_blend_into_the_three_term_sum(tmp_path):
    """PEFT's own loader and merge on a small model, in the order the jobs use: the blend merged into the base, then
    the scaled adapter (trained on another merged model) merged into that."""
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
        return Net().double()

    def weights(model) -> dict[str, np.ndarray]:
        return {k: v.detach().double().numpy() for k, v in model.state_dict().items() if k.endswith("_proj.weight")}

    def merge(model, adapter_dir: Path):
        return peft.PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()

    def train(name: str, seed: int, on, named_base: str) -> None:
        model = peft.get_peft_model(on, peft.LoraConfig(r=4, lora_alpha=8, target_modules=list(TARGETS)))
        torch.manual_seed(seed)
        for key, param in model.named_parameters():
            if "lora_" in key:
                torch.nn.init.normal_(param, std=0.2)
        model.save_pretrained(str(tmp_path / name))
        cfg_path = tmp_path / name / "adapter_config.json"
        cfg_path.write_text(json.dumps({**json.loads(cfg_path.read_text()), "base_model_name_or_path": named_base}))

    train("a", 1, base(), BASE)
    train("b", 2, base(), BASE)
    train("w", 3, merge(base(), tmp_path / "b"), TRAINED_ON)       # fitted on base + b, as the reward adapter was
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.8, tmp_path / "blend")
    w0 = weights(base())
    da = {k: v - w0[k] for k, v in weights(merge(base(), tmp_path / "a")).items()}
    db = {k: v - w0[k] for k, v in weights(merge(base(), tmp_path / "b")).items()}
    on_b = weights(merge(base(), tmp_path / "b"))
    dw = {k: v - on_b[k] for k, v in weights(merge(merge(base(), tmp_path / "b"), tmp_path / "w")).items()}
    for s in (0.5, 1.0):
        B.make_scaled(B.load_adapter(tmp_path / "w"), s, BLEND_BASE, tmp_path / f"s{s}")
        loaded = peft.LoraConfig.from_pretrained(str(tmp_path / f"s{s}"))
        assert (loaded.r, loaded.lora_alpha, loaded.base_model_name_or_path) == (4, 8, BLEND_BASE)
        got = weights(merge(merge(base(), tmp_path / "blend"), tmp_path / f"s{s}"))
        assert len(got) == LAYERS * len(TARGETS)
        for key in got:
            want = w0[key] + 0.2 * da[key] + 0.8 * db[key] + s * dw[key]
            assert np.abs(dw[key]).max() > 0.01
            assert np.allclose(got[key], want, rtol=0, atol=2e-6), key


# --------------------------------------------------------------------------- sum: the form that is merged
def test_sum_is_the_weighted_sum_of_the_terms_and_equals_scale_over_the_merged_blend(tmp_path):
    ta = make_adapter(tmp_path / "a", 1, code="F64")
    tb = make_adapter(tmp_path / "b", 2, code="F64")
    tw = make_adapter(tmp_path / "w", 3, code="F64", cfg=config(r=4, alpha=8, base_model_name_or_path=TRAINED_ON))
    B.make_blend(B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "b"), 0.8, tmp_path / "blend")
    blend, w = B.load_adapter(tmp_path / "blend"), B.load_adapter(tmp_path / "w")
    prov = B.make_sum([(1.0, blend), (0.5, w)], BASE, tmp_path / "sum")
    cfg = json.loads((tmp_path / "sum" / "adapter_config.json").read_text())
    assert (cfg["r"], cfg["lora_alpha"], cfg["base_model_name_or_path"]) == (12, 24, BASE) and prov["scale"] == 2.0
    assert [t["base_model_name_or_path"] for t in prov["terms"]] == [BASE, TRAINED_ON]
    got = read_with_scale(tmp_path / "sum")
    da, db, dw = deltas(ta, 2.0), deltas(tb, 2.0), deltas(tw, 2.0)
    B.make_scaled(w, 0.5, BLEND_BASE, tmp_path / "scaled")
    w0 = base_weights()
    over_blend = {m: w0[m] + read_with_scale(tmp_path / "blend")[m] + d
                  for m, d in read_with_scale(tmp_path / "scaled").items()}
    for m in w0:
        direct = 0.2 * da[m] + 0.8 * db[m] + 0.5 * dw[m]
        assert np.abs(got[m] - direct).max() < 1e-13, m
        assert np.abs((w0[m] + got[m]) - over_blend[m]).max() < 1e-13, m      # the two forms are one model
    errors, _ = lib.adapter_problems(tmp_path / "sum", base_dir=BASE)
    assert errors == [] and lib.lora_rank_flag(lib.adapter_rank(tmp_path / "sum")) == 16


def test_sum_from_bfloat16_inputs_stays_within_float32_of_the_sum(tmp_path):
    ta = make_adapter(tmp_path / "a", 1)
    tw = make_adapter(tmp_path / "w", 3, r=2, cfg=config(r=2, alpha=4, base_model_name_or_path=TRAINED_ON))
    prov = B.make_sum([(1.0, B.load_adapter(tmp_path / "a")), (0.3, B.load_adapter(tmp_path / "w"))], BASE,
                      tmp_path / "sum")
    got, da, dw = read_with_scale(tmp_path / "sum"), deltas(ta, 2.0), deltas(tw, 2.0)
    assert prov["r"] == 6 and prov["lora_alpha"] == 12
    for m in got:
        want = da[m] + 0.3 * dw[m]
        assert np.linalg.norm(got[m] - want) <= 2e-7 * (np.linalg.norm(da[m]) + 0.3 * np.linalg.norm(dw[m])), m


def test_check_sum_fails_on_other_weights(tmp_path):
    make_adapter(tmp_path / "a", 1, code="F32")
    make_adapter(tmp_path / "w", 3, code="F32")
    a, w = B.load_adapter(tmp_path / "a"), B.load_adapter(tmp_path / "w")
    B.make_sum([(1.0, a), (0.5, w)], BASE, tmp_path / "sum")
    written = B.load_adapter(tmp_path / "sum")
    assert B.check_sum([(1.0, a), (0.5, w)], written)["modules_over_tolerance"] == 0
    for other in ([(1.0, a), (1.0, w)], [(0.5, a), (0.5, w)], [(1.0, w), (0.5, a)]):
        with pytest.raises(B.CheckFailed, match="differ from the weighted sum"):
            B.check_sum(other, written)


def test_sum_cli_and_what_it_refuses(tmp_path):
    make_adapter(tmp_path / "a", 1)
    make_adapter(tmp_path / "w", 3, cfg=config(r=4, alpha=8, base_model_name_or_path=TRAINED_ON))
    args = ("sum", "--term", f"1.0={tmp_path / 'a'}", "--term", f"0.5={tmp_path / 'w'}", "--base", BASE)
    p = run_cli(*args, "--out", str(tmp_path / "sum"))
    assert p.returncode == 0, p.stderr
    made = json.loads(p.stdout)["sum"]
    assert (made["r"], made["lora_alpha"], made["scale"], made["modules_checked"]) == (8, 16, 2.0, 8)
    assert [t["weight"] for t in made["terms"]] == [1.0, 0.5] and made["worst_error"] < 1e-6
    assert (tmp_path / "sum" / "sum_provenance.json").is_file()
    p = run_cli(*args, "--out", str(tmp_path / "sum"))
    assert p.returncode == 2 and "exists (pass --force" in p.stderr
    p = run_cli("sum", "--term", f"1.0={tmp_path / 'a'}", "--base", BASE, "--out", str(tmp_path / "one"))
    assert p.returncode == 2 and "two terms or more" in p.stderr
    p = run_cli("sum", "--term", str(tmp_path / "a"), "--term", f"0.5={tmp_path / 'w'}", "--base", BASE,
                "--out", str(tmp_path / "bad"))
    assert p.returncode == 2 and "WEIGHT=ADAPTER_DIR" in p.stderr
    make_adapter(tmp_path / "scale4", 5, cfg=config(r=4, alpha=16))
    p = run_cli("sum", "--term", f"1.0={tmp_path / 'a'}", "--term", f"0.5={tmp_path / 'scale4'}", "--base", BASE,
                "--out", str(tmp_path / "bad"))
    assert p.returncode == 2 and "different scales" in p.stderr
    make_adapter(tmp_path / "fewer", 6, targets={"q_proj": TARGETS["q_proj"]},
                 cfg=config(target_modules=["q_proj"]))
    p = run_cli("sum", "--term", f"1.0={tmp_path / 'a'}", "--term", f"0.5={tmp_path / 'fewer'}", "--base", BASE,
                "--out", str(tmp_path / "bad"))
    assert p.returncode == 2 and "target_modules differs" in p.stderr and not (tmp_path / "bad").exists()
    make_adapter(tmp_path / "tok", 7, tokenizer=b'{"version": "2.0"}')
    p = run_cli("sum", "--term", f"1.0={tmp_path / 'a'}", "--term", f"0.5={tmp_path / 'tok'}", "--base", BASE,
                "--out", str(tmp_path / "bad"))
    assert p.returncode == 2 and "tokenizer.json differs" in p.stderr
