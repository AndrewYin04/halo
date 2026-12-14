"""The two offline GRPO configs of the reward stage (``configs/offline-grpo-wc-*.yaml``): every key is a field Halo's
offline GRPO script parses, every citation is right, the values are the stage's choices, and Halo's own parser
accepts them and refuses a key or a choice it does not know, here, before a GPU is rented.

The first part reads Halo's dataclasses from source, as tests/test_configs.py does. The second part runs Halo's
``HaloArgumentParser`` itself in an interpreter that can import Halo ($HALO_CPU_PYTHON, default
``~/.venvs/halo-cpu312/bin/python``) and skips without one. ``advantage_method: mean_center`` is checked against a
copy of the checkout that has it: as it is when the checkout declares the method, else with the launch-time change
applied.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.config_fields import SourceTree, load_external, script_fields
from tests.test_configs import CITE, FIXTURE, REEXPORTS, _declarations, _key_lines, _lines, _load, _type_ok

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib

HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
HAVE_HALO = (HALO / "halo" / "configs" / "parser.py").is_file()
CPU_PY = Path(os.environ.get("HALO_CPU_PYTHON", os.path.expanduser("~/.venvs/halo-cpu312/bin/python")))
DRIVER = ROOT / "tests" / "fixtures" / "halo_config_driver.py"
SCRIPT = "scripts.training.grpo.offline"
LOW, HIGH = "offline-grpo-wc-lr1e-5-gptoss20b-lora.yaml", "offline-grpo-wc-lr4e-5-gptoss20b-lora.yaml"
NAMES = (LOW, HIGH)
BASE = "offline-grpo-gptoss20b-lora.yaml"
ADVANTAGES = "halo/trainers/grpo/objective/advantages.py"
pytestmark = pytest.mark.skipif(not HAVE_HALO, reason=f"no Halo checkout at {HALO} (set HALO_REF_DIR)")


@pytest.fixture(scope="module")
def halo_copy(tmp_path_factory) -> Path:
    """Halo's code with ``mean_center`` (see the module docstring); the checkout itself is never written."""
    d = tmp_path_factory.mktemp("halo")
    for sub in ("halo", "scripts"):
        shutil.copytree(HALO / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
    if '"mean_center"' not in (d / ADVANTAGES).read_text(encoding="utf-8"):
        lib.apply_halo_patches(d)
    return d


@pytest.fixture(scope="module")
def tree(halo_copy) -> SourceTree:
    return SourceTree({"halo": halo_copy, "scripts": halo_copy}, reexports=REEXPORTS, external=load_external(FIXTURE))


# --------------------------------------------------------------------------- keys, citations, types (from source)
@pytest.mark.parametrize("name", NAMES)
def test_every_key_is_a_field_of_the_offline_grpo_script(tree, name):
    cfg = _load(name)
    fields = script_fields(tree, SCRIPT)
    assert not sorted(set(cfg) - set(fields))
    assert set(_key_lines(name)) >= set(cfg)                       # every key on its own line, with its comment


def test_the_key_check_is_not_vacuous(tree):
    fields = script_fields(tree, SCRIPT)
    for unknown in ("advantage_normalization", "scale_rewards", "max_length", "beta", "save_step", "min_logprob"):
        assert unknown not in fields
    assert "mean_center" in fields["advantage_method"].choices and "initial_min_log_prob" in fields


@pytest.mark.parametrize("name", NAMES)
def test_each_key_cites_its_declaration(tree, name):
    decl = _declarations(tree, SCRIPT)
    gptoss = load_external(FIXTURE)["transformers.GptOssConfig"]
    bad = []
    for key, (n, comment) in _key_lines(name).items():
        m = CITE.search(comment)
        cited = f"{m.group(1)}:{m.group(2)}" if m else None
        want = {gptoss[key.split(".", 1)[1]].citation()} if "." in key else decl.get(key, set())
        if cited not in want:
            bad.append(f"{key} (line {n}): cites {cited}, declared at {sorted(want)}")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("name", NAMES)
def test_every_citation_points_at_an_existing_line(name):
    bad, seen = [], 0
    for n, line in enumerate(_lines(name), 1):
        if "#" not in line:
            continue
        for m in CITE.finditer(line.split("#", 1)[1]):
            path, a, b = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
            if path.startswith(("trl/", "transformers/")):
                continue
            f = ROOT / path if path.startswith(("configs/", "guard/")) else HALO / path
            seen += 1
            if not f.is_file():
                bad.append(f"{name}:{n}: {path} does not exist")
            elif not 1 <= a <= b <= len(f.read_text(encoding="utf-8", errors="replace").splitlines()):
                bad.append(f"{name}:{n}: {path}:{a}-{b} beyond the file")
    assert seen > 30 and not bad, "\n".join(bad)


@pytest.mark.parametrize("name", NAMES)
def test_values_have_the_declared_types_and_read_the_same_under_yaml_1_2(tree, name):
    fields = script_fields(tree, SCRIPT)
    bad = [f"{k}={v!r}: {fields[k].annotation}" for k, v in _load(name).items()
           if not _type_ok(v, fields[k].annotation, fields[k].choices)]
    assert not bad, "\n".join(bad)
    risky = re.compile(r"^(yes|no|on|off|y|n|[-+]?\d+(:\d+)+|0o[0-7]+|[-+]?\d+[eE][-+]?\d+)$", re.IGNORECASE)
    for n, line in enumerate(_lines(name), 1):
        m = re.match(r"^\s*(?:-\s+|[A-Za-z_][A-Za-z0-9_]*:\s+)([^#]*?)\s*(#.*)?$", line)
        assert not (m and m.group(1) and risky.match(m.group(1))), f"{name}:{n}"


# --------------------------------------------------------------------------- the stage's choices
@pytest.mark.parametrize("name", NAMES)
def test_objective_is_the_stages(name):
    c = _load(name)
    assert c["policy_gradient_formulation"] == "reinforce" and c["loss_type"] == "dapo"
    assert c["min_log_prob"] == -5.0 and "initial_min_log_prob" not in c
    assert c["advantage_method"] == "mean_center" and c["best_completion_emphasis"] == 0.0
    assert c["kl_beta"] == 0.05 and c["drop_degenerate_groups"] is True
    assert c["num_train_epochs"] == 1 and c["per_device_train_batch_size"] == 1
    assert c["gradient_accumulation_steps"] == 16
    assert c["use_chunked_grpo_logprobs"] is True and c["moe_balancing"] == "none"
    assert c["reset_sinks"] is False and c["attn_implementation"] == lib.ATTN[("live", "hopper")]


@pytest.mark.parametrize("name", NAMES)
def test_start_checkpoint_adapter_and_template(name):
    c = _load(name)
    assert c["model_name_or_path"] == "/mnt/halo/checkpoints/dpo-r6-ser/merged" and "model_revision" not in c
    assert c["use_peft"] is True and (c["lora_r"], c["lora_alpha"]) == (32, 64)
    assert c["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert c["chat_template"] == f"/opt/guard/{lib.HARMONY_TEMPLATE_REL}" and c["force_chat_template"] is True
    assert c["tools_field"] == "tools" and c["reasoning_effort_field"] == "reasoning_effort"
    assert lib.PLACEHOLDER in c["dataset"] and lib.PLACEHOLDER in c["output_dir"]
    assert c["remove_unused_columns"] is False and c["save_only_model"] is True and c["report_to"] == "none"


@pytest.mark.parametrize("name", NAMES)
def test_lengths_and_checkpoints(name):
    c = _load(name)
    # the completion cap is the builder's generated-token cap plus room for the harmony frame; nothing is cut
    assert c["max_completion_length"] == 2048 + 64 and c["max_prompt_length"] == 1012 + 64
    # a checkpoint per quarter of the run, all kept: the value written is the formula in the file's comment for
    # 14,000 completions
    steps = math.ceil(0.95 * 14000 / (c["per_device_train_batch_size"] * c["gradient_accumulation_steps"]))
    assert c["save_steps"] == math.ceil(steps / 4) == 208 == c["eval_steps"]
    assert c["save_strategy"] == "steps" and "save_total_limit" not in c


def test_the_two_files_differ_in_the_learning_rate_only():
    low, high = _load(LOW), _load(HIGH)
    assert (low["learning_rate"], high["learning_rate"]) == (1e-5, 4e-5)
    assert {k: v for k, v in low.items() if k != "learning_rate"} == {k: v for k, v in high.items()
                                                                     if k != "learning_rate"}
    differing = [(a, b) for a, b in zip(_lines(LOW), _lines(HIGH), strict=True) if a != b]
    assert len(differing) == 2 and all("earning rate" in a or a.startswith("learning_rate:") for a, _ in differing)


def test_what_changed_from_the_first_offline_grpo_config():
    base, new = _load(BASE), _load(LOW)
    changed = {k for k in set(base) | set(new) if base.get(k) != new.get(k)}
    assert changed == {"model_name_or_path", "model_revision", "policy_gradient_formulation", "loss_type",
                       "min_log_prob", "initial_min_log_prob", "max_prompt_length", "max_completion_length",
                       "learning_rate", "eval_steps", "save_steps", "save_total_limit"}


# --------------------------------------------------------------------------- Halo's own parser
def _can_parse() -> bool:
    if not CPU_PY.is_file():
        return False
    return subprocess.run([str(CPU_PY), "-c", "import torch, transformers, trl, datasets"], capture_output=True,
                          timeout=300).returncode == 0


needs_parser = pytest.mark.skipif(not _can_parse(), reason="needs an interpreter with Halo's libraries "
                                                           "($HALO_CPU_PYTHON)")
CPU = ["--use_cpu=true", "--bf16=false"]


def _parse(halo_root: Path, config: Path, *overrides: str) -> dict:
    p = subprocess.run([str(CPU_PY), str(DRIVER), str(halo_root), str(config), *CPU, *overrides],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    lines = [x for x in p.stdout.splitlines() if x.startswith("{")]
    assert lines, p.stderr[-3000:]
    out = json.loads(lines[-1])
    assert (p.returncode == 0) == out["ok"]
    return out


def _edited(tmp_path: Path, name: str, **changes) -> Path:
    cfg = _load(name)
    cfg.update(changes)                                           # a None value is written as an explicit null
    path = tmp_path / "edited.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@needs_parser
@pytest.mark.parametrize("name", NAMES)
def test_halos_parser_accepts_the_config_and_reads_every_value(halo_copy, name):
    out = _parse(halo_copy, ROOT / "configs" / name)
    assert out["ok"], out
    cfg = _load(name)
    got = {k: v for k, v in out["values"].items() if k in cfg}
    assert set(got) == set(cfg)
    # report_to: none is TrainingArguments' spelling of "no reporting", which it keeps as an empty list
    differing = {k: (cfg[k], got[k]) for k in cfg if got[k] != cfg[k] and str(got[k]) != str(cfg[k])
                 and (k, cfg[k], got[k]) != ("report_to", "none", [])}
    assert not differing, differing
    assert out["values"]["advantage_method"] == "mean_center" and out["values"]["min_log_prob"] == -5.0


@needs_parser
def test_halos_parser_takes_the_launch_overrides(halo_copy):
    out = _parse(halo_copy, ROOT / "configs" / HIGH, "--save_steps=260", "--eval_steps=260", "--max_prompt_length=1100")
    assert out["ok"] and (out["values"]["save_steps"], out["values"]["eval_steps"]) == (260, 260)
    assert out["values"]["max_prompt_length"] == 1100 and out["values"]["learning_rate"] == 4e-5


@needs_parser
@pytest.mark.parametrize(("changes", "named"), [
    ({"advantage_normalization": "none"}, "advantage_normalization"),       # a key Halo does not have
    ({"scale_rewards": "none"}, "scale_rewards"),                            # a key of the online trainers only
    ({"advantage_method": "mean_centre"}, "advantage_method"),               # a choice Halo does not have
    ({"loss_type": "bnpo"}, "loss_type"),                                    # a retired choice
    ({"min_log_prob": 0.5}, "min_log_prob"),                                 # a log-probability floor above 0
    ({"min_log_prob": None, "initial_min_log_prob": -0.5}, "initial_min_log_prob")])
def test_halos_parser_refuses_what_it_does_not_know(halo_copy, tmp_path, changes, named):
    out = _parse(halo_copy, _edited(tmp_path, LOW, **changes))
    assert not out["ok"] and named in out["error"], out


@needs_parser
def test_halos_parser_refuses_mean_center_where_the_checkout_lacks_it(halo_copy, tmp_path):
    """The config needs Halo's code with the method: Halo as published refuses it at parse time."""
    plain = tmp_path / "halo"
    for sub in ("halo", "scripts"):
        shutil.copytree(halo_copy / sub, plain / sub, ignore=shutil.ignore_patterns("__pycache__"))
    cfg = plain / "halo/configs/grpo_offline.py"
    text = cfg.read_text(encoding="utf-8")
    assert text.count(', "mean_center"]') == 1
    cfg.write_text(text.replace(', "mean_center"]', "]"), encoding="utf-8")
    out = _parse(plain, ROOT / "configs" / LOW)
    assert not out["ok"] and "advantage_method" in out["error"] and "mean_center" in out["error"]
