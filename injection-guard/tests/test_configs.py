"""The Halo configs in ``configs/``: every key exists in the dataclasses the method's Halo script parses, every
citation is right, values have the declared types, and the method choices hold.

Halo's dataclasses are read with ``ast`` from a Halo checkout ($HALO_REF_DIR, default
the Halo checkout this project sits in; the Halo-dependent tests skip without one). TRL's and transformers' classes come from
``tests/fixtures/upstream_config_fields.json``, extracted from the wheels Halo's ``uv.lock`` pins
(``tests/fixtures/make_upstream_config_fields.py``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from guard.render_check import pinned_date_template
from tests.config_fields import SourceTree, load_external, script_dataclasses, script_fields

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib

CONFIGS = ROOT / "configs"
FIXTURE = ROOT / "tests" / "fixtures" / "upstream_config_fields.json"
HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
HAVE_HALO = (HALO / "halo" / "configs" / "parser.py").is_file()
needs_halo = pytest.mark.skipif(not HAVE_HALO, reason=f"no Halo checkout at {HALO} (set HALO_REF_DIR)")

SCRIPTS = {
    "sft-gptoss20b-lora.yaml": "scripts.training.sft",
    "dpo-gptoss20b-lora.yaml": "scripts.training.preference.dpo",
    "dpo-rpo-gptoss20b-lora.yaml": "scripts.training.preference.dpo",
    "offline-grpo-gptoss20b-lora.yaml": "scripts.training.grpo.offline",
}
#: the reward stage's offline GRPO configs: their keys, citations and choices are checked by
#: tests/test_configs_grpo_wc.py (they start from a merged local checkpoint, not from the base model)
STAGE_CONFIGS = ("offline-grpo-wc-lr1e-5-gptoss20b-lora.yaml", "offline-grpo-wc-lr4e-5-gptoss20b-lora.yaml",
                 "offline-grpo-wc-anchors-gptoss20b-lora.yaml")
REEXPORTS = {
    "trl.SFTConfig": "trl.trainer.sft_config",
    "trl.DPOConfig": "trl.trainer.dpo_config",
    "trl.ModelConfig": "trl.trainer.model_config",
    "transformers.TrainingArguments": "transformers.training_args",
}
CITE = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.(?:py|md|yaml|jinja|lock)):(\d+)(?:-(\d+))?")


def _lines(name: str) -> list[str]:
    return (CONFIGS / name).read_text(encoding="utf-8").splitlines()


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def _key_lines(name: str) -> dict[str, tuple[int, str]]:
    """Top-level and nested keys -> (line number, comment). Nested keys are spelled ``parent.child``."""
    out: dict[str, tuple[int, str]] = {}
    parent = None
    for n, line in enumerate(_lines(name), 1):
        m = re.match(r"^( *)([A-Za-z_][A-Za-z0-9_]*):(.*)$", line)
        if not m:
            continue
        indent, key, rest = m.groups()
        comment = rest.split("#", 1)[1].strip() if "#" in rest else ""
        if not indent:
            parent = key
            out[key] = (n, comment)
        elif parent:
            out[f"{parent}.{key}"] = (n, comment)
    return out


@pytest.fixture(scope="module")
def patched_halo(tmp_path_factory) -> Path:
    """A copy of the Halo checkout's code with modal_jobs/guard_modal_lib.HALO_PATCHES applied, as
    modal_jobs/train.py launches it (the checkout itself is never written)."""
    if not HAVE_HALO:
        pytest.skip("no Halo checkout")
    d = tmp_path_factory.mktemp("halo-patched")
    for sub in ("halo", "scripts"):
        shutil.copytree(HALO / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
    lib.apply_halo_patches(d)
    return d


@pytest.fixture(scope="module")
def tree(patched_halo) -> SourceTree:
    return SourceTree({"halo": patched_halo, "scripts": patched_halo}, reexports=REEXPORTS,
                      external=load_external(FIXTURE))


@pytest.fixture(scope="module")
def upstream() -> dict:
    return load_external(FIXTURE)


def test_configs_present_and_parse():
    assert sorted(p.name for p in CONFIGS.glob("*.yaml")) == sorted([*SCRIPTS, *STAGE_CONFIGS])
    for name in SCRIPTS:
        cfg = _load(name)
        assert isinstance(cfg, dict) and cfg, name
        assert set(_key_lines(name)) >= set(cfg), name    # every key is on its own line, with its comment


def test_yaml_reads_the_same_under_yaml_1_2():
    """PyYAML reads YAML 1.1, Halo reads 1.2 (halo/configs/parser.py:128-130). The scalars where the two differ
    (yes/no/on/off booleans, sexagesimal and 0o/0x numbers, exponent floats without a dot) must not occur."""
    risky = re.compile(r"^(yes|no|on|off|y|n|[-+]?\d+(:\d+)+|0o[0-7]+|[-+]?\d+[eE][-+]?\d+)$", re.IGNORECASE)
    for name in SCRIPTS:
        for n, line in enumerate(_lines(name), 1):
            m = re.match(r"^\s*(?:-\s+|[A-Za-z_][A-Za-z0-9_]*:\s+)([^#]*?)\s*(#.*)?$", line)
            if m and m.group(1):
                assert not risky.match(m.group(1)), f"{name}:{n}: {m.group(1)!r}"


def test_fixture_is_labelled_and_complete(upstream):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert data["_label"].startswith("upstream config field names")
    for cls, must in [("trl.SFTConfig", {"max_length", "packing", "model_init_kwargs", "learning_rate"}),
                      ("trl.DPOConfig", {"beta", "loss_type", "max_length", "model_init_kwargs"}),
                      ("trl.ModelConfig", {"lora_r", "lora_alpha", "lora_target_modules", "attn_implementation"}),
                      ("transformers.TrainingArguments", {"output_dir", "warmup_steps", "seed", "save_steps"}),
                      ("transformers.GptOssConfig", {"router_aux_loss_coef", "output_router_logits"})]:
        assert must <= set(upstream[cls]), (cls, must - set(upstream[cls]))
    # transformers 5.24.1 dropped warmup_ratio: warmup_steps < 1 is the ratio.
    assert "warmup_ratio" not in upstream["transformers.TrainingArguments"]


@needs_halo
def test_fixture_wheels_match_halo_uv_lock():
    lock = (HALO / "uv.lock").read_text(encoding="utf-8")
    wheels = json.loads(FIXTURE.read_text(encoding="utf-8"))["wheels"]
    for whl, digest in wheels.items():
        m = re.search(re.escape(whl) + r'", hash = "sha256:([0-9a-f]{64})"', lock)
        assert m, f"{whl} not in uv.lock"
        assert m.group(1) == digest, whl


@needs_halo
@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_every_key_is_a_field_of_the_script(tree, name):
    fields = script_fields(tree, SCRIPTS[name])
    unknown = sorted(set(_load(name)) - set(fields))
    assert not unknown, f"{name}: keys no dataclass of {SCRIPTS[name]} declares: {unknown}"


@needs_halo
def test_script_dataclasses_are_the_expected_ones(tree):
    assert script_dataclasses(tree, "scripts.training.sft") == [
        "SFTScriptArguments", "SFTConfig", "ModelArguments", "ParallelismArguments"]
    assert script_dataclasses(tree, "scripts.training.preference.dpo") == [
        "DPOScriptArguments", "DPOConfig", "ModelArguments", "ParallelismArguments"]
    assert script_dataclasses(tree, "scripts.training.grpo.offline") == [
        "OfflineGRPOScriptArguments", "OfflineGRPOConfig", "ModelArguments", "ParallelismArguments"]


def _declarations(tree: SourceTree, script: str) -> dict[str, set[str]]:
    """key -> every ``file:line`` that declares it in one of the script's dataclasses."""
    out: dict[str, set[str]] = {}
    for cls in script_dataclasses(tree, script):
        for k, f in tree.init_fields(script, cls).items():
            out.setdefault(k, set()).add(f.citation())
    return out


@needs_halo
@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_each_key_cites_its_declaration(tree, upstream, name):
    """The first citation on a key's line is the line that declares the field."""
    decl = _declarations(tree, SCRIPTS[name])
    gptoss = upstream["transformers.GptOssConfig"]
    bad = []
    for key, (n, comment) in _key_lines(name).items():
        m = CITE.search(comment)
        if not m:
            bad.append(f"{key} (line {n}): no citation")
            continue
        cited = f"{m.group(1)}:{m.group(2)}"
        if "." in key:
            parent, child = key.split(".", 1)
            assert parent == "model_init_kwargs", key
            want = {gptoss[child].citation()} if child in gptoss else set()
        else:
            want = decl.get(key, set())
        if cited not in want:
            bad.append(f"{key} (line {n}): cites {cited}, declared at {sorted(want)}")
    assert not bad, "\n".join(bad)


@needs_halo
def test_every_halo_citation_points_at_an_existing_line():
    """Each ``path:line`` citation to a Halo file names a file of the checkout with that many lines."""
    bad, seen = [], 0
    for name in SCRIPTS:
        for n, line in enumerate(_lines(name), 1):
            if "#" not in line:
                continue
            for m in CITE.finditer(line.split("#", 1)[1]):
                path, a, b = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
                if path.startswith(("trl/", "transformers/")):
                    continue                     # declarations, checked against the wheel fixture above
                f = HALO / path
                seen += 1
                if not f.is_file():
                    bad.append(f"{name}:{n}: {path} does not exist")
                    continue
                count = len(f.read_text(encoding="utf-8", errors="replace").splitlines())
                if not (1 <= a <= b <= count):
                    bad.append(f"{name}:{n}: {path}:{a}-{b} beyond its {count} lines")
    assert seen > 40, seen
    assert not bad, "\n".join(bad)


def _base_types(annotation: str) -> set[str]:
    ann = annotation.replace("typing.", "")
    ann = re.sub(r"^Optional\[(.*)\]$", r"\1", ann)
    return {p.strip() for p in re.split(r"\|(?![^\[]*\])", ann) if p.strip() not in ("None", "")}


def _type_ok(value, annotation: str, choices) -> bool:
    if choices is not None:
        return value in choices
    types = _base_types(annotation)
    for t in types:
        head = t.split("[", 1)[0]
        if head == "bool" and isinstance(value, bool):
            return True
        if head == "int" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if head == "float" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if head == "str" and isinstance(value, str):
            return True
        if head in ("list", "List") and isinstance(value, list):
            inner = t[len(head) + 1:-1] if "[" in t else ""
            return not inner or all(_type_ok(v, inner, None) for v in value)
        if head in ("dict", "Dict") and isinstance(value, dict):
            return True
        if head in ("Any", "object"):
            return True
        if head.endswith("Strategy") or head.endswith("Type") or head in ("SchedulerType", "OptimizerNames"):
            return isinstance(value, str)       # enum fields take their string value
    return False


@needs_halo
@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_values_have_the_declared_types(tree, upstream, name):
    fields = script_fields(tree, SCRIPTS[name])
    bad = []
    for key, value in _load(name).items():
        f = fields[key]
        if not _type_ok(value, f.annotation, f.choices):
            bad.append(f"{key}={value!r}: {f.annotation} {f.choices or ''}")
    gptoss = upstream["transformers.GptOssConfig"]
    for key, value in (_load(name).get("model_init_kwargs") or {}).items():
        if key not in gptoss:
            bad.append(f"model_init_kwargs.{key}: not a GptOssConfig field")
        elif not _type_ok(value, gptoss[key].annotation, gptoss[key].choices):
            bad.append(f"model_init_kwargs.{key}={value!r}: {gptoss[key].annotation}")
    assert not bad, "\n".join(bad)


def test_type_check_is_not_vacuous():
    assert not _type_ok("true", "bool", None)
    assert not _type_ok(True, "int", None)
    assert not _type_ok("x", "float | None", None)
    assert not _type_ok("sum", "str", ("z_norm", "minmax"))
    assert _type_ok(["sigmoid"], "list[str]", None) and not _type_ok([1], "list[str]", None)
    assert _type_ok(1e-4, "float", None) and _type_ok(0.05, "float | int", None)


# --- method choices --------------------------------------------------------------------------------------------
def test_shared_choices():
    for name in SCRIPTS:
        c = _load(name)
        assert c["model_name_or_path"] == lib.MODEL and c["model_revision"] == lib.MODEL_REVISION, name
        assert c["use_peft"] is True and c["lora_r"] == 32 and c["lora_alpha"] == 64, name
        assert c["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"], name
        assert "lora_modules_to_save" not in c and not c.get("use_dora"), name
        assert c["chat_template"] == f"/opt/guard/{lib.HARMONY_TEMPLATE_REL}" and c["force_chat_template"] is True
        assert lib.HARMONY_TEMPLATE_REL == "guard/assets/templates/gpt-oss-harmony-pinned-date.jinja"
        assert c["reasoning_effort_field"] == "reasoning_effort" and c["tools_field"] == "tools", name
        assert c["gradient_checkpointing"] is True and c["seed"] == 42, name
        assert c["per_device_train_batch_size"] == 1, name           # one GPU
        assert lib.PLACEHOLDER in c["dataset"] and lib.PLACEHOLDER in c["output_dir"], name
        assert c["save_only_model"] is True and c["report_to"] == "none", name
        # The sinks pair must be one the table lists for Hopper.
        sinks = "reset" if c["reset_sinks"] else "live"
        assert c["attn_implementation"] == lib.ATTN[(sinks, "hopper")], name
        text = (CONFIGS / name).read_text(encoding="utf-8")
        assert "ATTENTION SINKS POLICY" in text and "Option A" in text and "Option B" in text, name


def test_sft_choices():
    c = _load("sft-gptoss20b-lora.yaml")
    assert c["model_init_kwargs"]["router_aux_loss_coef"] == 0.001
    assert c["train_on_completions_only"] is True and c["assistant_message_template"] == "<|start|>assistant"
    assert c["conversation_field"] == "prompt"
    assert c["learning_rate"] == 1e-4 and c["max_length"] > 1024 and c["packing"] is False


def test_dpo_choices():
    c = _load("dpo-gptoss20b-lora.yaml")
    assert c["model_init_kwargs"]["router_aux_loss_coef"] == 0.001
    assert c["beta"] == 0.1 and c["learning_rate"] == 5e-5 and c["loss_type"] == ["sigmoid"]
    assert c["max_length"] > 1024


def test_dpo_rpo_differs_from_dpo_only_in_the_loss():
    a, b = _load("dpo-gptoss20b-lora.yaml"), _load("dpo-rpo-gptoss20b-lora.yaml")
    assert b["loss_type"] == ["sigmoid", "sft"] and b["loss_weights"] == [1.0, 1.0]
    assert {k: v for k, v in a.items() if k not in ("loss_type",)} == \
        {k: v for k, v in b.items() if k not in ("loss_type", "loss_weights")}


def test_offline_grpo_choices():
    c = _load("offline-grpo-gptoss20b-lora.yaml")
    assert c["moe_balancing"] == "none" and "router_aux_loss_coef" not in c.get("model_init_kwargs", {})
    assert c["max_prompt_length"] > 512 and c["max_completion_length"] >= 256
    assert c["drop_degenerate_groups"] is True and 0 < c["kl_beta"] <= 0.1 and c["min_log_prob"] < 0
    assert c["advantage_method"] == "mean_center" and c["loss_type"] == "dr_grpo"
    assert lib.needs_halo_patches(c)


@needs_halo
def test_template_is_halos_and_guards_copy():
    a = (HALO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_bytes()
    b = (ROOT / "guard/assets/templates/gpt-oss-harmony.jinja").read_bytes()
    assert hashlib.sha256(a).digest() == hashlib.sha256(b).digest()
    served = (ROOT / lib.HARMONY_TEMPLATE_REL).read_text(encoding="utf-8")
    assert served == pinned_date_template(a.decode("utf-8"))


@needs_halo
def test_assistant_marker_code_is_in_the_checkout():
    """`<|start|>assistant` trains analysis + final through the segment closer, branch code the image lacks."""
    assert "segment_closer" in (HALO / "halo/data/completion_spans.py").read_text(encoding="utf-8")


@needs_halo
def test_peft_admitted_for_offline_grpo():
    text = (HALO / "human-docs/supported-matrix.md").read_text(encoding="utf-8").splitlines()
    line = text[183 - 1]
    assert "PEFT" in line or "LoRA" in line, line


@needs_halo
def test_advantage_normalization_claims(tree):
    """The ADVANTAGE NORMALIZATION comment: z_norm divides by the per-group sample std, and no offline key
    turns the scaling off (``scale_rewards`` exists only on the online config)."""
    adv = (HALO / "halo/trainers/grpo/objective/advantages.py").read_text(encoding="utf-8").splitlines()
    z = "\n".join(adv[21:26])                    # advantages.py:22-26, the lines the comment cites
    assert "np.std(rewards, ddof=1)" in z and "/ (reward_std + STD_EPS)" in z, z
    assert adv[15] == "STD_EPS = 1e-4", adv[15]
    fields = script_fields(tree, "scripts.training.grpo.offline")
    assert "scale_rewards" not in fields
    am = fields["advantage_method"]
    assert set(am.choices) == {"z_norm", "minmax", "robust", "quantile_norm", "quantile_uniform", "mean_center"}
    unpatched = SourceTree({"halo": HALO, "scripts": HALO}, reexports=REEXPORTS, external=load_external(FIXTURE))
    assert "mean_center" not in script_fields(unpatched, "scripts.training.grpo.offline")["advantage_method"].choices
    text = (CONFIGS / "offline-grpo-gptoss20b-lora.yaml").read_text(encoding="utf-8")
    assert "HALO_PATCHES" in text and "mean_center" in text
    # The line ranges the comment cites are the functions' own spans.
    spans = {n.name: (n.lineno, n.end_lineno) for n in ast.parse("\n".join(adv)).body
             if isinstance(n, ast.FunctionDef)}
    for fn, cited in [("_z_norm", "advantages.py:22-26"), ("_minmax", "(:29-33)"), ("_robust", "(:50-53)"),
                      ("group_relative_advantages", "advantages.py:169-212")]:
        assert cited in text, cited
        a, b = map(int, re.search(r"(\d+)-(\d+)", cited).groups())
        assert spans[fn] == (a, b), (fn, spans[fn], cited)
    assert "(:36-47)" in text and spans["_quantile_norm"][0] == 36 and spans["_quantile_uniform"][1] == 47


@needs_halo
@pytest.mark.parametrize("method", ["sft", "dpo", "dpo-rpo", "grpo-offline"])
def test_resolved_configs_keep_to_the_fields(tree, method):
    """What modal_jobs/train.py launches: the resolved config, plus the --max_steps override, are fields too."""
    m = lib.METHODS[method]
    script = SCRIPTS[Path(m.config).name]
    fields = script_fields(tree, script)
    for gpu in ("H100", "B200"):
        for sinks in ("reset", "live"):
            cfg = lib.resolve_config(lib.load_config(ROOT / m.config), dataset="/mnt/halo/datasets/x.jsonl",
                                     output_dir="/mnt/halo/checkpoints/r/output", gpu=gpu, sinks=sinks)
            assert set(cfg) <= set(fields), set(cfg) - set(fields)
            choices = fields["attn_implementation"].choices
            assert choices is None or cfg["attn_implementation"] in choices
    assert "max_steps" in fields
    assert (HALO / "scripts" / "training" / f"{m.halo}.py").is_file()


@needs_halo
def test_key_and_citation_checks_are_not_vacuous(tree):
    sft = script_fields(tree, "scripts.training.sft")
    assert "warmup_ratio" not in sft and "scale_rewards" not in sft and "not_a_field" not in sft
    assert "max_length" in sft and "assistant_message_template" in sft and "reset_sinks" in sft
    decl = _declarations(tree, "scripts.training.sft")
    assert decl["learning_rate"] == {"trl/trainer/sft_config.py:141"}    # SFTConfig's redeclaration wins
    assert decl["assistant_message_template"] == {"halo/configs/sft.py:47"}
    grpo = script_fields(tree, "scripts.training.grpo.offline")
    assert grpo["moe_balancing"].choices and "none" in grpo["moe_balancing"].choices
    assert "max_length" not in grpo and "beta" not in grpo
