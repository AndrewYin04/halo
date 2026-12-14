"""``configs/offline-grpo-wc-anchors-gptoss20b-lora.yaml``, the second run of the reward stage: the same checks as
tests/test_configs_grpo_wc.py makes of the first run's configs (keys, citations, types, Halo's own parser), what
differs from the first run's file and nothing else, and that its schedule gives every step up to the stop the
learning rate the first run had there (computed with transformers' own scheduler)."""

from __future__ import annotations

import json
import math
import subprocess

import pytest

from tests.config_fields import load_external, script_fields
from tests.test_configs import CITE, FIXTURE, _declarations, _key_lines, _lines, _load, _type_ok
from tests.test_configs_grpo_wc import (
    CPU_PY,
    HALO,
    LOW,
    ROOT,
    SCRIPT,
    _parse,
    halo_copy,  # noqa: F401 - fixture
    lib,
    needs_parser,
    pytestmark,  # noqa: F401 - skips without a Halo checkout
    tree,  # noqa: F401 - fixture
)

NAME = "offline-grpo-wc-anchors-gptoss20b-lora.yaml"
#: the first run: its learning rate (an override of LOW at launch) and the steps of its one epoch
FIRST_RUN = {"learning_rate": 3e-6, "steps": 1150, "warmup_ratio": 0.05}
SCHEDULES = """
import json, sys, torch
from transformers import get_scheduler
spec = json.loads(sys.argv[1])
out = []
for s in spec:
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=s["lr"])
    sch = get_scheduler("cosine", optimizer=opt, num_warmup_steps=s["warmup"], num_training_steps=s["steps"],
                        scheduler_specific_kwargs=s["kwargs"])
    rates = []
    for _ in range(s["read"]):
        rates.append(sch.get_last_lr()[0])
        opt.step()
        sch.step()
    out.append(rates)
print(json.dumps(out))
"""


def test_every_key_is_a_field_and_cites_its_declaration(tree):  # noqa: F811
    cfg = _load(NAME)
    fields = script_fields(tree, SCRIPT)
    assert not sorted(set(cfg) - set(fields)) and set(_key_lines(NAME)) >= set(cfg)
    decl = _declarations(tree, SCRIPT)
    gptoss = load_external(FIXTURE)["transformers.GptOssConfig"]
    bad = []
    for key, (n, comment) in _key_lines(NAME).items():
        m = CITE.search(comment)
        cited = f"{m.group(1)}:{m.group(2)}" if m else None
        want = {gptoss[key.split(".", 1)[1]].citation()} if "." in key else decl.get(key, set())
        if cited not in want:
            bad.append(f"{key} (line {n}): cites {cited}, declared at {sorted(want)}")
    assert not bad, "\n".join(bad)
    bad = [f"{k}={v!r}: {fields[k].annotation}" for k, v in cfg.items()
           if not _type_ok(v, fields[k].annotation, fields[k].choices)]
    assert not bad, "\n".join(bad)


def test_every_citation_points_at_an_existing_line():
    bad, seen = [], 0
    for n, line in enumerate(_lines(NAME), 1):
        if "#" not in line:
            continue
        for m in CITE.finditer(line.split("#", 1)[1]):
            path, a, b = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
            if path.startswith(("trl/", "transformers/")):
                continue
            f = ROOT / path if path.startswith(("configs/", "guard/")) else HALO / path
            seen += 1
            if not f.is_file():
                bad.append(f"{NAME}:{n}: {path} does not exist")
            elif not 1 <= a <= b <= len(f.read_text(encoding="utf-8", errors="replace").splitlines()):
                bad.append(f"{NAME}:{n}: {path}:{a}-{b} beyond the file")
    assert seen > 30 and not bad, "\n".join(bad)


def test_what_differs_from_the_first_runs_config():
    first, new = _load(LOW), _load(NAME)
    changed = {k: (first.get(k), new.get(k)) for k in set(first) | set(new) if first.get(k) != new.get(k)}
    cycles = new["lr_scheduler_kwargs"]["num_cycles"]
    assert changed == {
        "model_name_or_path": ("/mnt/halo/checkpoints/dpo-r6-ser/merged", "/mnt/halo/checkpoints/blend080/merged"),
        "drop_degenerate_groups": (True, False),
        "learning_rate": (1e-5, FIRST_RUN["learning_rate"]),
        "max_steps": (None, 360), "warmup_steps": (0.05, 58),
        "lr_scheduler_kwargs": (None, {"num_cycles": cycles}),
        "eval_steps": (208, 180), "save_steps": (208, 90)}
    assert new["num_train_epochs"] == 1 and new["lr_scheduler_type"] == "cosine" and new["kl_beta"] == 0.05
    assert new["advantage_method"] == "mean_center" and lib.needs_halo_patches(new)
    # the checkpoints the run leaves: 180, 270, 360, the last one at the stop
    assert [s for s in range(1, new["max_steps"] + 1) if s % new["save_steps"] == 0][1:] == [180, 270, 360]
    assert new["max_steps"] % new["eval_steps"] == 0 and "save_total_limit" not in new


def test_the_schedule_settings_are_the_first_runs_curve_cut_at_the_stop():
    c = _load(NAME)
    warmup = math.ceil(FIRST_RUN["warmup_ratio"] * FIRST_RUN["steps"])
    assert c["warmup_steps"] == warmup == 58 and isinstance(c["warmup_steps"], int)
    want = 0.5 * (c["max_steps"] - warmup) / (FIRST_RUN["steps"] - warmup)
    assert c["lr_scheduler_kwargs"] == {"num_cycles": pytest.approx(want, rel=1e-12)}


@needs_parser
def test_transformers_gives_both_runs_the_same_rate_at_every_step_to_the_stop():
    c = _load(NAME)
    read = c["max_steps"] + 1
    spec = [{"lr": FIRST_RUN["learning_rate"], "warmup": math.ceil(FIRST_RUN["warmup_ratio"] * FIRST_RUN["steps"]),
             "steps": FIRST_RUN["steps"], "kwargs": {}, "read": read},
            {"lr": c["learning_rate"], "warmup": c["warmup_steps"], "steps": c["max_steps"],
             "kwargs": c["lr_scheduler_kwargs"], "read": read},
            {"lr": c["learning_rate"], "warmup": c["warmup_steps"], "steps": c["max_steps"], "kwargs": {}, "read": read}]
    p = subprocess.run([str(CPU_PY), "-c", SCHEDULES, json.dumps(spec)], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    first, new, default = json.loads(p.stdout.splitlines()[-1])
    assert len(first) == len(new) == 361 and first[0] == 0.0 and max(first) == pytest.approx(3e-6)
    assert max(abs(a - b) for a, b in zip(first, new, strict=True)) < 1e-15
    # the first run's log gives step 360 the rate its 360th update used: 2.4718730930708083e-06
    assert new[359] == pytest.approx(2.4718730930708083e-06, rel=1e-9)
    # without num_cycles the same stop would have ended at a rate of zero
    assert default[360] == pytest.approx(0.0, abs=1e-12) and default[270] < 0.25 * new[270]


@needs_parser
def test_halos_parser_accepts_the_config_and_reads_every_value(halo_copy):  # noqa: F811
    out = _parse(halo_copy, ROOT / "configs" / NAME)
    assert out["ok"], out
    cfg = _load(NAME)
    got = {k: v for k, v in out["values"].items() if k in cfg}
    differing = {k: (cfg[k], got[k]) for k in cfg if got[k] != cfg[k] and str(got[k]) != str(cfg[k])
                 and (k, cfg[k], got[k]) != ("report_to", "none", [])}
    assert set(got) == set(cfg) and not differing, differing
    assert out["values"]["lr_scheduler_kwargs"] == cfg["lr_scheduler_kwargs"] and out["values"]["max_steps"] == 360
    assert out["values"]["drop_degenerate_groups"] is False and out["values"]["warmup_steps"] == 58


def test_the_launcher_resolves_it_without_touching_the_schedule():
    cfg = lib.resolve_config(_load(NAME), dataset="/mnt/halo/datasets/grpo-x.jsonl",
                             output_dir="/mnt/halo/checkpoints/r/output", gpu="H200")
    assert cfg["model_name_or_path"] == "/mnt/halo/checkpoints/blend080/merged" and cfg["max_steps"] == 360
    assert cfg["lr_scheduler_kwargs"] == _load(NAME)["lr_scheduler_kwargs"] and cfg["warmup_steps"] == 58
    assert cfg["dataset"].endswith("grpo-x.jsonl") and cfg["drop_degenerate_groups"] is False
    assert "lr_scheduler_kwargs" in lib.dump_config(cfg, "header")
