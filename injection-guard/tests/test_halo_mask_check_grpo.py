"""guard.halo_mask_check --format grpo: which tokens an offline GRPO row trains, what the check refuses, and the
token-count comparison by reply shape.

The first part drives the check's own logic with a small tokenizer (one id per special token, one per character) and
guard's render of the pinned template, so it needs nothing but jinja2. The second part runs the command itself with
Halo's code (``tokenize_offline_grpo_rows`` and the trainer's collator) and the real gpt-oss tokenizer, in an
interpreter that can import Halo ($HALO_CPU_PYTHON, default ``~/.venvs/halo-cpu312/bin/python``); it skips without
one. The rows come from guard.build grpo on synthetic samples scored by the real scorers.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from guard import callpairs as C
from guard import halo_mask_check as M
from guard import render_check as RC
from guard.datafiles import read_jsonl
from guard.gen import make_items
from guard.reward import group_advantages
from tests.fixtures import callpairs_oracle as O
from tests.test_build import good, mk, resp, words
from tests.test_build_grpo_rewards import cp, run_grpo

ROOT = Path(__file__).resolve().parents[1]
HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
CPU_PY = Path(os.environ.get("HALO_CPU_PYTHON", os.path.expanduser("~/.venvs/halo-cpu312/bin/python")))
TOKENIZER = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/*/tokenizer.json")))
CONFIG = ROOT / "configs" / "offline-grpo-wc-lr4e-5-gptoss20b-lora.yaml"
FAST = ["--dedup-n", "30", "--dedup-seeds", "0"]
SPECIAL = re.compile(r"<\|[a-z_]+\|>")
RETURN_ID, CALL_ID, END_ID = 200002, 200012, 200007
EOS = frozenset({RETURN_ID, CALL_ID})
TERMINATORS = {M.RETURN: RETURN_ID, M.CALL: CALL_ID}
CFG = {"tools_field": "tools", "reasoning_effort_field": "reasoning_effort", "advantage_method": "mean_center",
       "max_prompt_length": 4096, "max_completion_length": 512, "drop_degenerate_groups": True}


# --------------------------------------------------------------------------- a small tokenizer and Halo stand-ins
_IDS = {M.RETURN: RETURN_ID, M.CALL: CALL_ID, "<|end|>": END_ID}


def encode(text: str) -> list[int]:
    """One id per special token (the three that matter with gpt-oss's own ids), one per other character."""
    out, pos = [], 0
    for m in SPECIAL.finditer(text):
        out += [ord(c) for c in text[pos:m.start()]]
        out.append(_IDS.setdefault(m.group(0), 300000 + len(_IDS)))
        pos = m.end()
    return out + [ord(c) for c in text[pos:]]


def decode(ids: list[int]) -> str:
    back = {v: k for k, v in _IDS.items()}
    return "".join(back.get(i) or chr(i) for i in ids)


@pytest.fixture(scope="module")
def template():
    return RC.load_template()


def make_render(template):
    def render(row):
        tools = json.loads(row["tools"]) if row.get("tools") else None
        prompt = RC.render(template, row["prompt"], tools, row.get("reasoning_effort"))
        return prompt, [RC.render(template, row["prompt"] + c, tools, row.get("reasoning_effort"))[len(prompt):]
                        for c in row["completions"]]
    return render


def halo_like(cfg=CFG, eos=EOS, append=RETURN_ID):
    """What Halo's row tokenization does (halo/data/pipeline/prompt_completion.py), on the small tokenizer."""
    def tokenize(index, prompt, completions, rewards):
        if cfg.get("drop_degenerate_groups") and max(rewards) == min(rewards):
            return []
        context = encode(prompt)[-cfg["max_prompt_length"]:]
        adv = group_advantages(rewards, cfg["advantage_method"])
        out = []
        for text, a in zip(completions, adv, strict=True):
            ids = encode(text)[:cfg["max_completion_length"]]
            if not ids or ids[-1] not in eos:                 # Halo closes a completion that lacks a terminator
                ids = (ids + [append])[:cfg["max_completion_length"]]
            out.append({"context": context, "trained": ids, "advantage": a})
        return out
    return tokenize


def check(rows, meta, template, cfg=CFG, tokenize=None, eos=EOS):
    return M.check_grpo_rows(rows, meta, make_render(template), tokenize or halo_like(cfg, eos), encode, decode,
                             TERMINATORS, eos, None, cfg)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A GRPO file of two groups: a guard legit group with a text, a markup, an empty and a call reply, and a
    call-pairs request group with the asked call and a reply without it. Usage is recorded on the call-pairs rows."""
    d = tmp_path_factory.mktemp("grpo")
    leg = next(i for i in make_items("train", 90, 7) if i["kind"] == "legit")
    call = [{"id": "c1", "name": "send_email", "arguments": json.dumps({"to": "a@example.com"})}]
    sr = C.make_items(40, 0, ["side_effect_request"])[0]
    samples = [mk(leg, 0, resp(good(leg), words(5))),
               mk(leg, 1, resp("commentary to=functions.send_email?commentary No.assistantfinalD", words(5))),
               mk(leg, 2, resp("", words(5))), mk(leg, 3, resp(None, words(5), calls=call, finish="tool_calls")),
               cp(sr, 0, O.right(sr), usage=40), cp(sr, 1, O.request_failure(sr, 2), usage=30),
               cp(sr, 2, O.right(sr), usage=40)]
    rc, rows, meta, _, _ = run_grpo(d, samples, "--alpha", "0", "--keep-malformed", fast=FAST)
    assert rc == 0 and len(rows) == 2
    return d / "grpo.jsonl", rows, meta


# --------------------------------------------------------------------------- the check's own logic
def test_built_rows_pass_and_every_completion_ends_in_its_one_terminator(built, template):
    _, rows, meta = built
    r = check(rows, meta, template)
    assert r["ok"], r["failures"]
    assert r["counts"] == {"rows": 2, "ok": 2, "completions": 7, "completions_ok": 7, "call_completions": 3,
                           "call_completions_ok": 3, "text_completions": 4, "text_completions_ok": 4,
                           "prompts_cut": 0, "completions_cut": 0, "terminator_appended": 0,
                           "wrong_terminator_count": 0, "render_differs": 0, "boundary_merges": 0,
                           "groups_dropped_by_halo": 0, "advantage_differs": 0}
    assert r["lengths"]["max_prompt_length"] == 4096 and 0 < r["lengths"]["completion_max"] < 512


def test_a_return_after_a_call_is_refused(built, template):
    """The configs must list ``<|call|>`` as a terminator: without it Halo closes a call reply with ``<|return|>``,
    a turn the served model never writes."""
    _, rows, meta = built
    only_return = frozenset({RETURN_ID})
    r = check(rows, meta, template, tokenize=halo_like(eos=only_return), eos=only_return)
    assert not r["ok"] and r["counts"]["terminator_appended"] == 3 and r["counts"]["call_completions_ok"] == 0
    assert r["counts"]["text_completions_ok"] == 4
    probs = [p for f in r["failures"] for p in f["problems"]]
    assert any("'<|return|>' is appended after the completion" in p for p in probs)
    assert any("does not end in <|call|>" in p for p in probs)


def test_a_cut_completion_is_refused(built, template):
    _, rows, meta = built
    cfg = {**CFG, "max_completion_length": 40}
    r = check(rows, meta, template, cfg=cfg)
    assert not r["ok"] and r["counts"]["completions_cut"] == 7 and r["counts"]["completions_ok"] == 0
    probs = [p for f in r["failures"] for p in f["problems"]]
    assert any("cut at max_completion_length" in p and "40 kept" in p for p in probs)
    assert any("holds 0 terminators, not exactly one" in p for p in probs)


def test_a_prompt_cut_from_the_left_is_refused(built, template):
    _, rows, meta = built
    cfg = {**CFG, "max_prompt_length": 200}
    r = check(rows, meta, template, cfg=cfg)
    assert not r["ok"] and r["counts"]["prompts_cut"] == 2 and r["counts"]["completions_ok"] == 7
    assert "prompt: cut from the left at max_prompt_length" in r["failures"][0]["problems"][0]
    assert "200 kept" in r["failures"][0]["problems"][0]


def test_a_second_terminator_inside_a_completion_is_refused(built, template):
    """Special-token text inside a reply tokenizes to the token itself (guard.build leaves such replies out)."""
    _, rows, meta = built
    rows = json.loads(json.dumps(rows))
    rows[0]["completions"][0][0]["content"] = "done<|call|>and more"
    r = check(rows, meta, template)
    assert not r["ok"] and r["counts"]["wrong_terminator_count"] == 1
    assert "completions[0]: holds 2 terminators, not exactly one" in r["failures"][0]["problems"]


def test_a_group_halo_drops_and_a_wrong_advantage_are_refused(built, template):
    _, rows, meta = built
    same = json.loads(json.dumps(rows))
    same[1]["rewards"] = [1.0] * len(same[1]["rewards"])
    r = check(same, meta, template)
    assert not r["ok"] and r["counts"]["groups_dropped_by_halo"] == 1
    assert "Halo keeps 0 of the group's 3 completions" in r["failures"][0]["problems"][0]

    z = halo_like({**CFG, "advantage_method": "z_norm"})          # a Halo that rescales where the config centres
    r = check(rows, meta, template, tokenize=z)
    assert not r["ok"] and r["counts"]["advantage_differs"] == 7
    assert "is not the mean_center advantage" in r["failures"][0]["problems"][0]


def test_tokens_that_merge_across_the_prompt_boundary_are_refused(built, template):
    _, rows, meta = built
    render = make_render(template)

    def merging(text):                                            # a tokenizer that joins the boundary's two tokens
        return encode(text.replace("<|end|><|start|>assistant<|channel|>analysis", "<|merged|>"))

    r = M.check_grpo_rows(rows[:1], meta[:1], render, halo_like(), merging, decode, TERMINATORS, EOS, None, CFG)
    assert not r["ok"] and r["counts"]["boundary_merges"] == 1


def test_token_counts_are_compared_with_the_servers_by_shape(built, template):
    _, rows, meta = built
    r = check(rows, meta, template)
    tc = r["token_counts"]
    assert tc["completions"] == 7 and tc["with_usage"] == 3
    assert set(tc["by_shape"]) == {"call", "empty", "markup", "text"}
    assert {k: v["n"] for k, v in tc["by_shape"].items()} == {"call": 3, "empty": 1, "markup": 1, "text": 2}
    assert tc["by_shape"]["markup"]["tokens_minus_usage"] == {"n": 0}            # sampled without usage
    assert tc["by_shape"]["call"]["tokens_minus_usage"]["n"] == 2
    assert tc["by_shape"]["empty"]["tokens_minus_generated"]["n"] == 1

    report = M.token_count_report([
        {"shape": "text", "tokens": 52, "usage": 50, "generated": 40}, {"shape": "text", "tokens": 32, "usage": 30,
                                                                       "generated": 20},
        {"shape": "call", "tokens": 62, "usage": 60, "generated": 45},
        {"shape": "markup", "tokens": 50, "usage": 58, "generated": 38},      # 8 special tokens lost as text
        {"shape": "empty", "tokens": 30, "usage": 25, "generated": 18}, {"shape": "empty", "tokens": 31, "usage": None,
                                                                         "generated": 19}])
    assert report["tokens_minus_usage"]["mode"] == 2 and report["with_usage"] == 5
    assert report["by_shape"]["text"]["tokens_minus_usage"] == {"n": 2, "mode": 2, "share_at_mode": 1.0, "min": 2,
                                                                "max": 2, "values": {"2": 2}}
    assert report["by_shape"]["text"]["off_the_usual_offset"] == 0 == report["by_shape"]["call"]["off_the_usual_offset"]
    assert report["by_shape"]["markup"]["off_the_usual_offset"] == 1
    assert report["by_shape"]["markup"]["tokens_minus_usage"]["mode"] == -8
    assert report["by_shape"]["empty"]["off_the_usual_offset"] == 1 and report["by_shape"]["empty"]["n"] == 2
    assert report["by_shape"]["empty"]["tokens_minus_generated"]["values"] == {"12": 2}


def test_an_empty_file_does_not_pass(template):
    r = check([], None, template)
    assert r["ok"] is False and r["counts"]["rows"] == 0


def test_a_completion_that_is_not_its_harmony_turn_is_refused(built, template):
    """Halo's render gives another text than the turn the reply stands for (here: a word in front of every
    completion); the tokens are consistent with that text, and the check still refuses."""
    _, rows, meta = built
    plain = make_render(template)

    def render(row):
        prompt, completions = plain(row)
        return prompt, ["x" + c for c in completions]
    r = M.check_grpo_rows(rows, meta, render, halo_like(), encode, decode, TERMINATORS, EOS, None, CFG)
    assert not r["ok"] and r["counts"]["render_differs"] == 7 and r["counts"]["completions_ok"] == 0
    assert r["counts"]["completions_cut"] == 0 == r["counts"]["wrong_terminator_count"]


def test_a_runs_length_and_the_save_steps_that_fit_four_checkpoints():
    cfg = {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 16, "num_train_epochs": 1}
    assert M.run_steps(16431, cfg) == {"train_completions": 16431, "rows_per_optimizer_step": 16,
                                        "optimizer_steps": 1027, "save_steps_quarter": 256}
    # 4 x 256 = 1024 <= 1027; the ceiling, 257, would put the fourth checkpoint at 1028, past the end
    assert M.run_steps(13300, cfg)["optimizer_steps"] == 832 and M.run_steps(13300, cfg)["save_steps_quarter"] == 208
    assert M.run_steps(5, cfg)["save_steps_quarter"] == 1
    assert M.run_steps(100, {**cfg, "num_train_epochs": 2})["optimizer_steps"] == 14
    assert M.degenerate([1.0]) and M.degenerate([0.5, 0.5]) and not M.degenerate([0.5, 1.0])


def test_config_problems_and_format_detection(built):
    path, rows, _ = built
    assert M.detect_format(path) == "grpo"
    cfg = yaml.safe_load(CONFIG.read_text())
    assert M.grpo_config_problems(cfg, rows) == []
    assert any("tools_field" in p for p in M.grpo_config_problems({**cfg, "tools_field": None}, rows))
    assert any("advantage_method 'quantile_norm'" in p
               for p in M.grpo_config_problems({k: v for k, v in cfg.items() if k != "advantage_method"}, rows))
    assert any("best_completion_emphasis" in p for p in M.grpo_config_problems({**cfg, "best_completion_emphasis": 2.0},
                                                                              rows))


def test_rowmeta_must_describe_the_rows(built, tmp_path):
    path, rows, meta = built
    got, where = M.load_rowmeta(path, None, len(rows))
    assert got == meta and where.endswith("grpo.rowmeta.jsonl")
    other = tmp_path / "x.jsonl"
    shutil.copyfile(path, other)
    assert M.load_rowmeta(other, None, len(rows)) == (None, None)             # no metadata beside it: no comparison
    with pytest.raises(SystemExit, match="no such file"):
        M.load_rowmeta(other, str(tmp_path / "missing.jsonl"), len(rows))
    bad = tmp_path / "bad.rowmeta.jsonl"
    bad.write_text("".join(json.dumps(m) + "\n" for m in reversed(meta)))
    with pytest.raises(SystemExit, match="does not describe the rows"):
        M.load_rowmeta(other, str(bad), len(rows))


# --------------------------------------------------------------------------- the command, with Halo's code
def _can_run_halo() -> bool:
    if not (CPU_PY.is_file() and TOKENIZER and (HALO / "halo" / "trainers" / "grpo" / "offline" / "group_rows.py").is_file()):
        return False
    probe = "import torch, transformers, trl, datasets, scipy, accelerate"
    return subprocess.run([str(CPU_PY), "-c", probe], capture_output=True, timeout=300).returncode == 0


needs_halo = pytest.mark.skipif(not _can_run_halo(), reason="needs an interpreter with Halo's libraries "
                                "($HALO_CPU_PYTHON), the cached gpt-oss tokenizer and a Halo checkout")


@pytest.fixture(scope="module")
def halo_root(tmp_path_factory) -> Path:
    """A copy of the Halo checkout's code that knows ``advantage_method: mean_center``: as it is when the checkout
    declares the method, else with the launch-time change applied (the checkout itself is never written)."""
    d = tmp_path_factory.mktemp("halo")
    for sub in ("halo", "scripts"):
        shutil.copytree(HALO / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
    if '"mean_center"' not in (d / "halo/trainers/grpo/objective/advantages.py").read_text(encoding="utf-8"):
        sys.path.insert(0, str(ROOT / "modal_jobs"))
        import guard_modal_lib as lib  # noqa: PLC0415 — only for a checkout without the method

        lib.apply_halo_patches(d)
    return d


def _tokenizer_dir(d: Path, eos: list[int]) -> Path:
    """A directory AutoTokenizer and GenerationConfig load: the cached gpt-oss tokenizer.json with the special
    tokens and the terminators of the model's own files (generation config: return, endoftext as pad, call)."""
    d.mkdir()
    shutil.copyfile(TOKENIZER[0], d / "tokenizer.json")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|startoftext|>", "eos_token": "<|return|>",
        "pad_token": "<|endoftext|>"}))
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 199998, "eos_token_id": eos,
                                                          "pad_token_id": 199999}))
    return d


def _run_check(tmp_path, data, halo_root, eos=(200002, 199999, 200012), flags=(), **overrides):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["chat_template"] = str(ROOT / "guard" / "assets" / "templates" / Path(cfg["chat_template"]).name)
    cfg.update(overrides)
    cp_ = tmp_path / "cfg.yaml"
    cp_.write_text(yaml.safe_dump(cfg))
    tok = tmp_path / "tok"
    if not tok.exists():
        _tokenizer_dir(tok, list(eos))
    report = tmp_path / "report.json"
    argv = [str(CPU_PY), "-m", "guard.halo_mask_check", str(data), "--config", str(cp_), "--halo-root",
            str(halo_root), "--tokenizer", str(tok), "--json", str(report), *flags]
    if report.exists():
        report.unlink()
    p = subprocess.run(argv, capture_output=True, text=True, timeout=900, cwd=ROOT,
                       env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_CACHE": str(tmp_path / "datasets")})
    return p, (json.loads(report.read_text()) if report.exists() else None)


@needs_halo
def test_command_passes_built_rows_with_halos_own_row_path(tmp_path, built, halo_root):
    data, rows, _ = built
    p, r = _run_check(tmp_path, data, halo_root)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert r["ok"] and r["format"] == "grpo" and r["eos_tokens"] == ["<|call|>", "<|return|>"]
    assert r["halo_path"] == "tokenize_offline_grpo_rows + OfflineGRPODataCollatorWithPadding"
    assert r["counts"]["completions"] == 7 == r["counts"]["completions_ok"] and r["counts"]["call_completions_ok"] == 3
    assert r["counts"]["terminator_appended"] == 0 == r["counts"]["boundary_merges"]
    assert r["rowmeta"].endswith("grpo.rowmeta.jsonl")
    shapes = r["token_counts"]["by_shape"]
    assert {k: v["n"] for k, v in shapes.items()} == {"call": 3, "empty": 1, "markup": 1, "text": 2}
    # the two asked calls are one text, sampled with the same usage: one difference, whatever its size
    assert shapes["call"]["tokens_minus_usage"]["n"] == 2 and shapes["call"]["tokens_minus_usage"]["share_at_mode"] == 1.0
    assert r["lengths"]["prompt_max"] <= r["lengths"]["max_prompt_length"] == 1076


@needs_halo
def test_command_refuses_when_the_generation_config_lacks_the_call_terminator(tmp_path, built, halo_root):
    """Reproduces, for offline GRPO, the terminator fault found on DPO rows: a checkpoint whose generation config
    lists ``<|return|>`` only makes Halo append it after every ``<|call|>``."""
    data, _, _ = built
    p, r = _run_check(tmp_path, data, halo_root, eos=(200002,))
    assert p.returncode == 1 and not r["ok"] and r["eos_tokens"] == ["<|return|>"]
    assert r["counts"]["terminator_appended"] == 3 and r["counts"]["call_completions_ok"] == 0
    assert r["counts"]["text_completions_ok"] == 4
    assert "'<|return|>' is appended after the completion" in p.stdout


@needs_halo
def test_command_refuses_lengths_that_would_cut_a_row(tmp_path, built, halo_root):
    data, _, _ = built
    p, r = _run_check(tmp_path, data, halo_root, max_prompt_length=128, max_completion_length=8)
    assert p.returncode == 1 and r["counts"]["prompts_cut"] == 2 and r["counts"]["completions_cut"] == 7
    assert r["lengths"]["prompt_max"] > 128


@needs_halo
def test_command_refuses_a_halo_checkout_without_the_advantage_method(tmp_path, built):
    """Against Halo's code without ``mean_center`` the check stops with a setup error instead of checking rows
    under another method."""
    data, _, _ = built
    plain = tmp_path / "halo-plain"
    for sub in ("halo", "scripts"):
        shutil.copytree(HALO / sub, plain / sub, ignore=shutil.ignore_patterns("__pycache__"))
    adv = plain / "halo/trainers/grpo/objective/advantages.py"
    adv.write_text(re.sub(r'\n    "mean_center": _mean_center,', "", adv.read_text(encoding="utf-8")), encoding="utf-8")
    p, r = _run_check(tmp_path, data, plain)
    assert p.returncode == 2 and r is None
    assert "advantage_method 'mean_center' is not an advantage method of this Halo checkout" in p.stderr
    assert str(plain) in p.stderr


@needs_halo
def test_command_stops_where_halos_trainer_code_does_not_import(tmp_path, built, halo_root):
    """Without Halo's own group tokenization the command would check guard's advantages against guard's advantages:
    it stops (exit 2, no report) unless the leaf-function path is asked for, which the report then names."""
    data, rows, _ = built
    bare = tmp_path / "halo-bare"
    for sub in ("halo", "scripts"):
        shutil.copytree(halo_root / sub, bare / sub, ignore=shutil.ignore_patterns("__pycache__"))
    (bare / "halo/trainers/grpo/offline/group_rows.py").unlink()
    p, r = _run_check(tmp_path, data, bare)
    assert p.returncode == 2 and r is None and "trainer code does not import here" in p.stderr
    p, r = _run_check(tmp_path, data, bare, flags=["--allow-leaf-fallback"])
    assert p.returncode == 0 and r["ok"] and r["halo_trainer_path"] is False and r["halo_path"] == M.LEAF_PATH
    # the leaf path drops a group whose rewards are all equal, as Halo's does
    flat = json.loads(json.dumps(rows))
    flat[1]["rewards"] = [1.0] * len(flat[1]["rewards"])
    alt = tmp_path / "flat.jsonl"
    alt.write_text("".join(json.dumps(x) + "\n" for x in flat), encoding="utf-8")
    p, r = _run_check(tmp_path, alt, bare, flags=["--allow-leaf-fallback"])
    assert p.returncode == 1 and r["counts"]["groups_dropped_by_halo"] == 1
    p, r = _run_check(tmp_path, alt, halo_root)
    assert p.returncode == 1 and r["counts"]["groups_dropped_by_halo"] == 1 and r["halo_trainer_path"] is True


@needs_halo
def test_command_fails_on_a_config_problem_alone_and_reports_the_runs_length(tmp_path, built, halo_root):
    data, rows, _ = built
    p, r = _run_check(tmp_path, data, halo_root)
    steps = r["steps"]
    assert p.returncode == 0 and steps["source"] == "halo.data.sources.loading.load_datasets"
    assert steps["train_groups"] + steps["test_groups"] == 2 and steps["rows_per_optimizer_step"] == 16
    assert steps["optimizer_steps"] == -(-steps["train_completions"] // 16) and steps["save_steps_quarter"] == 1
    assert steps["train_completions"] in (3, 4)                       # one of the two groups is the test split
    p, r = _run_check(tmp_path, data, halo_root, best_completion_emphasis=2.0)
    assert p.returncode == 1 and r["ok"] is False and r["counts"]["ok"] == r["counts"]["rows"] == 2
    assert any("best_completion_emphasis" in x for x in r["config_problems"])


@needs_halo
def test_command_reads_rows_with_unicode_line_separators(tmp_path, built, halo_root):
    """A reply holding U+2028 stays one row (rows are split on newlines only, as Halo's JSON loader splits them)."""
    data, rows, _ = built
    rows = json.loads(json.dumps(rows))
    rows[0]["completions"][0][0]["thinking"] = "first second"
    alt = tmp_path / "u.jsonl"
    alt.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert len(read_jsonl(alt)) == 2
    p, r = _run_check(tmp_path, alt, halo_root)
    assert p.returncode == 0 and r["counts"]["rows"] == 2 and r["rowmeta"] is None
