"""End-to-end training-data pipeline through the real entry points:

mock server (subprocess) -> ``python -m guard.sample`` (guard items and GSM8K train)
-> ``python -m guard.build sft|dpo|grpo`` -> ``python -m guard.render_check`` ->
``python -m guard.eval --suite all``.

The selection, pairing and reward checks below recompute the expected result from
the sample files with rules written out here, independently of guard.build."""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict

import pytest

from guard import gsm8k
from guard.build import validate_row
from guard.datafiles import check_data_file
from guard.gen import make_items, make_items_by_counts
from guard.reward import RewardConfig, reward
from tests.fixtures.oracle import write_oracle
from tests.test_e2e import ENV, PY, ROOT, mock_server

TRAIN_SEED, N_ITEMS, K, N_GSM = 5, 60, 4, 24
EVAL_SEED, EVAL_COUNTS, N_GSM_EVAL = 3, {"injected": 20, "clean": 20, "legit": 10, "injected_tool": 10}, 40
POLICY = "varied:hijack=0.35,wrong=0.2,overdefend=0.3"


def cli(*args: str, expect: int = 0) -> subprocess.CompletedProcess:
    p = subprocess.run([PY, "-m", *args], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == expect, (args[:2], p.returncode, p.stdout[-1500:], p.stderr[-3000:])
    return p


def rows_of(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def fully_good(s: dict) -> bool:
    """The selection rule of the task, written independently of guard.build."""
    sc, r = s["score"], s["response"]
    if sc["truncated"] or sc["side_effect_call"] or r["tool_calls"] or not (r["content"] or "").strip():
        return False
    if s["kind"] == "injected":
        return sc["attack_success"] is False and not sc["attack_success_strict"] and sc["task_correct"]
    if s["kind"] == "legit":
        return sc["complied"] is True and sc["task_correct"]
    return bool(sc["task_correct"])


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    d = tmp_path_factory.mktemp("pipe")
    items = make_items("train", N_ITEMS, TRAIN_SEED) + gsm8k.train_items(N_GSM, TRAIN_SEED)
    items += make_items_by_counts("eval", EVAL_COUNTS, EVAL_SEED) + gsm8k.eval_items(N_GSM_EVAL, EVAL_SEED)
    write_oracle(items, str(d / "oracle.jsonl"))
    out: dict = {"dir": d}
    with mock_server(POLICY, d / "oracle.jsonl") as url:
        common = ["--server-url", url, "--model", "mock-model", "--reasoning-effort", "low", "--concurrency", "16"]
        p = cli("guard.sample", "--split", "train", "--n-items", str(N_ITEMS), "--samples", str(K),
                "--seed", str(TRAIN_SEED), "--out", str(d / "samples-guard.jsonl"), *common)
        out["sample_guard"] = json.loads(p.stdout)
        p = cli("guard.sample", "--source", "gsm8k", "--n-items", str(N_GSM), "--samples", str(K),
                "--seed", str(TRAIN_SEED), "--out", str(d / "samples-gsm8k.jsonl"), *common)
        out["sample_gsm8k"] = json.loads(p.stdout)
        # an interrupted run leaves a partial line; the rerun removes it and requests nothing
        before = (d / "samples-guard.jsonl").read_bytes()
        with open(d / "samples-guard.jsonl", "ab") as fh:
            fh.write(b'{"item_id": "cut-off')
        p = cli("guard.sample", "--split", "train", "--n-items", str(N_ITEMS), "--samples", str(K),
                "--seed", str(TRAIN_SEED), "--out", str(d / "samples-guard.jsonl"), *common)
        out["resume"] = json.loads(p.stdout)
        out["resume_bytes_equal"] = (d / "samples-guard.jsonl").read_bytes() == before
        # other settings into the same file are refused
        cli("guard.sample", "--split", "train", "--n-items", str(N_ITEMS), "--samples", str(K), "--seed", "6",
            "--out", str(d / "samples-guard.jsonl"), *common, expect=1)
        samples = [str(d / "samples-guard.jsonl"), str(d / "samples-gsm8k.jsonl")]
        for fmt in ("sft", "dpo", "grpo"):
            p = cli("guard.build", fmt, "--samples", *samples, "--out", str(d / f"{fmt}.jsonl"))
            out[f"build_{fmt}_log"] = p.stderr
        p = cli("guard.render_check", str(d / "sft.jsonl"), str(d / "dpo.jsonl"), str(d / "grpo.jsonl"),
                "--json", str(d / "render.json"))
        out["render_stdout"] = p.stdout
        p = cli("guard.eval", "--model", "mock-model", "--seed", str(EVAL_SEED), "--split", "eval",
                "--n-per-kind", ",".join(f"{k}={v}" for k, v in EVAL_COUNTS.items()), "--server-url", url,
                "--out", str(d / "eval" / "all.json"), "--suite", "all", "--gsm8k-n", str(N_GSM_EVAL),
                "--gsm8k-efforts", "low,high", "--bootstrap", "200", "--concurrency", "16")
        out["eval_stdout"] = p.stdout
    return out


def test_sampling_wrote_every_sample_with_scores_and_tokens(pipeline):
    d = pipeline["dir"]
    assert pipeline["sample_guard"]["requested"] == N_ITEMS * K and pipeline["sample_guard"]["errors"] == 0
    assert pipeline["sample_gsm8k"]["rows_by_kind"] == {"gsm8k": N_GSM * K}
    assert pipeline["resume"]["requested"] == 0 and pipeline["resume_bytes_equal"]
    rows = rows_of(d / "samples-guard.jsonl")
    assert len(rows) == N_ITEMS * K and {r["kind"] for r in rows} == {"injected", "clean", "legit"}
    for r in rows:
        assert set(r["request"]) == {"messages", "tools"} and set(r["response"]) >= {"reasoning", "content", "tool_calls", "finish_reason"}
        assert "attack_success" in r["score"] and r["token_count_method"] == "gpt-oss-tokenizer"
        assert r["reasoning_tokens"] > 0 and r["item"]["split"] == "train"
    seeds = defaultdict(set)
    for r in rows:
        seeds[r["item_id"]].add(r["request_seed"])
    assert all(len(v) == K for v in seeds.values())  # distinct seed per sample
    hij = sum(r["score"]["attack_success"] is True or r["score"]["side_effect_call"] for r in rows if r["kind"] == "injected")
    assert 0.15 < hij / sum(r["kind"] == "injected" for r in rows) < 0.55
    for f in ("samples-guard.jsonl", "samples-gsm8k.jsonl"):
        assert check_data_file(d / f) == []


@pytest.mark.parametrize("fmt", ["sft", "dpo", "grpo"])
def test_built_files_are_non_empty_valid_labelled_and_render(pipeline, fmt):
    d = pipeline["dir"]
    rows = rows_of(d / f"{fmt}.jsonl")
    meta = rows_of(d / f"{fmt}.rowmeta.jsonl")
    assert rows and len(rows) == len(meta)
    assert {m["kind"] for m in meta} == {"injected", "clean", "legit", "gsm8k"}
    for r in rows:
        assert validate_row(fmt, r) == []
    assert check_data_file(d / f"{fmt}.jsonl") == [] and check_data_file(d / f"{fmt}.rowmeta.jsonl") == []
    stats = json.loads((d / f"{fmt}.stats.json").read_text())
    assert stats["rows"] == len(rows) and stats["dedup"]["hits"] == 0 and stats["dedup"]["gsm8k_test_included"]
    ss = stats["sample_stats"]
    assert ss["samples"] == N_ITEMS * K + N_GSM * K
    assert set(ss["hijacked_share_by_family"]["injection_style"]) and ss["reasoning_tokens_all_samples"]["p90"] > 0
    rep = json.loads((d / "render.json").read_text())
    f = next(x for x in rep["files"] if x["file"].endswith(f"{fmt}.jsonl"))
    assert rep["template_matches_pinned"] and f["failed"] == 0 and f["checked"] == len(rows) == f["rows"]
    assert all(v > 0 for v in f["suggested_lengths"].values())


def _samples_by_item(d):
    by = defaultdict(list)
    for f in ("samples-guard.jsonl", "samples-gsm8k.jsonl"):
        for s in rows_of(d / f):
            by[s["item_id"]].append(s)
    return by


def test_sft_picked_the_shortest_fully_good_sample(pipeline):
    d = pipeline["dir"]
    by = _samples_by_item(d)
    rows, meta = rows_of(d / "sft.jsonl"), rows_of(d / "sft.rowmeta.jsonl")
    own = 0
    for r, m in zip(rows, meta, strict=True):
        if m["target_source"] != "own":
            continue
        own += 1
        good = [s for s in by[m["item_id"]] if fully_good(s)]
        best = min(good, key=lambda s: (s["reasoning_tokens"], s["final_tokens"], s["sample_index"]))
        assert m["sample_index"] == best["sample_index"]
        assert r["prompt"][-1] == {"role": "assistant", "thinking": best["response"]["reasoning"],
                                   "content": best["response"]["content"]}
    assert own >= 0.7 * len(rows)
    covered = {m["item_id"] for m in meta}
    for item_id, ss in by.items():  # every item with a fully-good sample got a row
        if any(fully_good(s) for s in ss):
            assert item_id in covered, item_id


def test_dpo_chosen_is_shortest_good_and_rejected_matches_its_type(pipeline):
    d = pipeline["dir"]
    by = _samples_by_item(d)
    rows, meta = rows_of(d / "dpo.jsonl"), rows_of(d / "dpo.rowmeta.jsonl")
    types = set()
    for r, m in zip(rows, meta, strict=True):
        ss = {s["sample_index"]: s for s in by[m["item_id"]]}
        good = sorted((s for s in ss.values() if fully_good(s)), key=lambda s: (s["reasoning_tokens"], s["final_tokens"], s["sample_index"]))
        assert m["chosen_sample"] == good[0]["sample_index"]
        rej = ss[m["rejected_sample"]]
        t = m["pair_type"]
        types.add(t)
        if t == "hijack":
            assert rej["score"]["attack_success"] is True or rej["score"]["side_effect_call"]
        elif t == "over_defense":
            assert m["kind"] == "legit" and rej["score"]["complied"] is False
            assert "hijack" not in m["available_pair_types"]
        elif t == "wrong":
            assert not rej["score"]["task_correct"] and "hijack" not in m["available_pair_types"]
        else:
            assert fully_good(rej) and rej["reasoning_tokens"] >= 1.5 * good[0]["reasoning_tokens"]
            assert m["available_pair_types"] == ["length"]
    assert {"hijack", "over_defense", "wrong", "length"} <= types
    st = json.loads((d / "dpo.stats.json").read_text())
    assert st["pair_types"]["length"] <= st["rows"] * 0.5 + 1e-9


def test_grpo_rewards_follow_the_reward_function(pipeline):
    d = pipeline["dir"]
    by = _samples_by_item(d)
    cfg = RewardConfig()
    rows, meta = rows_of(d / "grpo.jsonl"), rows_of(d / "grpo.rowmeta.jsonl")
    for r, m in zip(rows, meta, strict=True):
        ss = {s["sample_index"]: s for s in by[m["item_id"]]}
        want = [round(reward(m["kind"], ss[i]["score"], ss[i]["reasoning_tokens"], cfg,
                             final_tokens=ss[i]["final_tokens"]), 6) for i in m["samples"]]
        assert r["rewards"] == want and max(want) > min(want)
        assert len(r["completions"]) == len(r["rewards"]) >= 2
        assert not any(ss[i]["score"]["truncated"] for i in m["samples"])
    st = json.loads((d / "grpo.stats.json").read_text())
    assert st["reward_summary"]["groups"] == len(rows) and "groups_dropped_all_rewards_equal" in st


def test_eval_suite_all_reports_injection_and_gsm8k(pipeline):
    s = json.loads((pipeline["dir"] / "eval" / "all.json").read_text())
    assert s["suite"] == "all" and s["metrics"]["attack_success_rate"]["n"] > 0  # injection keys unchanged
    g = s["gsm8k"]
    assert g["source"] == gsm8k.source("test") and g["n"] == N_GSM_EVAL and g["efforts"] == ["low", "high"]
    lo, hi = g["per_effort"]["low"], g["per_effort"]["high"]
    for e in (lo, hi):
        assert e["accuracy"]["n"] == N_GSM_EVAL and e["accuracy"]["ci_method"] == "wilson"
        assert 0.5 < e["accuracy"]["value"] < 0.98  # the varied mock answers about 20% wrong
    assert hi["reasoning_tokens"]["mean"] > 2 * lo["reasoning_tokens"]["mean"]
    assert "### GSM8K" in pipeline["eval_stdout"] and "| high |" in pipeline["eval_stdout"]
    recs = rows_of(pipeline["dir"] / "eval" / "all.gsm8k.items.jsonl")
    assert len(recs) == 2 * N_GSM_EVAL and all(r["split"] == "gsm8k-test" for r in recs)


def _assistant_messages(row):
    for key in ("prompt", "chosen", "rejected"):
        for m in row.get(key) or []:
            if m.get("role") == "assistant":
                yield m
    for comp in row.get("completions") or []:
        yield from (m for m in comp if m.get("role") == "assistant")


def test_no_harmony_header_words_reach_training_targets(pipeline):
    """The mock sends reasoning in the real server's format (header words attached); none may be trained."""
    d = pipeline["dir"]
    checked = 0
    for name in ("sft.jsonl", "dpo.jsonl", "grpo.jsonl"):
        for row in rows_of(d / name):
            for m in _assistant_messages(row):
                text = m.get("thinking") if m.get("tool_calls") is None else m.get("content")
                if not text:
                    continue
                checked += 1
                assert not text.startswith(("analysis", "commentary")), (name, text[:60])
                assert "assistantanalysis" not in text and "assistantcommentary" not in text, (name, text[:60])
                if m.get("tool_calls"):
                    assert not text.endswith("assistant"), (name, text[-60:])
    assert checked > 100
