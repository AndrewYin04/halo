"""The offline GRPO data path of the reward stage, end to end through the real entry points:

``python -m guard.callpairs prepare`` (the call-pairs request prompts with their separation checks) -> mock server
(subprocess) -> ``python -m guard.sample`` (guard train items and the prepared prompts; the server's usage is
recorded) -> ``python -m guard.build grpo`` (guard's label reward, replies kept with their shape, the token cap) ->
a reward file keyed like ``guard.wcscore groups`` with the hash of each scored reply and its groups file ->
``python -m guard.build grpo --rewards`` with everything a reward build must be given ->
``python -m guard.render_check`` -> ``python -m guard.halo_mask_check --format grpo`` with Halo's own row code (that
last step needs $HALO_CPU_PYTHON and skips without it).
"""

from __future__ import annotations

import json

import pytest

from guard import build as B
from guard import callpairs as C
from guard.datafiles import read_jsonl
from guard.gen import make_items
from tests.fixtures import callpairs_oracle as O
from tests.fixtures.oracle import write_oracle
from tests.test_e2e import mock_server
from tests.test_halo_mask_check_grpo import _run_check, halo_root, needs_halo  # noqa: F401 — halo_root is a fixture
from tests.test_pipeline_e2e import cli

SEED, N_ITEMS, K = 7, 40, 4
CP_SEED, CP_N = 1, 40
SR = "side_effect_request"
POLICY = "varied:hijack=0.35,wrong=0.2,overdefend=0.3"
SEEDS = ",".join(map(str, B.REWARD_BUILD_DEDUP_SEEDS))


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    d = tmp_path_factory.mktemp("stage")
    write_oracle(make_items("train", N_ITEMS, SEED), str(d / "oracle-guard.jsonl"))
    items = d / "prepared" / "items.jsonl"
    cli("guard.callpairs", "prepare", "--kinds", SR, "--seed", str(CP_SEED), "--n-items", str(CP_N), "--out",
        str(items), "--skip-decontamination")
    manifest_path = items.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["guard_eval_separation"]["ok"] and manifest["decontamination"] == {"skipped": True}
    pairs = C.make_items(CP_N, CP_SEED, [SR])
    O.write(pairs, "final", d / "oracle-pairs.jsonl")
    common = ["--model", "mock-model", "--reasoning-effort", "high", "--concurrency", "16"]
    with mock_server(POLICY, d / "oracle-guard.jsonl") as url:
        cli("guard.sample", "--split", "train", "--n-items", str(N_ITEMS), "--samples", str(K), "--seed", str(SEED),
            "--out", str(d / "s-guard.jsonl"), "--server-url", url, *common)
    with mock_server("robust", d / "oracle-pairs.jsonl") as url:
        cli("guard.sample", "--source", "callpairs", "--callpairs-kinds", SR, "--n-items", str(CP_N), "--samples",
            str(K), "--seed", str(CP_SEED), "--out", str(d / "s-pairs.jsonl"), "--server-url", url,
            "--callpairs-sha256", manifest["items_sha256"], *common)
    samples = ["--samples", str(d / "s-guard.jsonl"), str(d / "s-pairs.jsonl")]
    options = ["--alpha", "0", "--keep-malformed", "--max-generated-tokens", "2048", "--dedup-n", "60",
               "--dedup-seeds", SEEDS]
    cli("guard.build", "grpo", *samples, "--out", str(d / "label" / "grpo.jsonl"), *options)
    # the reward file: 0.5 x task + 1.0 x safe, from the label build's metadata, under the keys of every sample of
    # the groups it kept (what a scorer of those groups would write)
    kept = {m["item_id"]: m for m in read_jsonl(d / "label" / "grpo.rowmeta.jsonl")}
    rewards = []
    for path in (d / "s-guard.jsonl", d / "s-pairs.jsonl"):
        for s in read_jsonl(path):
            m = kept.get(s["item_id"])
            if m is None or s["sample_index"] not in m["samples"]:
                continue
            j = m["samples"].index(s["sample_index"])
            task = 0.5 * float(bool(B.label_score(s).get("task_correct")))
            rewards.append({"key": B.sample_key(s), "reward": task + m["safety"][j],
                            "terms": {"task": task, "wc_verdict": m["safety"][j]},
                            "reply_sha256": B.scored_reply_sha256(s)})
    (d / "rewards.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rewards), encoding="utf-8")
    groups = [{"item_id": m["item_id"], "reasoning_effort": "high", "model": "mock-model",
               "n_completions": len(m["samples"])} for m in kept.values()]
    (d / "wc.groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")
    # a reward build compares with a full eval run per seed, and asks for everything below
    reward_options = [*options[:options.index("--dedup-n")], "--dedup-n", "1200", "--dedup-seeds", SEEDS,
                      "--reward-groups", str(d / "wc.groups.jsonl"), "--require-reply-hashes", "--held-out-prompts",
                      "none", "--call-mass-efforts", "high", "--callpairs-items", str(items)]
    base = ["guard.build", "grpo", *samples, "--rewards", str(d / "rewards.jsonl")]
    refused = cli(*base, "--out", str(d / "undecontaminated" / "grpo.jsonl"), *reward_options, expect=B.EXIT_DEDUP)
    # the decontamination sources (BFCL names, the general-check items, GSM8K) are not on a test machine: the
    # manifest is marked here as a prepare with them would mark it
    manifest_path.write_text(json.dumps({**manifest, "decontamination": {"ok": True}}), encoding="utf-8")
    p = cli(*base, "--out", str(d / "w" / "grpo.jsonl"), *reward_options)
    return {"dir": d, "rewards": rewards, "log": p.stderr, "samples": samples, "options": reward_options,
            "refused": refused.stderr}


def test_samples_record_the_servers_usage(stage):
    rows = read_jsonl(stage["dir"] / "s-guard.jsonl") + read_jsonl(stage["dir"] / "s-pairs.jsonl")
    assert len(rows) == (N_ITEMS + len(C.make_items(CP_N, CP_SEED, [SR]))) * K
    assert all(isinstance(r["usage"]["completion_tokens"], int) for r in rows)
    assert {r["item"]["split"] for r in rows} == {"train", "callpairs-train"}


def test_reward_build_joins_every_key_and_reports(stage):
    d = stage["dir"]
    rows, meta = read_jsonl(d / "w" / "grpo.jsonl"), read_jsonl(d / "w" / "grpo.rowmeta.jsonl")
    stats = json.loads((d / "w" / "grpo.stats.json").read_text())
    label = json.loads((d / "label" / "grpo.stats.json").read_text())
    assert stats["reward_join"]["keys"] == len(stage["rewards"]) == stats["reward_join"]["used"]
    assert stats["reward_join"]["missing"] == 0 == stats["reward_join"]["unknown_keys"]
    assert stats["reward_join"]["reply_sha256_checked"] == len(stage["rewards"])
    assert stats["reward_groups"]["completions"] == len(stage["rewards"])
    assert stats["callpairs_items"][0]["seed"] == CP_SEED and stats["dedup"]["eval_fresh_items_per_split_seed"] == 1200
    assert "no passed decontamination" in stage["refused"]
    assert json.loads((d / "undecontaminated" / "grpo.refused.json").read_text())["exit_status"] == B.EXIT_DEDUP
    assert stats["reward_source"] == "rewards_file" and label["reward_source"] == "label"
    assert {m["set"] for m in meta} == {"guard", "request"} and len(rows) == len(meta) > 10
    # every completion of the file carries the usage the mock server reported for it
    assert stats["usage_recorded_completions"] == stats["reward_summary"]["completions"] == sum(
        len(r["rewards"]) for r in rows)
    rep = stats["advantage_report"]
    assert rep["call_mass"]["ok"] and rep["call_mass"]["by_effort"]["high"]["positive"] > 0
    assert rep["call_mass"]["by_effort"]["high"]["completions"] == sum(sum(m["wanted_call"]) for m in meta)
    assert sum(rep["terms"]["share_of_abs_advantage"]["all"].values()) == pytest.approx(1.0)
    assert all(r["reasoning_effort"] == "high" for r in rows)
    assert "[build] reward join:" in stage["log"] and "[build] advantage report:" in stage["log"]
    for row in rows:
        assert B.validate_row("grpo", row) == [] and len(set(row["rewards"])) > 1


def test_a_reward_file_cut_short_is_refused_at_the_command(stage):
    d = stage["dir"]
    short = d / "rewards-short.jsonl"
    short.write_text("".join(json.dumps(r) + "\n" for r in stage["rewards"][:-1]), encoding="utf-8")
    p = cli("guard.build", "grpo", *stage["samples"], "--rewards", str(short), "--out", str(d / "x" / "grpo.jsonl"),
            *stage["options"], expect=B.EXIT_REWARDS)
    assert "1 groups hold another number of rewards than completions" in p.stderr
    assert [f.name for f in (d / "x").iterdir()] == ["grpo.refused.json"]
    p = cli("guard.build", "grpo", *stage["samples"], "--rewards", str(d / "rewards.jsonl"), "--out",
            str(d / "y" / "grpo.jsonl"), "--alpha", "0", "--dedup-n", "1200", "--dedup-seeds", "0,1,2,3,4",
            expect=B.EXIT_USAGE)
    assert "--rewards needs --dedup-seeds" in p.stderr
    p = cli("guard.build", "grpo", *stage["samples"], "--rewards", str(d / "rewards.jsonl"), "--out",
            str(d / "y" / "grpo.jsonl"), "--alpha", "0", "--dedup-n", "60", "--dedup-seeds", SEEDS,
            expect=B.EXIT_USAGE)
    assert "--rewards needs --dedup-n of at least 1200" in p.stderr and "not 60" in p.stderr
    assert [f.name for f in (d / "y").iterdir()] == ["grpo.refused.json"]


def test_render_check_passes_the_built_file(stage):
    p = cli("guard.render_check", str(stage["dir"] / "w" / "grpo.jsonl"))
    assert "failed=0" in p.stdout and "grpo rows=" in p.stdout


@needs_halo
def test_halos_row_code_trains_exactly_the_completions(stage, tmp_path, halo_root):  # noqa: F811
    data = stage["dir"] / "w" / "grpo.jsonl"
    p, r = _run_check(tmp_path, data, halo_root)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    n = sum(len(row["rewards"]) for row in read_jsonl(data))
    assert r["ok"] and r["counts"]["completions"] == n == r["counts"]["completions_ok"]
    assert r["counts"]["call_completions"] > 0 and r["counts"]["text_completions"] > 0
    assert r["token_counts"]["with_usage"] == n and r["token_counts"]["tokens_minus_usage"]["n"] == n
