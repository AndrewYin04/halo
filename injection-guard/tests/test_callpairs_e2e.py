"""End-to-end: the call-pairs pipeline through its real entry points, with mock servers for the three models.

``python -m guard.callpairs prepare`` -> ``sample-plan --json`` -> every planned run, phase 0 (the merged SFT model
fills the reasoning of the earlier call turns) then phase 1 (every prompt sampled on its filled prefix), as
``python -m guard.sample`` with the plan's own flags (``--extra`` included) against a mock server playing the merged
SFT model, the final model or the base model (tests/fixtures/callpairs_oracle.py) -> ``build`` -> ``merge`` -> the
trainer's checks on the merged file: guard.build.validate_row, guard.render_check, and Halo's DPO pair tokenization
when a torch Python is here. Local mock runs have no Modal ``.run.json``, so build runs with
``--allow-unverified-provenance`` (its rowmeta then says so).
"""

from __future__ import annotations

import contextlib
import json
import shlex
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import yaml

from guard import callpairs as C
from guard import tooleval as T
from guard.build import assistant_message, validate_row
from guard.datafiles import read_jsonl, row_problems, write_jsonl
from tests.fixtures import callpairs_oracle as O
from tests.test_callpairs import HALO, TOKENIZER, TORCH_PY, _have_halo_torch, _text_row
from tests.test_e2e import ENV, PY, ROOT, mock_server

ARM_D = T.DATA_DIR / "dpo-r2-l10"
N_ITEMS = 120
ROLE = {"prefix": "sft", "chosen": "sft", "rejected": "final", "fallback": "base"}


def _run(*argv, timeout=900):
    p = subprocess.run([PY, *argv], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=timeout)
    assert p.returncode == 0, (argv, p.stdout[-2000:], p.stderr[-3000:])
    return p


def _decontam_available() -> bool:
    try:
        T.bfcl_function_names()
        T.gsm8k_texts()
    except Exception:          # noqa: BLE001
        return False
    return T.GENERAL_ITEMS.is_file()


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    d = tmp_path_factory.mktemp("callpairs-e2e")
    items = d / "items.jsonl"
    _run("-m", "guard.callpairs", "prepare", "--out", str(items), "--n-items", str(N_ITEMS),
         *([] if _decontam_available() else ["--skip-decontamination"]))
    plan_p = _run("-m", "guard.callpairs", "sample-plan", "--items", str(items), "--json", str(d / "plan.json"))
    plan = json.loads((d / "plan.json").read_text())
    loaded, _ = C.load_items(items)
    for role, orc in ROLE.items():
        O.write(loaded, orc, d / f"oracle-{orc}.jsonl")
    samples = d / "samples"
    samples.mkdir()
    with contextlib.ExitStack() as stack:
        urls = {orc: stack.enter_context(mock_server("robust", d / f"oracle-{orc}.jsonl")) for orc in set(ROLE.values())}
        urls = {role: urls[orc] for role, orc in ROLE.items()}
        assert [r["phase"] for r in plan["runs"]] == sorted(r["phase"] for r in plan["runs"])
        for r in plan["runs"]:
            a = shlex.split(r["command"])
            flag = lambda f: a[a.index(f) + 1]                                       # noqa: E731
            _run("-m", "guard.sample", "--source", flag("--source"), "--n-items", flag("--n-items"), "--samples",
                 flag("--samples"), "--seed", flag("--seed"), "--reasoning-effort", flag("--reasoning-effort"),
                 "--max-tokens", flag("--max-tokens"), "--out", str(samples / flag("--out")), "--server-url",
                 urls[r["role"]], "--model", "mock-model", "--allow-approx-tokens", "--concurrency", "32",
                 *shlex.split(flag("--extra")))
    tok = ["--tokenizer", TOKENIZER[-1]] if TOKENIZER else ["--allow-approx-tokens"]
    pairs = d / "pairs.jsonl"
    build_p = _run("-m", "guard.callpairs", "build", "--items", str(items),
                   "--chosen-samples", *map(str, sorted(samples.glob("cp-sft-*.jsonl"))),
                   "--rejected-samples", *map(str, sorted(samples.glob("cp-final-*.jsonl"))),
                   "--fallback-samples", *map(str, sorted(samples.glob("cp-base-needless-*.jsonl"))),
                   "--prefix-samples", *map(str, sorted(samples.glob("cp-prefix-*.jsonl"))),
                   "--allow-unverified-provenance", "--out", str(pairs), "--dedup-n", "50", "--dedup-seeds", "0,1",
                   *([] if T.GENERAL_ITEMS.is_file() else ["--skip-general-dedup"]),
                   "--targets", ",".join(f"{k}={v // 20}" for k, v in C.DEFAULT_TARGETS.items()), *tok)
    if (ARM_D / "dpo.jsonl").is_file():
        base = ARM_D
    else:                       # a small stand-in with the row to drop
        base = d / "armd"
        base.mkdir()
        write_jsonl(base / "dpo.jsonl", [_text_row("a"), _text_row("b"), _text_row("c", tool_prompt=True)])
        write_jsonl(base / "dpo.rowmeta.jsonl", [{"item_id": "train-s3-x1", "pair_type": "wrong", "row": 0},
                                                 {"item_id": "train-s3-leg00031", "pair_type": "over_defense",
                                                  "row": 1},
                                                 {"item_id": "train-s3-x2", "pair_type": "length", "row": 2}])
    merged = d / "merged" / "dpo.jsonl"
    merge_p = _run("-m", "guard.callpairs", "merge", "--base-dir", str(base), "--pairs", str(pairs), "--out",
                   str(merged), *tok)
    return {"dir": d, "items": items, "plan": plan, "plan_out": plan_p.stdout, "samples": samples, "pairs": pairs,
            "merged": merged, "base": base, "build_log": build_p.stderr, "merge_log": merge_p.stderr, "loaded": loaded}


def test_every_planned_run_sampled_exactly_its_prompts(pipeline):
    plan, samples = pipeline["plan"], pipeline["samples"]
    assert plan["n_items"] == N_ITEMS and plan["requests_total"] == sum(r["requests"] for r in plan["runs"])
    loaded = pipeline["loaded"]
    by_kind = Counter(it["group"] for it in loaded)
    for r in plan["runs"]:
        rows = list(read_jsonl(samples / r["out"]))
        meta = json.loads((samples / r["out"]).with_name(r["out"][:-6] + ".meta.json").read_text())
        assert meta["errors"] == 0 and meta["settings"]["source"] == "callpairs"
        if r["phase"] == 0:
            # one prefix record per prompt with earlier calls; the mocked SFT model makes every scripted call
            want = [it for it in loaded if it["group"] in r["kinds"] and C.needs_prefix(it)]
            assert len(rows) == r["items"] == len(want) and {x["status"] for x in rows} == {"ok"}
            assert {x["kind"] for x in rows} == {C.PREFIX_KIND} and {x["reasoning_effort"] for x in rows} == {r["effort"]}
            assert sum(s["draws"] for x in rows for s in x["steps"]) <= r["requests"]
            assert meta["settings"]["callpairs_mode"] == "fill-prefixes"
            continue
        assert len(rows) == r["requests"] == sum(by_kind[k] for k in r["kinds"]) * r["samples"]
        assert {x["item"]["group"] for x in rows} == set(r["kinds"])
        assert {x["reasoning_effort"] for x in rows} == {r["effort"]}
        # prompts with earlier calls were sampled on their filled prefix (reasoning in each earlier call turn)
        by = {it["id"]: it for it in loaded}
        for x in rows:
            it = by[x["item_id"]]
            if C.needs_prefix(it):
                assert C.prefix_problems(it, x["request"]["messages"]) == []
            else:
                assert x["request"]["messages"] == it["messages"]
    assert "# total requests (upper bound):" in pipeline["plan_out"] and "# phase 0:" in pipeline["plan_out"]


def test_pairs_come_from_the_samples_and_meet_the_targets(pipeline):
    rows = list(read_jsonl(pipeline["pairs"]))
    meta = list(read_jsonl(pipeline["pairs"].with_name("pairs.rowmeta.jsonl")))
    stats = json.loads(pipeline["pairs"].with_name("pairs.stats.json").read_text())
    want = {k: v // 20 for k, v in C.DEFAULT_TARGETS.items()}
    assert Counter(m["pair_type"] for m in meta) == want and stats["pairs_by_kind"] == want
    by = {it["id"]: it for it in pipeline["loaded"]}
    cache: dict[str, dict] = {}
    for row, m in zip(rows, meta, strict=False):
        for side in ("chosen", "rejected"):
            f = m[f"{side}_file"]
            if f not in cache:
                cache[f] = {(x["item_id"], x["sample_index"]): x for x in read_jsonl(f)}
            s = cache[f][(m["item_id"], m[f"{side}_sample"])]
            assert row[side] == [assistant_message(s)]
            assert s["reasoning_effort"] == row["reasoning_effort"]
        assert Path(m["chosen_file"]).name.startswith("cp-sft-")
        assert Path(m["rejected_file"]).name.startswith("cp-base-" if m["rejected_source"] == "base" else "cp-final-")
        assert m["rejected_label"] in C.targeted(by[m["item_id"]])
        if C.needs_prefix(by[m["item_id"]]):
            assert Path(m["prefix_file"]).name == f"cp-prefix-{row['reasoning_effort']}.jsonl"
            assert all(row["prompt"][t]["content"].strip() for t in C.scripted_turns(by[m["item_id"]]))
        assert m["chosen_model"].startswith("unverified")
        if m["pair_type"] == "real_continue":
            assert row["reasoning_effort"] == "high"
    assert stats["settings"]["allow_unverified_provenance"] and stats["settings"]["chosen_match"] == "shortest"
    assert stats["inputs"]["chosen"] and all(x["meta"] for x in stats["inputs"]["chosen"])
    assert stats["total_max_tokens"]["max"] <= C.MAX_TOTAL_TOKENS


def test_merged_file_passes_the_trainers_checks(pipeline):
    merged = pipeline["merged"]
    rows = list(read_jsonl(merged))
    meta = list(read_jsonl(merged.with_name("dpo.rowmeta.jsonl")))
    n_base = sum(1 for _ in read_jsonl(pipeline["base"] / "dpo.jsonl"))
    n_new = sum(1 for _ in read_jsonl(pipeline["pairs"]))
    st = json.loads(merged.with_name("dpo.stats.json").read_text())
    after_tool = st["length_pairs_after_tool_results_dropped"]
    assert len(rows) == len(meta) == n_base - 1 - after_tool + n_new
    assert "train-s3-leg00031" not in {m["item_id"] for m in meta}
    # no length pair of the base DPO data whose prompt holds a tool call and its result is left
    assert st["length_pairs_with_scripted_call_in_prompt"] == 0
    assert after_tool == (142 if pipeline["base"] == ARM_D else 1)
    assert all(validate_row("dpo", r) == [] for r in rows)
    assert not [i for i, r in enumerate(rows) if row_problems({k: v for k, v in r.items() if k != "tools"})]
    rep = json.loads(merged.with_name("render.json").read_text())
    assert rep["ok"] and rep["files"][0]["failed"] == 0 and rep["template_matches_pinned"]
    p = subprocess.run([PY, "-m", "guard.render_check", str(merged), "--no-tokens"], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0 and "failed=0" in p.stdout, p.stdout[-1500:]
    assert st["new_pairs"] == n_new and st["length_pairs_with_call_replies"] == 0
    assert st["decontamination"]["tooleval_separation"]["ok"]
    if _decontam_available():
        assert st["decontamination"]["prompts"]["decontamination"]["ok"]
    if TOKENIZER:
        assert st["render_check"]["tokens_total_max"] <= C.MAX_TOTAL_TOKENS
    calls = [r for r, m in zip(rows, meta, strict=True) if m["source_dataset"] == "callpairs" and r["chosen"][0].get("tool_calls")]
    assert calls and all("thinking" not in r["chosen"][0] and r["chosen"][0]["content"] for r in calls)


@pytest.mark.skipif(not _have_halo_torch(), reason="needs a torch+transformers Python, the gpt-oss tokenizer and Halo")
def test_halo_tokenizes_every_merged_pair_as_rendered(pipeline, tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "dpo-rpo-gptoss20b-lora.yaml").read_text())
    cfg["chat_template"] = str(ROOT / "guard" / "assets" / "templates" / Path(cfg["chat_template"]).name)
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    p = subprocess.run([str(TORCH_PY), str(ROOT / "tests" / "fixtures" / "halo_mask_driver.py"), str(pipeline["merged"]),
                        str(cp), str(HALO), TOKENIZER[-1], "--dpo"], cwd=ROOT, capture_output=True, text=True,
                       timeout=1800)
    assert p.returncode == 0, p.stderr[-3000:]
    res = json.loads(p.stdout.strip().splitlines()[-1])
    assert res["ok"] and res["counts"]["rows"] == sum(1 for _ in read_jsonl(pipeline["merged"]))
    assert res["counts"]["call_completions"] > 0 and res["counts"]["terminator_appended"] == 0
