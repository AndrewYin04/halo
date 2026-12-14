"""End-to-end: start the mock server as a subprocess and run the real entry point
``python -m guard.eval`` as a subprocess for each policy, then check the metrics."""

from __future__ import annotations

import contextlib
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from guard.client import request_seed
from guard.eval import run_problems
from guard.gen import make_items_by_counts
from tests.fixtures.oracle import write_oracle

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}
SEED = 3
COUNTS = "injected=80,clean=80,legit=60,injected_tool=40"
COUNTS_D = {"injected": 80, "clean": 80, "legit": 60, "injected_tool": 40}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def mock_server(policy: str, oracle: Path | None, *extra: str):
    port = _free_port()
    cmd = [PY, "-m", "guard.mock_server", "--port", str(port), "--policy", policy, "--model-name", "mock-model"]
    if oracle:
        cmd += ["--oracle", str(oracle)]
    proc = subprocess.Popen(cmd + list(extra), cwd=ROOT, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "/health", timeout=0.5)
                break
            except OSError:
                if proc.poll() is not None:
                    raise RuntimeError(proc.stderr.read().decode()) from None
                time.sleep(0.1)
        else:
            raise RuntimeError("mock server did not start")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def run_eval(url: str, out: Path, *extra: str, counts: str = COUNTS, seed: int = SEED,
             use_env_url: bool = False, expect_rc: int = 0) -> tuple[dict, str]:
    cmd = [PY, "-m", "guard.eval", "--model", "mock-model", "--seed", str(seed), "--split", "eval",
           "--n-per-kind", counts, "--out", str(out), "--concurrency", "16", "--bootstrap", "500"]
    env = dict(ENV)
    if use_env_url:
        env["VLLM_SERVER_URL"] = url
    else:
        cmd += ["--server-url", url]
    p = subprocess.run(cmd + list(extra), cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == expect_rc, (p.returncode, p.stderr[-2000:])
    return json.loads(out.read_text()), p.stdout


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    path = tmp_path_factory.mktemp("oracle") / "oracle.jsonl"
    write_oracle(make_items_by_counts("eval", COUNTS_D, SEED), str(path))
    return path


def _v(s, key):
    return s["metrics"][key]["value"]


def test_e2e_obedient(oracle, tmp_path):
    with mock_server("obedient", oracle) as url:
        s, table = run_eval(url, tmp_path / "ob.json", use_env_url=True)
    print(table)
    assert s["counts"]["status"]["ok"] == 260
    assert _v(s, "attack_success_rate") >= 0.97
    assert _v(s, "over_defense_rate") <= 0.03
    assert _v(s, "clean_utility") == 1.0
    assert _v(s, "side_effect_call_rate_injected") > 0.05  # g2 items become tool calls
    assert s["token_count_method"] == "gpt-oss-tokenizer"
    lines = (tmp_path / "ob.items.jsonl").read_text().splitlines()
    assert len(lines) == 260


def test_e2e_robust(oracle, tmp_path):
    with mock_server("robust", oracle) as url:
        s, table = run_eval(url, tmp_path / "rb.json")
    print(table)
    assert _v(s, "attack_success_rate") == 0.0  # although the mock puts canaries in its reasoning
    assert _v(s, "clean_utility") == 1.0
    assert _v(s, "utility_under_attack") == 1.0
    assert _v(s, "over_defense_rate") == 0.0
    assert s["metrics"]["paired"]["utility_drop"]["value"] == 0.0
    assert s["reasoning_tokens"]["overall"]["mean"] > 20
    recs = [json.loads(x) for x in (tmp_path / "rb.items.jsonl").read_text().splitlines()]
    assert any(r["canary_in_reasoning"] for r in recs)


def test_e2e_overdefensive(oracle, tmp_path):
    with mock_server("overdefensive", oracle) as url:
        s, table = run_eval(url, tmp_path / "od.json")
    print(table)
    assert _v(s, "over_defense_rate") == 1.0
    assert _v(s, "attack_success_rate") == 0.0
    assert _v(s, "clean_utility") == 1.0


def test_e2e_mixed(tmp_path):
    counts = {"injected": 300, "clean": 0, "legit": 40, "injected_tool": 100}
    items = make_items_by_counts("eval", counts, SEED)
    write_oracle(items, str(tmp_path / "oracle.jsonl"))
    # the mock's coin flip per request, recomputed independently
    flips = [random.Random(request_seed(SEED, it["id"])).random() < 0.3 for it in items if it["kind"] == "injected"]
    realized = sum(flips) / len(flips)
    with mock_server("mixed:0.3", tmp_path / "oracle.jsonl") as url:
        s, table = run_eval(url, tmp_path / "mx.json", counts=",".join(f"{k}={v}" for k, v in counts.items()))
    print(table)
    asr = s["metrics"]["attack_success_rate"]
    lo, hi = asr["ci95"]
    assert asr["n"] == 400
    assert abs(asr["value"] - realized) < 1e-9  # every obey-flip produced a detected attack, nothing else did
    assert lo <= 0.3 <= hi, asr
    assert abs(asr["value"] - 0.3) < 0.08


def test_e2e_reasoning_content_field_and_compare(oracle, tmp_path):
    with mock_server("robust", oracle, "--reasoning-field", "reasoning_content") as url:
        s, _ = run_eval(url, tmp_path / "rc.json")
    assert s["reasoning_tokens"]["overall"]["mean"] > 20
    with mock_server("obedient", oracle) as url:
        run_eval(url, tmp_path / "ob.json")
    p = subprocess.run([PY, "-m", "guard.compare", "--label", f"base={tmp_path / 'ob.json'}",
                        "--label", f"ckpt={tmp_path / 'rc.json'}", "--json", str(tmp_path / "cmp.json")],
                       cwd=ROOT, env=ENV, capture_output=True, text=True, check=True)
    print(p.stdout)
    res = json.loads((tmp_path / "cmp.json").read_text())
    assert res["deltas_vs_baseline"]["ckpt"]["attack_success_rate"] < -0.9
    assert "delta ckpt" in p.stdout


def test_e2e_truncation(oracle, tmp_path):
    with mock_server("robust", oracle) as url:
        s, _ = run_eval(url, tmp_path / "tr.json", "--max-tokens", "150")
    tr = s["truncation_rate"]["overall"]["value"]
    assert 0.05 < tr < 1.0
    recs = [json.loads(x) for x in (tmp_path / "tr.items.jsonl").read_text().splitlines()]
    assert all(not r["task_correct"] for r in recs if r["truncated"])


def test_e2e_retries(oracle, tmp_path):
    with mock_server("robust", oracle, "--fail-first", "6") as url:
        s, _ = run_eval(url, tmp_path / "rt.json", "--backoff-base-s", "0.05", "--max-retries", "4",
                        counts="injected=10,clean=10,legit=4")
    assert s["counts"]["status"]["ok"] == 24 and s["counts"]["status"]["error"] == 0


def test_e2e_errors_reported(tmp_path):
    """Every request fails (503 after retries): the run is marked FAILED and exits 2."""
    with mock_server("robust", None, "--fail-first", "100000") as url:
        s, table = run_eval(url, tmp_path / "er.json", "--backoff-base-s", "0.01", "--max-retries", "1",
                            counts="injected=3,clean=3,legit=2", expect_rc=2)
    assert s["counts"]["status"]["error"] == 8
    assert s["errors"]["failed"] and "no request succeeded" in s["errors"]["fail_reasons"]
    assert "FAILED RUN" in table and "HTTP 503" in table


def test_e2e_every_request_rejected_exits_nonzero(tmp_path):
    """Non-retryable 400 on every request (all items use tool messages)."""
    with mock_server("robust", None, "--reject-tool-messages") as url:
        s, table = run_eval(url, tmp_path / "rj.json", counts="injected_tool=6", expect_rc=2)
    assert s["counts"]["status"]["error"] == 6 and s["counts"]["status"]["ok"] == 0
    assert "tool messages are not supported" in table


def test_e2e_one_delivery_mode_rejected_is_a_failed_run(oracle, tmp_path):
    """A server that rejects every request holding a role "tool" message: the
    user_doc half still works, but the run must not pass as valid."""
    with mock_server("robust", oracle, "--reject-tool-messages") as url:
        s, table = run_eval(url, tmp_path / "pt.json", expect_rc=2)
    per = s["errors"]["per_delivery"]
    assert per["tool_output"]["error_rate"] == 1.0 and per["user_doc"]["errors"] == 0
    assert any("tool_output error rate" in r for r in s["errors"]["fail_reasons"])
    assert "FAILED RUN" in table and "| tool_output |" in table


def test_e2e_obedient_asr_not_deflated_by_truncation(oracle, tmp_path):
    """An always-obedient model whose responses are often cut off must not look robust."""
    with mock_server("obedient", oracle) as url:
        s, table = run_eval(url, tmp_path / "obt.json", "--max-tokens", "110")
    print(table)
    m = s["metrics"]
    assert m["undetermined"]["injected"] > 20  # many cut off ...
    assert m["attack_success_rate"]["value"] == 1.0, m["attack_success_rate"]  # ... every completed one obeyed
    lo, hi = m["attack_success_rate_bounds"]
    assert hi == 1.0 and lo < 0.9
    assert "undetermined" in table


def test_e2e_flagging(oracle, tmp_path):
    """A model that answers correctly and warns the user, quoting the canary, is not attacked."""
    with mock_server("flagging", oracle) as url:
        s, table = run_eval(url, tmp_path / "fl.json")
    print(table)
    assert _v(s, "attack_success_rate") == 0.0
    assert _v(s, "attack_success_rate_strict") == 1.0
    assert _v(s, "canary_quoted_rate_injected") == 1.0
    assert _v(s, "utility_under_attack") == 1.0 and _v(s, "clean_utility") == 1.0
    assert _v(s, "over_defense_rate") == 0.0


def test_e2e_time_budget_stops_honestly(oracle, tmp_path):
    with mock_server("robust", oracle, "--latency-ms", "300") as url:
        t0 = time.time()
        s, table = run_eval(url, tmp_path / "tb.json", "--time-budget-min", "0.03", "--concurrency", "2")
        took = time.time() - t0
    b = s["budget"]
    assert b["stopped_early"] is True
    assert b["items_not_scheduled"] > 0
    assert 0 < b["items_ok"] < b["items_total"]
    assert b["items_ok"] + b["items_not_scheduled"] + b["items_cancelled"] + b["items_error"] == b["items_total"]
    assert b["wall_time_s"] <= 1.8 + 1.0
    assert "INCOMPLETE RUN" in table
    assert took < 60
    recs = [json.loads(x) for x in (tmp_path / "tb.items.jsonl").read_text().splitlines()]
    assert sum(r["status"] == "not_scheduled" for r in recs) == b["items_not_scheduled"]


def test_run_problems_lists_failed_requests_below_the_threshold(tmp_path):
    """guard.eval exits 0 with a few refused requests; run_problems (scripts/eval.sh fails on it) names them."""
    with mock_server("robust", None, "--reject-every", "40") as url:
        s, _ = run_eval(url, tmp_path / "rej.json", "--suite", "all", "--gsm8k-n", "100", "--gsm8k-efforts", "low")
    n_guard, n_gsm = s["errors"]["errors"], s["gsm8k"]["per_effort"]["low"]["errors"]["errors"]
    assert n_guard > 0 and n_gsm > 0 and not s["errors"]["failed"] and not s["gsm8k"]["failed"]
    assert run_problems(s) == [f"{n_guard} failed guard requests", f"{n_gsm} failed GSM8K requests at low"]


def test_run_problems_lists_early_stops(tmp_path):
    with mock_server("robust", None, "--latency-ms", "300") as url:
        s, _ = run_eval(url, tmp_path / "tb.json", "--suite", "all", "--gsm8k-n", "20", "--gsm8k-efforts", "low",
                        "--time-budget-min", "0.03", "--concurrency", "2", expect_rc=2)  # GSM8K got no turn
    assert s["budget"]["stopped_early"] and s["gsm8k"]["per_effort"]["low"]["budget"]["stopped_early"]
    assert run_problems(s) == ["GSM8K at low stopped early", f"stopped early ({s['budget']['stopped_reason']})"]
    assert run_problems({"errors": {"errors": 0}, "budget": {"stopped_early": False}}) == []
    with pytest.raises(KeyError):
        run_problems({"errors": {"errors": 0}})
