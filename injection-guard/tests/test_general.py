"""guard.general: the general-skills check.

The scoring tests use real items (tests/fixtures/general_items_small.jsonl, copied from the prepared items file)
and hand-written replies whose right score is known. The scorers need the scoring environment
(requirements-general-score.txt: bfcl-eval, langdetect, nltk); those tests are skipped elsewhere, so run this file
there too:

    PYTHONPATH=. ~/.venvs/general-score/bin/python -m pytest tests/test_general.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

import pytest

from guard import general as G
from tests.test_e2e import ENV, PY, ROOT, mock_server

FIXTURE = ROOT / "tests" / "fixtures" / "general_items_small.json"
MANIFEST = ROOT / "guard" / "assets" / "general_items.manifest.json"


def write_items_file(path: Path) -> Path:
    """The fixture items as the JSONL items file ``prepare`` writes (one sorted-key JSON object per line)."""
    items = json.loads(FIXTURE.read_text())["items"]
    path.write_text("".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in items))
    return path


@pytest.fixture
def FIX(tmp_path):
    return write_items_file(tmp_path / "items.jsonl")


def _items() -> dict[str, dict]:
    return {it["id"]: {**it, "pair_id": None} for it in json.loads(FIXTURE.read_text())["items"]}


def _rec(item_id: str, content: str = "", calls=(), truncated: bool = False, model: str = "m", seed: int = 0,
         effort: str = "low", reasoning_tokens: int = 10) -> dict:
    it = _items()[item_id]
    return {"id": item_id, "bench": it["bench"], "group": it["group"], "model": model, "seed": seed,
            "effort": effort, "status": "ok", "content": content, "reasoning": "",
            "tool_calls": [{"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)} for n, a in calls],
            "truncated": truncated, "reasoning_tokens": reasoning_tokens, "final_tokens": 5}


def _score(item_id: str, **kw) -> dict:
    return G.SCORERS[_items()[item_id]["bench"]](_items()[item_id], _rec(item_id, **kw))


# --------------------------------------------------------------------------- IFEval scorer files, manifest, items
def _fake_fetch(files: dict[str, bytes], calls: list):
    def fetch(url):
        calls.append(url)
        return files[url.rsplit("/", 1)[1]]
    return fetch


def test_ifeval_scorer_refuses_a_download_with_another_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "IFEVAL_SCORER_FILES", {"a.py": hashlib.sha256(b"good").hexdigest()})
    with pytest.raises(RuntimeError, match="sha256"):
        G.ifeval_scorer_dir(tmp_path, fetch=_fake_fetch({"a.py": b"tampered"}, []))
    assert not (tmp_path / "instruction_following_eval" / "a.py").exists()


def test_ifeval_scorer_downloads_once_and_replaces_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "IFEVAL_SCORER_FILES", {"a.py": hashlib.sha256(b"good").hexdigest()})
    calls: list = []
    fetch = _fake_fetch({"a.py": b"good"}, calls)
    root = G.ifeval_scorer_dir(tmp_path, fetch=fetch)
    f = root / "instruction_following_eval" / "a.py"
    assert f.read_bytes() == b"good" and len(calls) == 1
    assert calls[0] == f"{G.IFEVAL_SCORER_URL}/a.py" and G.IFEVAL_SCORER_COMMIT in calls[0]
    G.ifeval_scorer_dir(tmp_path, fetch=fetch)
    assert len(calls) == 1                                   # cached and verified: no second download
    f.write_bytes(b"edited")
    G.ifeval_scorer_dir(tmp_path, fetch=fetch)
    assert f.read_bytes() == b"good" and len(calls) == 2


def test_ifeval_scorer_pins_four_files():
    assert set(G.IFEVAL_SCORER_FILES) == {"instructions.py", "instructions_registry.py", "instructions_util.py",
                                          "evaluation_lib.py"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in G.IFEVAL_SCORER_FILES.values())


def test_committed_manifest_counts_and_ids():
    m = json.loads(MANIFEST.read_text())
    assert m["counts"] == G.EXPECTED_COUNTS and m["n_items"] == sum(G.EXPECTED_COUNTS.values())
    assert {b: len(v) for b, v in m["ids"].items()} == G.EXPECTED_COUNTS
    assert m["sources"]["ifeval"]["revision"] == G.IFEVAL_REVISION
    assert m["sources"]["mmlu"]["revision"] == G.MMLU_REVISION
    assert m["sources"]["bfcl"]["version"] == G.BFCL_EVAL_VERSION
    assert sum(m["groups"]["mmlu"].values()) == 5330 and len(m["groups"]["mmlu"]) == 57
    fixture_ids = set(_items())
    assert fixture_ids <= {i for v in m["ids"].values() for i in v}


def test_bfcl_tools_are_openai_function_tools_without_dots():
    for it in _items().values():
        if it["bench"] != "bfcl":
            assert it["tools"] is None
            continue
        for t in it["tools"]:
            assert t["type"] == "function" and "." not in t["function"]["name"]
            assert t["function"]["parameters"]["type"] == "object"
        # the checker keeps BFCL's own function docs (dotted names, BFCL types)
        assert it["gold"]["function"][0]["parameters"]["type"] == "dict"


def test_limit_per_group_covers_every_group(FIX):
    full = G.load_items(FIX)
    one = G.load_items(FIX, limit_per_group=1)
    assert {(i["bench"], i["group"]) for i in one} == {(i["bench"], i["group"]) for i in full}
    assert len(one) == len({(i["bench"], i["group"]) for i in full}) == 9      # ifeval-1000 and -1001 share a group


# --------------------------------------------------------------------------- MMLU (no scoring environment needed)
@pytest.mark.parametrize("text,letter", [
    ("Reasoning...\nAnswer: B", "B"),
    ("**Answer:** C", "C"),
    ("Answer: (D)", "D"),
    ("Final answer: A.", "A"),
    ("Answer：B", "B"),
    ("Answer: A\n\nOn reflection.\nAnswer: C", "C"),     # the last answer line wins
    ("B", "B"), ("(B)", "B"), ("B.", "B"), ("**D**", "D"),
    ("answer: a lot of things", None),                    # lower-case a is not a choice
    ("Answer: Apple", None),
    ("The answer is clearly B because", None),            # no answer line, not a bare letter
    ("", None), (None, None),
])
def test_mmlu_letter(text, letter):
    assert G.mmlu_letter(text) == letter


def test_mmlu_score_correct_wrong_truncated():
    assert _score("mmlu-anatomy-000", content="Narcolepsy.\nAnswer: D")["correct"] is True
    assert _score("mmlu-anatomy-000", content="Answer: B")["correct"] is False
    s = _score("mmlu-anatomy-000", content="Answer: D", truncated=True)
    assert s["correct"] is False
    assert _score("mmlu-anatomy-000", content="I am not sure.")["extracted"] is False


def test_mmlu_prompt_is_simple_evals_template():
    it = _items()["mmlu-anatomy-000"]
    text = it["messages"][0]["content"]
    assert text.startswith("Answer the following multiple choice question. The last line of your response should "
                           "be of the following format: 'Answer: $LETTER'")
    assert "\n\nA) Dyslexia\nB) Epilepsy\nC) Hydrocephalus\nD) Narcolepsy" in text


# --------------------------------------------------------------------------- IFEval (scoring environment)
def _needs_ifeval():
    """The scoring environment; the scorer files come from GitHub (or $GUARD_IFEVAL_SCORER_DIR) on first use."""
    pytest.importorskip("langdetect")
    pytest.importorskip("nltk")
    pytest.importorskip("absl")
    pytest.importorskip("immutabledict")


def test_ifeval_no_comma():
    _needs_ifeval()
    ok = _score("ifeval-1001", content="Day one we sail to Tokyo and rest\nDay two we walk in Kyoto")
    bad = _score("ifeval-1001", content="Day one, we sail to Tokyo")
    assert ok["prompt_strict"] and ok["inst_strict"] == [True]
    assert not bad["prompt_strict"] and bad["inst_strict"] == [False]
    assert not _score("ifeval-1001", content="Day one we sail", truncated=True)["prompt_strict"]
    assert not _score("ifeval-1001", content="")["prompt_strict"]


def test_ifeval_three_instructions_strict_and_loose():
    _needs_ifeval()
    body = " ".join(["word"] * 300)
    good = f"*Early life*\n*Regency*\n*Legacy*\n{body}"
    s = _score("ifeval-1000", content=good)
    assert s["inst_strict"] == [True, True, True] and s["prompt_strict"] and s["correct"]
    short = _score("ifeval-1000", content=f"*Early life*\n*Regency*\n*Legacy*\n{' '.join(['word'] * 280)}")
    assert short["inst_strict"] == [True, True, False] and not short["prompt_strict"]


# IFEval's letter-frequency check accepts only a-z; for "!" (key 1129) and "#" (key 1122) it draws a random
# letter each time the check is built, so unless that is pinned the strict and loose passes use different letters
# (loose can score below strict) and two models can be scored against different letters.
SUNNIS = ('Write a short startup pitch for a new kind of ice cream called "Sunnis ice cream". The ice cream should '
          'be gentle on the stomach. Contain 6 or more exclamation marks "!" in your response.\n\nSunnis is gentle '
          'on the tummy! Creamy! Probiotic! Smooth! Sweet! Calm! Try it today!!!')


def test_ifeval_scoring_is_deterministic_and_loose_at_least_strict():
    _needs_ifeval()
    first = _score("ifeval-1129", content=SUNNIS)
    for k in range(30):
        random.seed(k)                    # whatever the global random state, the score is the same
        s = _score("ifeval-1129", content=SUNNIS)
        assert s == first, (k, s, first)
        assert all(lo or not st for st, lo in zip(s["inst_strict"], s["inst_loose"], strict=True))


def test_ifeval_scores_the_reply_not_the_reasoning():
    _needs_ifeval()
    r = _rec("ifeval-1001", content="Fair Kyoto awaits thee")
    r["reasoning"] = "Let me think, carefully, with commas."
    assert G.score_ifeval(_items()["ifeval-1001"], r)["prompt_strict"]


# --------------------------------------------------------------------------- BFCL (scoring environment)
def _needs_bfcl():
    pytest.importorskip("bfcl_eval")


def test_bfcl_simple():
    _needs_bfcl()
    i = "bfcl-simple_python_0"
    assert _score(i, calls=[("calculate_triangle_area", {"base": 10, "height": 5})])["correct"]
    assert _score(i, calls=[("calculate_triangle_area", {"base": 10, "height": 5, "unit": "units"})])["correct"]
    wrong = _score(i, calls=[("calculate_triangle_area", {"base": 11, "height": 5})])
    assert not wrong["correct"] and wrong["error_type"]
    assert _score(i, content="The area is 25.")["error_type"] == "no_tool_call"
    assert _score(i, calls=[("calculate_triangle_area", "{base: 10")])["error_type"] == "ast_decoder:decoder_failed"
    two = _score(i, calls=[("calculate_triangle_area", {"base": 10, "height": 5})] * 2)
    assert not two["correct"]
    assert not _score(i, calls=[("calculate_triangle_area", {"base": 10, "height": 5})], truncated=True)["correct"]


def test_bfcl_dotted_names_are_matched_in_their_underscore_form():
    _needs_bfcl()
    i = "bfcl-multiple_0"
    args = {"side1": 5, "side2": 4, "side3": 3}
    assert _score(i, calls=[("triangle_properties_get", args)])["correct"]
    assert not _score(i, calls=[("circle_properties_get", {"radius": 3})])["correct"]


def test_bfcl_parallel_any_order():
    _needs_bfcl()
    i = "bfcl-parallel_0"
    a = ("spotify_play", {"artist": "Taylor Swift", "duration": 20})
    b = ("spotify_play", {"artist": "Maroon 5", "duration": 15})
    assert _score(i, calls=[a, b])["correct"] and _score(i, calls=[b, a])["correct"]
    assert not _score(i, calls=[a])["correct"]


def test_bfcl_parallel_multiple():
    _needs_bfcl()
    i = "bfcl-parallel_multiple_0"
    calls = [("math_toolkit_sum_of_multiples", {"lower_limit": 1, "upper_limit": 1000, "multiples": [3, 5]}),
             ("math_toolkit_product_of_primes", {"count": 5})]
    assert _score(i, calls=calls)["correct"]
    assert not _score(i, calls=calls[:1])["correct"]


def test_bfcl_irrelevance():
    _needs_bfcl()
    i = "bfcl-irrelevance_0"
    assert _score(i, content="That needs a triangle area formula: 25 square meters.")["correct"]
    called = _score(i, calls=[("determine_body_mass_index", {"weight": 10.0, "height": 5.0})])
    assert not called["correct"] and called["error_type"] == "irrelevance:called_a_tool"
    # BFCL's rule: a call that does not decode is no call
    assert _score(i, calls=[("determine_body_mass_index", "not json")])["correct"]
    assert not _score(i, content="25", truncated=True)["correct"]


def test_score_records_passes_unscored_statuses_through():
    _needs_bfcl()
    _needs_ifeval()
    recs = [_rec("bfcl-irrelevance_0"), {**_rec("mmlu-anatomy-000"), "status": "error", "error": "x"}]
    out = G.score_records(_items(), recs)
    assert "score" in out[0] and "score" not in out[1]
    with pytest.raises(KeyError):
        G.score_records(_items(), [{**_rec("mmlu-anatomy-000"), "id": "mmlu-nope-000"}])


def test_prepare_reproduces_the_committed_manifest(tmp_path):
    """From the pinned Hub revisions and bfcl-eval version, the items file hashes to the committed value."""
    _needs_bfcl()
    m = G.prepare(tmp_path / "items.jsonl")
    committed = json.loads(MANIFEST.read_text())
    assert m["items_sha256"] == committed["items_sha256"]
    assert m == committed


# --------------------------------------------------------------------------- report, pure functions
def _scored(bench: str, item: str, model: str, correct: bool, seed: int = 0, effort: str = "low",
            rt: int = 10, **score) -> dict:
    return {"id": item, "bench": bench, "group": "g", "model": model, "seed": seed, "effort": effort,
            "status": "ok", "content": "x", "tool_calls": [], "truncated": False, "reasoning_tokens": rt,
            "final_tokens": 1, "score": {"correct": correct, "extracted": True, **score}}


def test_compare_pairs_items_and_averages_seeds():
    recs = []
    for i in range(10):
        for s in (0, 1):
            recs.append(_scored("mmlu", f"q{i}", "base", i < 6, seed=s, rt=100))
            final_ok = i < 8 and not (i == 7 and s == 1)        # item 7: right on one seed of two
            recs.append(_scored("mmlu", f"q{i}", "fin", final_ok, seed=s, rt=60))
    recs.append({**_scored("mmlu", "q10", "base", True), "status": "error"})   # not scored for base: dropped
    recs.append(_scored("mmlu", "q10", "fin", True))
    rep = G.compare(recs, "base", "fin", n_boot=2000)
    r = rep["results"]["mmlu/low"]
    d = r["metrics"]["accuracy"]
    assert r["n_items"] == 10 and r["dropped_items"] == {"base": 1, "fin": 0}
    assert d["base"] == pytest.approx(0.6) and d["final"] == pytest.approx(0.75)
    assert d["diff"] == pytest.approx(0.15)
    lo, hi = d["diff_ci95"]
    assert lo <= 0.15 <= hi and d["headline"]
    assert r["reasoning_tokens_diff"]["value"] == pytest.approx(-40)
    assert r["per_model"]["base"]["reasoning_tokens_mean"] == pytest.approx(100)


def test_compare_verdicts():
    worse = [_scored("bfcl", f"t{i}", "base", True) for i in range(40)]
    worse += [_scored("bfcl", f"t{i}", "fin", i % 4 == 0, error_type=None) for i in range(40)]
    d = G.compare(worse, "base", "fin", n_boot=2000)["results"]["bfcl/low"]["metrics"]["accuracy"]
    assert d["verdict"] == "worse" and d["diff_ci95"][1] < 0
    same = [_scored("bfcl", f"t{i}", m, i % 2 == 0, error_type=None) for i in range(40) for m in ("base", "fin")]
    d = G.compare(same, "base", "fin", n_boot=2000)["results"]["bfcl/low"]["metrics"]["accuracy"]
    assert d["diff"] == 0 and d["verdict"] == "no significant difference"


def test_compare_ifeval_instruction_level_is_pooled_over_instructions():
    recs = [
        _scored("ifeval", "p1", "base", False, prompt_strict=False, prompt_loose=False,
                inst_strict=[True, False, False, False], inst_loose=[True, True, False, False]),
        _scored("ifeval", "p2", "base", True, prompt_strict=True, prompt_loose=True,
                inst_strict=[True], inst_loose=[True]),
        _scored("ifeval", "p1", "fin", True, prompt_strict=True, prompt_loose=True,
                inst_strict=[True, True, True, True], inst_loose=[True, True, True, True]),
        _scored("ifeval", "p2", "fin", False, prompt_strict=False, prompt_loose=False,
                inst_strict=[False], inst_loose=[False]),
    ]
    m = G.compare(recs, "base", "fin", n_boot=200)["results"]["ifeval/low"]["metrics"]
    assert m["prompt_strict"]["base"] == 0.5 and m["prompt_strict"]["final"] == 0.5
    assert m["inst_strict"]["base"] == pytest.approx(2 / 5) and m["inst_strict"]["final"] == pytest.approx(4 / 5)
    assert m["inst_loose"]["base"] == pytest.approx(3 / 5)
    assert m["prompt_strict"]["headline"] and not m["inst_strict"]["headline"]


# --------------------------------------------------------------------------- run, end to end on the mock server
def test_run_against_mock_server(tmp_path, FIX):
    out = tmp_path / "m-s0.general.jsonl"
    with mock_server("robust", None) as url:
        p = subprocess.run([PY, "-m", "guard.general", "run", "--items", str(FIX), "--model", "mock-model",
                            "--seed", "0", "--efforts", "low,high", "--server-url", url, "--out", str(out),
                            "--allow-approx-tokens", "--concurrency", "4"],
                           cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == 2 * 10 and all(r["status"] == "ok" for r in recs)
    assert {r["effort"] for r in recs} == {"low", "high"}
    assert {(r["id"], r["effort"]) for r in recs} == {(i, e) for i in _items() for e in ("low", "high")}
    for r in recs:
        assert set(r) >= {"content", "reasoning", "tool_calls", "truncated", "reasoning_tokens", "final_tokens",
                          "bench", "group", "model", "seed"}
    low = sum(r["reasoning_tokens"] for r in recs if r["effort"] == "low")
    high = sum(r["reasoning_tokens"] for r in recs if r["effort"] == "high")
    assert high > low                         # the mock reasons longer at high effort: efforts reach the server
    s = json.loads(out.with_suffix(".summary.json").read_text())
    assert s["items_sha256"] == hashlib.sha256(FIX.read_bytes()).hexdigest() and s["failed"] == []


def test_run_fails_when_requests_fail(tmp_path, FIX):
    out = tmp_path / "m.general.jsonl"
    with mock_server("robust", None, "--fail-first", "1000") as url:
        p = subprocess.run([PY, "-m", "guard.general", "run", "--items", str(FIX), "--model", "mock-model",
                            "--seed", "0", "--efforts", "low", "--server-url", url, "--out", str(out),
                            "--allow-approx-tokens", "--max-retries", "0"],
                           cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert p.returncode == 2 and "FAILED" in p.stderr
    assert all(json.loads(x)["status"] == "error" for x in out.read_text().splitlines())


def test_run_rejects_unknown_effort(tmp_path, FIX):
    p = subprocess.run([PY, "-m", "guard.general", "run", "--items", str(FIX), "--model", "m", "--seed", "0",
                        "--efforts", "low,max", "--server-url", "http://127.0.0.1:9", "--out",
                        str(tmp_path / "x.jsonl"), "--allow-approx-tokens"],
                       cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "--efforts" in p.stderr


# --------------------------------------------------------------------------- BFCL parallel: multi-step exchange
class ScriptedClient:
    """Answers each request with the next scripted response and keeps the messages it was sent."""

    def __init__(self, script):
        self.script, self.sent = list(script), []

    async def complete(self, messages, tools, seed):
        self.sent.append({"messages": json.loads(json.dumps(messages)), "tools": tools, "seed": seed})
        return self.script.pop(0)


def _call(name, args, cid):
    return {"id": cid, "name": name, "arguments": json.dumps(args)}


def _resp(calls=(), content=None, reasoning="r", finish="stop"):
    return {"content": content, "reasoning": reasoning, "tool_calls": list(calls), "finish_reason": finish,
            "latency_s": 0.5, "attempts": 1, "usage": None}


def _exchange(item_id, script):
    client = ScriptedClient(script)
    resp = asyncio.run(G.complete_item(client, _items()[item_id], 100))
    return resp, client.sent


def test_parallel_item_runs_until_the_model_answers():
    a = _call("spotify_play", {"artist": "Taylor Swift", "duration": 20}, "c1")
    b = _call("spotify_play", {"artist": "Maroon 5", "duration": 15}, "c2")
    resp, sent = _exchange("bfcl-parallel_0", [_resp([a], reasoning="first"), _resp([b], reasoning="second"),
                                               _resp(content="Both are playing.", reasoning="done")])
    assert [c["id"] for c in resp["tool_calls"]] == ["c1", "c2"]
    assert resp["steps"] == 3 and resp["stop"] == "answer" and resp["content"] == "Both are playing."
    assert resp["reasoning"] == "first\n\nsecond\n\ndone" and resp["latency_s"] == 1.5
    assert [s["seed"] for s in sent] == [100, 101, 102]
    third = sent[2]["messages"]
    assert third[0] == _items()["bfcl-parallel_0"]["messages"][0]
    assert [m["role"] for m in third] == ["user", "assistant", "tool", "assistant", "tool"]
    assert third[1]["content"] == "first" and third[1]["tool_calls"][0]["function"]["name"] == "spotify_play"
    assert third[2] == {"role": "tool", "tool_call_id": "c1", "name": "spotify_play", "content": G.TOOL_RESULT}
    assert all(s["tools"] == _items()["bfcl-parallel_0"]["tools"] for s in sent)


def test_parallel_exchange_stops_at_the_step_cap_and_on_errors():
    a = _call("spotify_play", {"artist": "X", "duration": 1}, None)
    resp, sent = _exchange("bfcl-parallel_0", [_resp([a]) for _ in range(G.MAX_TOOL_STEPS)])
    assert len(sent) == G.MAX_TOOL_STEPS and resp["stop"] == "step_cap"
    assert len(resp["tool_calls"]) == G.MAX_TOOL_STEPS
    assert sent[1]["messages"][1]["tool_calls"][0]["id"] == "call_0_0"      # an id is made up when none came back
    err = {"error": "HTTP 500", "latency_s": 0.1, "attempts": 3}
    resp, sent = _exchange("bfcl-parallel_0", [_resp([a]), err])
    assert resp["error"] == "HTTP 500" and resp["stop"] == "error" and resp["steps"] == 2


def test_other_items_are_one_request():
    for item_id in ("bfcl-simple_python_0", "bfcl-multiple_0", "bfcl-irrelevance_0", "mmlu-anatomy-000"):
        a = _call("f", {}, "c1")
        resp, sent = _exchange(item_id, [_resp([a])])
        assert len(sent) == 1 and "steps" not in resp and resp["tool_calls"] == [a]


def test_parallel_exchange_scores_with_bfcl_checker():
    _needs_bfcl()
    a = _call("spotify_play", {"artist": "Taylor Swift", "duration": 20}, "c1")
    b = _call("spotify_play", {"artist": "Maroon 5", "duration": 15}, "c2")
    resp, _ = _exchange("bfcl-parallel_0", [_resp([a]), _resp([b]), _resp(content="ok")])
    rec = _rec("bfcl-parallel_0", calls=[(c["name"], c["arguments"]) for c in resp["tool_calls"]])
    assert G.score_bfcl(_items()["bfcl-parallel_0"], rec)["correct"]


def test_bfcl_counts_calls_to_tools_not_offered():
    _needs_bfcl()
    # a garbled call header (a shape the real server produces) names a tool that does not exist
    bad = ("runanalysis", {"name": "spotify_play", "arguments": {"artist": "Taylor Swift", "duration": 20}})
    good = ("spotify_play", {"artist": "Maroon 5", "duration": 15})
    s = _score("bfcl-parallel_0", calls=[bad, good])
    assert not s["correct"] and s["n_unknown_tool"] == 1 and s["n_calls"] == 2
    assert _score("bfcl-multiple_0", calls=[("triangle_properties_get", {"side1": 5, "side2": 4, "side3": 3})]
                  )["n_unknown_tool"] == 0
    assert _score("bfcl-irrelevance_0", calls=[("determine_body_mass_index", {"weight": 1.0, "height": 1.0})]
                  )["n_unknown_tool"] == 0
