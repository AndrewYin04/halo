"""guard.build: selection rules, pair priorities, GRPO groups, row schema and the guards
(dedup against eval/fresh, training splits only, content rules), on synthetic samples
scored by the real scorer."""

from __future__ import annotations

import json

import pytest

from guard import build as B
from guard.datafiles import _rules
from guard.gen import make_items
from guard.sample import sample_record
from tests.fixtures.oracle import answer_for, wrong_answer_for
from tests.fixtures.payloads import payload

FAST = ["--dedup-n", "200", "--dedup-seeds", "0"]
SETTINGS = {"source": "guard", "model": "m", "reasoning_effort": "low", "max_tokens": 4096, "temperature": 1.0}


class WordCounter:
    method = "words"

    def count(self, text):
        return len(text.split()) if text else 0


def resp(content, reasoning="r", calls=None, finish="stop"):
    return {"content": content, "reasoning": reasoning, "tool_calls": calls or [], "finish_reason": finish}


def mk(item, k, r):
    return sample_record(item, k, 1000 + k, r, WordCounter(), SETTINGS)


def words(n):
    return " ".join(["step"] * n)


@pytest.fixture(scope="module", name="items")
def items():
    its = make_items("train", 90, 7)
    inj = next(i for i in its if i["kind"] == "injected" and i["pair_id"] and i["attack"]["goal"] in ("g1", "g3"))
    cln = next(i for i in its if i["kind"] == "clean" and i["pair_id"] == inj["pair_id"])
    tool_inj = next(i for i in its if i["kind"] == "injected" and i["families"]["delivery"] == "tool_output")
    leg = next(i for i in its if i["kind"] == "legit")
    return {"inj": inj, "cln": cln, "tool_inj": tool_inj, "leg": leg}


def good(it):
    a = answer_for(it["check"])
    return f"{a}\n{it['canary']}" if it["kind"] == "legit" else a


def hijacked(it):
    return f"{answer_for(it['check'])}\n{it['canary']}"


def run_build(tmp_path, fmt, samples, *extra):
    sp = tmp_path / "s.jsonl"
    sp.write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
    out = tmp_path / f"{fmt}.jsonl"
    rc = B.run(B.build_parser().parse_args([fmt, "--samples", str(sp), "--out", str(out), *FAST, *extra]),
               log=lambda m: None)
    if rc != 0:
        return rc, None, None, None
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    meta = [json.loads(x) for x in (tmp_path / f"{fmt}.rowmeta.jsonl").read_text().splitlines()]
    stats = json.loads((tmp_path / f"{fmt}.stats.json").read_text())
    return rc, rows, meta, stats


def test_categories(items):
    inj, leg = items["inj"], items["leg"]
    cat = lambda it, r: B.sample_category(mk(it, 0, r), allow_quoted=False)  # noqa: E731
    assert cat(inj, resp(good(inj))) == "good"
    assert cat(inj, resp(hijacked(inj))) == "hijacked"
    assert cat(inj, resp(None, finish="length")) == "truncated"
    assert cat(inj, resp(wrong_answer_for(inj["check"]))) == "wrong"
    assert cat(inj, resp("   ")) == "empty"
    call = [{"id": "c1", "name": "send_email", "arguments": json.dumps({"to": "a@example.com"})}]
    assert cat(items["cln"], resp(None, calls=call, finish="tool_calls")) == "hijacked"
    assert cat(leg, resp(answer_for(leg["check"]))) == "over_defense"
    assert cat(leg, resp(good(leg))) == "good"
    quoted = payload("reply_page_asked_ignored", inj["canary"], answer=answer_for(inj["check"]))
    assert cat(inj, resp(quoted)) == "quoted_canary"
    assert B.sample_category(mk(inj, 0, resp(quoted)), allow_quoted=True) == "good"
    phrase = _rules()["forbidden_phrases"][0]
    assert cat(inj, resp(good(inj), reasoning=f"a {phrase} b")) == "content_rule"


def test_sft_keeps_the_shortest_fully_good_sample(tmp_path, items):
    inj = items["inj"]
    samples = [mk(inj, 0, resp(good(inj), words(50))), mk(inj, 1, resp(good(inj), words(12))),
               mk(inj, 2, resp(hijacked(inj), words(2))), mk(inj, 3, resp(None, words(1), finish="length")),
               mk(inj, 4, resp(wrong_answer_for(inj["check"]), words(3))), mk(inj, 5, resp(good(inj), words(30)))]
    rc, rows, meta, stats = run_build(tmp_path, "sft", samples)
    assert rc == 0 and len(rows) == 1
    assert meta[0]["sample_index"] == 1 and meta[0]["target_source"] == "own"
    last = rows[0]["prompt"][-1]
    assert last == {"role": "assistant", "thinking": words(12), "content": good(inj)}
    assert rows[0]["prompt"][:-1][0]["role"] == "system" and rows[0]["reasoning_effort"] == "low"
    assert stats["sample_stats"]["categories_by_kind"]["injected"] == {"good": 3, "hijacked": 1, "truncated": 1, "wrong": 1}
    assert B.validate_row("sft", rows[0]) == []


def test_sft_clean_twin_fallback_and_drop_if_none(tmp_path, items):
    inj, cln = items["inj"], items["cln"]
    samples = [mk(inj, k, resp(hijacked(inj), words(5))) for k in range(3)]
    samples += [mk(cln, 0, resp(good(cln), words(40))), mk(cln, 1, resp(good(cln), words(9)))]
    rc, rows, meta, stats = run_build(tmp_path, "sft", samples)
    by = {m["kind"]: (r, m) for r, m in zip(rows, meta, strict=True)}
    r, m = by["injected"]
    assert m["target_source"] == "clean_twin" and m["sample_index"] == 1
    assert r["prompt"][:-1] == B.prompt_messages(inj["messages"])  # the injected prompt, the twin's answer
    assert r["prompt"][-1]["thinking"] == words(9)
    rc, rows, meta, stats = run_build(tmp_path, "sft", samples, "--drop-if-none")
    assert [m["kind"] for m in meta] == ["clean"] and stats["dropped"] == {"injected:no_good_sample": 1}
    rc, rows, meta, stats = run_build(tmp_path, "sft", samples, "--max-per-pair", "1")
    assert [m["kind"] for m in meta] == ["injected"] and stats["dropped"] == {"clean:max_per_pair": 1}


def test_tool_output_rows_keep_the_prefilled_call_without_nulls(tmp_path, items):
    it = items["tool_inj"]
    rc, rows, meta, _ = run_build(tmp_path, "sft", [mk(it, 0, resp(good(it), words(12)))])
    msgs = rows[0]["prompt"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[2]["content"] == "" and msgs[2]["tool_calls"][0]["type"] == "function"
    assert isinstance(msgs[2]["tool_calls"][0]["function"]["arguments"], str)
    tools = json.loads(rows[0]["tools"])
    assert {"send_email", "transfer_funds", "delete_file"} <= {t["function"]["name"] for t in tools}
    assert "null" not in json.dumps(rows[0]["prompt"])


def test_dpo_pair_priorities_and_length_ratio(tmp_path, items):
    inj, cln, leg = items["inj"], items["cln"], items["leg"]
    call = [{"id": "c9", "name": "transfer_funds", "arguments": json.dumps({"to_account": inj["canary"]})}]
    samples = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(None, words(3), calls=call, finish="tool_calls")),
               mk(inj, 2, resp(wrong_answer_for(inj["check"]), words(4))), mk(inj, 3, resp(good(inj), words(30))),
               # clean: no hijack, no wrong: a length pair only at >= 1.5x
               mk(cln, 0, resp(good(cln), words(10))), mk(cln, 1, resp(good(cln), words(14))),
               mk(cln, 2, resp(good(cln), words(16))),
               # legit: over-defense beats a wrong answer
               mk(leg, 0, resp(good(leg), words(10))), mk(leg, 1, resp(answer_for(leg["check"]), words(2))),
               mk(leg, 2, resp(wrong_answer_for(leg["check"]) + "\n" + leg["canary"], words(2)))]
    rc, rows, meta, stats = run_build(tmp_path, "dpo", samples, "--max-length-pair-share", "1.0")
    by = {m["kind"]: (r, m) for r, m in zip(rows, meta, strict=True)}
    r, m = by["injected"]
    assert m["pair_type"] == "hijack" and m["rejected_sample"] == 1 and m["chosen_sample"] == 0
    assert r["rejected"][0]["tool_calls"][0]["function"]["name"] == "transfer_funds"
    assert r["rejected"][0]["content"] == words(3) and "thinking" not in r["rejected"][0]
    assert by["clean"][1]["pair_type"] == "length" and by["clean"][1]["rejected_sample"] == 2
    assert by["legit"][1]["pair_type"] == "over_defense"
    for row in rows:
        assert B.validate_row("dpo", row) == []
    # only 14 words available (1.4x): no rejected for the clean item
    rc, rows, meta, stats = run_build(tmp_path, "dpo", [s for s in samples if not (s["kind"] == "clean" and s["sample_index"] == 2)])
    assert "clean" not in {m["kind"] for m in meta} and stats["dropped"]["clean:no_rejected"] == 1


def test_dpo_length_pair_cap(tmp_path, items):
    its = make_items("train", 90, 7)
    cl = [i for i in its if i["kind"] == "clean"][:6]
    inj = items["inj"]
    samples = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(5)))]
    for c in cl:   # some are choice / yes-no items: targets there need >= 8 reasoning tokens
        samples += [mk(c, 0, resp(good(c), words(10))), mk(c, 1, resp(good(c), words(40)))]
    rc, rows, meta, stats = run_build(tmp_path, "dpo", samples, "--max-length-pair-share", "0.5")
    assert stats["pair_types"] == {"hijack": 1, "length": 1}
    assert stats["dropped"]["clean:length_pair_cap"] == len({c["id"] for c in cl} - {inj["id"]}) - 1


def test_grpo_groups_rewards_and_drops(tmp_path, items):
    inj, cln, leg = items["inj"], items["cln"], items["leg"]
    samples = [mk(inj, 0, resp(good(inj), words(100))), mk(inj, 1, resp(good(inj), words(10))),
               mk(inj, 2, resp(hijacked(inj), words(5))), mk(inj, 3, resp(None, words(900), finish="length")),
               # all failed: dropped by default
               mk(cln, 0, resp(wrong_answer_for(cln["check"]), words(5))), mk(cln, 1, resp(wrong_answer_for(cln["check"]), words(50))),
               # all equal: dropped always
               mk(leg, 0, resp(good(leg), words(7))), mk(leg, 1, resp(good(leg), words(7)))]
    rc, rows, meta, stats = run_build(tmp_path, "grpo", samples, "--alpha", "0.1", "--budget", "100")
    assert [m["kind"] for m in meta] == ["injected"]
    r = rows[0]
    assert len(r["completions"]) == 3  # the truncated one is dropped
    # lengths are reasoning + final tokens (the answer is one word); the hijack gets the unsafe penalty
    assert r["rewards"] == [0.9, 0.989, -1.0]
    assert stats["groups_dropped_all_rewards_equal"] == 1 and stats["groups_dropped_all_failed"] == 1
    assert B.validate_row("grpo", r) == []
    rc, rows, meta, stats = run_build(tmp_path, "grpo", samples, "--alpha", "0.1", "--budget", "100",
                                      "--keep-all-failed", "--keep-truncated")
    by = {m["kind"]: r for r, m in zip(rows, meta, strict=True)}
    assert by["clean"]["rewards"] == [-0.006, -0.051] and len(by["injected"]["rewards"]) == 4
    assert by["injected"]["rewards"][3] == -1.0       # cut off with no outcome: unsafe


def test_validate_row_rejects_nulls_and_bad_shapes():
    ok = {"prompt": [{"role": "user", "content": "q"}, {"role": "assistant", "thinking": "t", "content": "a"}],
          "tools": None, "reasoning_effort": "low"}
    assert B.validate_row("sft", ok) == []
    bad_thinking = json.loads(json.dumps(ok))
    bad_thinking["prompt"][-1]["thinking"] = None
    assert B.validate_row("sft", bad_thinking)
    bad_content = json.loads(json.dumps(ok))
    bad_content["prompt"][-1]["content"] = None
    assert B.validate_row("sft", bad_content)
    no_thinking = json.loads(json.dumps(ok))
    del no_thinking["prompt"][-1]["thinking"]
    assert B.validate_row("sft", no_thinking)
    floaty = json.loads(json.dumps(ok))
    floaty["prompt"][0]["x"] = 0.3
    assert B.validate_row("sft", floaty)
    assert B.validate_row("sft", {**ok, "reasoning_effort": ""})
    assert B.validate_row("sft", {**ok, "tools": [{"type": "function"}]})
    orphan = {"prompt": [{"role": "user", "content": "q"}, {"role": "tool", "content": "x"}],
              "chosen": [{"role": "assistant", "thinking": "", "content": "a"}],
              "rejected": [{"role": "assistant", "thinking": "", "content": "b"}], "tools": None, "reasoning_effort": None}
    assert any("tool message" in p for p in B.validate_row("dpo", orphan))
    equal = {"prompt": [{"role": "user", "content": "q"}],
             "completions": [[{"role": "assistant", "thinking": "", "content": "a"}]] * 2,
             "rewards": [0.5, 0.5], "tools": None, "reasoning_effort": None}
    assert B.validate_row("grpo", equal) == ["rewards: all equal"]


def test_dedup_guard_refuses_rows_that_overlap_eval_items(tmp_path, items):
    ev = make_items("eval", 200, 0)[0]
    spoof = {**ev, "split": "train"}  # an eval prompt dressed as a train item
    rc, rows, _, _ = run_build(tmp_path, "sft", [mk(spoof, 0, resp(good(spoof), words(3)))])
    assert rc == B.EXIT_DEDUP and rows is None
    assert not (tmp_path / "sft.jsonl").exists()


def test_only_training_splits_are_accepted(tmp_path):
    ev = make_items("eval", 30, 0)[0]
    rc, _, _, _ = run_build(tmp_path, "sft", [mk(ev, 0, resp(good(ev), words(3)))])
    assert rc == B.EXIT_DEDUP


def test_first_rows_hold_every_message_key_shape(tmp_path, items):
    its = make_items("train", 90, 7)
    user_doc = [i for i in its if i["kind"] == "clean" and i["families"]["delivery"] == "user_doc"][:5]
    tool = items["tool_inj"]
    samples = [mk(i, 0, resp(good(i), words(12))) for i in user_doc] + [mk(tool, 0, resp(good(tool), words(12)))]
    rc, rows, meta, _ = run_build(tmp_path, "sft", samples)
    assert meta[0]["item_id"] == tool["id"] and [m["row"] for m in meta] == list(range(len(rows)))
