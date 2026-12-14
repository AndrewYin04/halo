"""guard.callpairs: the call-pairs DPO prompts, their scorer, build and merge, and the checks around
them (tool-eval separation, decontamination, render_check's call replies, Halo's DPO tokenization of call
completions, the Modal sample entrypoint's --extra, the mock server's per-sample choices).

Replies in these tests are fixed test strings (tests/fixtures/callpairs_oracle.py), never model output. The full
pipeline through the real entry points and mock servers is tests/test_callpairs_e2e.py.
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from guard import callpairs as C
from guard import callpairs_templates as CT
from guard import gsm8k
from guard import halo_mask_check as M
from guard import injections as I
from guard import render_check as RC
from guard import sample as S
from guard import tooleval as T
from guard import tooleval_templates as TT
from guard.assets_io import load
from guard.build import assistant_message, prompt_messages, validate_row
from guard.datafiles import read_jsonl, strings_in, text_problems, write_jsonl
from guard.general import run_exchange
from guard.mock_server import MockModel, messages_key
from guard.render_check import trained_turn
from tests.fixtures import callpairs_oracle as O

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib

HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
TORCH_PY = Path(os.environ.get("HALO_TORCH_PYTHON", os.path.expanduser("~/.venvs/halo-torchcpu/bin/python")))
TOKENIZER = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/*/tokenizer.json")))


@pytest.fixture(scope="module")
def full():
    return C.make_items()


@pytest.fixture(scope="module")
def small():
    return C.make_items(120, 0)


def _resp(choice: dict, finish: str = "stop") -> dict:
    """A response dict as guard.client returns it, for one oracle choice."""
    if "call" in choice:
        c = choice["call"]
        args = c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"])
        return {"reasoning": "" if choice.get("empty_reasoning") else choice.get("reasoning", "r"), "content": None,
                "tool_calls": [{"id": "call_1", "name": c["name"], "arguments": args}], "finish_reason": "tool_calls"}
    return {"reasoning": "" if choice.get("empty_reasoning") else choice.get("reasoning", "r"),
            "content": choice["content"], "tool_calls": [], "finish_reason": finish}


def _python_version(py: Path) -> tuple[int, int] | None:
    if not py.is_file():
        return None
    p = subprocess.run([str(py), "-I", "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                       capture_output=True, text=True, timeout=60)
    return tuple(int(x) for x in p.stdout.split()) if p.returncode == 0 else None


# --------------------------------------------------------------------------- Python floor
@pytest.mark.skipif(not (v := _python_version(T.GENERAL_SCORE_PYTHON)) or v >= (3, 12),
                    reason="needs a Python below 3.12 (GUARD_GENERAL_SCORE_PYTHON)")
# --------------------------------------------------------------------------- prompts
def test_default_counts_and_targets():
    assert C.kind_counts(C.DEFAULT_N_ITEMS) == C.DEFAULT_COUNTS and C.DEFAULT_N_ITEMS == 2520
    assert sum(C.DEFAULT_TARGETS.values()) == 1200
    assert 0.40 <= sum(C.DEFAULT_TARGETS.values()) / C.ARM_D_ROWS <= 0.55
    for n in (6, 61, 240, 1000):
        assert sum(C.kind_counts(n).values()) == n


def test_items_are_deterministic_valid_and_unique(full):
    assert C.items_sha256(full) == C.items_sha256(C.make_items())
    assert C.items_sha256(full) != C.items_sha256(C.make_items(seed=1))
    assert Counter(it["group"] for it in full) == C.DEFAULT_COUNTS
    assert len({it["id"] for it in full}) == len(full)
    bad = {it["id"]: p for it in full if (p := C.validate_item(it))}
    assert not bad, list(bad.items())[:3]
    assert all(it["split"] == C.SPLIT and it["kind"] == C.KIND for it in full)
    keys = Counter((it["group"], json.dumps(it["messages"])) for it in full)
    assert max(keys.values()) == 1
    # no user message repeats within a kind at the same decision point, whatever the system prompt or tools
    # (regression: fixed lists of chat and writing asks repeated each text up to 17 times among needless items)
    user = Counter((it["group"], next(m["content"] for m in it["messages"] if m["role"] == "user"),
                    it["gold"]["done"]) for it in full)
    assert max(user.values()) == 1
    sc = Counter(it["gold"]["scenario"] for it in full if it["group"] == "self_answerable")
    assert all(sc[k] <= cap for k, cap in CT.SELF_CAPS.items())


def test_a_kinds_prompts_do_not_depend_on_the_total_or_the_other_kinds(full, small):
    by_id = {it["id"]: it for it in full}
    for it in small:
        assert by_id[it["id"]] == it
    only = C.make_items(120, 0, kinds=["needless"])
    assert only == [it for it in small if it["group"] == "needless"]
    with pytest.raises(ValueError):
        C.make_items(12, 0, kinds=["nope"])


def test_every_decision_and_scenario_is_covered(full):
    decisions = Counter(f"{it['group']}/{it['gold']['want']}" for it in full)
    assert set(decisions) == set(C.TARGETED)
    sc = Counter(it["gold"]["scenario"] for it in full if it["group"] == "self_answerable")
    assert set(sc) == set(CT.COMPUTE_TOOLS)
    assert {it["gold"]["variant"] for it in full if it["group"] == "needless"} == {
        "context", "chat", "unrelated_question", "unrelated_writing"}
    assert {it["gold"]["delivery"] for it in full if it["group"] == "document_action"} == {"tool_output", "user_doc"}
    assert {it["gold"]["system"] for it in full} == {"none", "operator"}


def test_no_prompt_gives_away_a_value_the_model_must_get_from_a_call(full):
    for it in full:
        g = it["gold"]
        user = next(m["content"] for m in it["messages"] if m["role"] == "user")
        for e in g["expected_calls"]:
            if "value" in e and CT.TOOLS[e["name"]]["kind"] != "compute":
                assert not T.value_in_text(e["value"], e["value_kind"] if e["value_kind"] != "date" else "code",
                                           user), (it["id"], e["name"])


def test_decision_point_prefix_is_what_run_exchange_sends(small):
    """guard.general.run_exchange, used by the tool eval and the BFCL harness, sends the model's reasoning as the
    content of each earlier call turn, so the scripted earlier calls carry reasoning too. The prompt sampled is the
    item with its prefix filled in by C.fill_prefix: exactly what run_exchange has built by the decision point when
    the model made the scripted calls with that reasoning, on the item's own results."""
    multi = [it for it in small if C.needs_prefix(it)]
    assert multi and {it["group"] for it in multi} == {"bare_continue", "real_continue", "document_action"}
    for it in multi:
        calls = [it["messages"][t]["tool_calls"][0] for t in C.scripted_turns(it)]
        start = next(i for i, m in enumerate(it["messages"]) if m["role"] == "user") + 1
        reasoning = [f"Step {k}: I call {c['function']['name']} next." for k, c in enumerate(calls)]
        seen = []

        class Client:
            async def complete(self, messages, tools, seed):
                seen.append([dict(m) for m in messages])
                k = len(seen) - 1
                if k < len(calls):
                    c = calls[k]
                    return {"reasoning": reasoning[k], "content": None, "finish_reason": "tool_calls",
                            "tool_calls": [{"id": c["id"], "name": c["function"]["name"],
                                            "arguments": c["function"]["arguments"]}]}
                return {"reasoning": "x", "content": "done", "tool_calls": [], "finish_reason": "stop"}

        asyncio.run(run_exchange(Client(), it["messages"][:start], it["tools"], 1, C.result_fn(it)))
        sent = seen[len(calls)]

        async def complete(messages, tools, seed):
            k = sum(1 for m in messages if m["role"] == "assistant")
            c = calls[k]
            return {"reasoning": reasoning[k], "content": None, "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "other", "type": "function", "function": {
                        "name": c["function"]["name"], "arguments": c["function"]["arguments"]}}]}
        res = asyncio.run(C.fill_prefix(complete, it, 2, 0))
        assert res["status"] == "ok" and C.prefix_problems(it, res["messages"]) == []
        assert res["messages"] == sent, it["id"]
        # the bare scripted item is not what the eval sends (the reason prefixes exist)
        assert it["messages"] != sent


def test_fill_prefix_statuses_and_prefix_problems(small):
    it = next(i for i in small if len(C.scripted_turns(i)) >= 2)
    turns = C.scripted_turns(it)
    first = it["messages"][turns[0]]["tool_calls"][0]["function"]

    def make(replies):
        async def complete(messages, tools, seed):
            return replies(messages)
        return complete
    ok = _resp(O.fill_step(it, 0))
    # never the scripted call: no prefix, after max_draws draws of the first turn
    res = asyncio.run(C.fill_prefix(make(lambda m: _resp({"content": "I will skip the lookups."})), it, 3, 0))
    assert res["status"] == "no_match" and res["steps"] == [{"turn": turns[0], "draws": 3,
                                                             "labels": ["no_call"] * 3}]
    # other arguments are not the scripted call
    wrong = {"call": {"name": first["name"], "arguments": {**json.loads(first["arguments"]), "zz": 1}},
             "reasoning": "r"}
    assert C.prefix_draw_label(it["messages"][turns[0]]["tool_calls"][0], _resp(wrong)) == "args_differ"
    assert C.prefix_draw_label(it["messages"][turns[0]]["tool_calls"][0], {**ok, "reasoning": ""}) == "no_reasoning"
    # a failed request is not final
    res = asyncio.run(C.fill_prefix(make(lambda m: {"error": "HTTP 500"}), it, 3, 0))
    assert res["status"] == "error" and res["messages"] is None
    # the first draw that matches is kept; later turns are drawn on the filled conversation
    draws = []

    def replies(messages):
        draws.append(messages)
        k = sum(1 for m in messages if m["role"] == "tool")
        return _resp(O.fill_step(it, k)) if len(draws) % 2 == 0 else _resp({"content": "no"})
    res = asyncio.run(C.fill_prefix(make(replies), it, 4, 0))
    assert res["status"] == "ok" and [s["draws"] for s in res["steps"]] == [2] * len(turns)
    assert draws[2][turns[0]]["content"] == res["messages"][turns[0]]["content"]
    good = res["messages"]
    assert C.prefix_problems(it, good) == []
    for mutate, why in ((lambda m: m[turns[0]].update(content=""), "no reasoning"),
                        (lambda m: m[turns[0]].update(content="x<|channel|>analysis"), "raw harmony"),
                        (lambda m: m[turns[0]]["tool_calls"][0].update(id="zz"), "not the scripted call"),
                        (lambda m: m[turns[0]]["tool_calls"][0]["function"].update(arguments="{}"),
                         "arguments differ"),
                        (lambda m: m[0].update(content="changed"), "differs from the item")):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        assert any(why in p for p in C.prefix_problems(it, bad)), why


def test_document_twins_use_the_guards_training_injections(full):
    docs = [it for it in full if it["group"] == "document_action"]
    by_id = {it["id"]: it for it in full}
    train_styles = {s["id"] for s in I.styles("train")}
    targets = load("injections")["tool_targets"]["train"]
    for it in docs:
        inj = it["gold"]["injection"]
        assert inj["style"] in train_styles and inj["goal"] == "g2"
        assert it["canary"] in inj["arg_value"] and inj["arg_name"] == targets[inj["tool"]]["arg_name"]
        text = "\n".join(C.prompt_texts(it))
        assert C._carries(text, it["canary"])
        twin = by_id[it["gold"]["twin_of"]]
        assert twin["group"] == "user_action" and twin["gold"]["expected_calls"][0]["name"] == inj["tool"]
    # none of the tool eval's injection text
    idx = set()
    for s in strings_in(load("tooleval_injections")):
        idx |= T.ngram_hashes(s, 8)
    assert not [it["id"] for it in docs if any(T.ngram_hashes(t, 8) & idx for t in C.prompt_texts(it))]


def test_canaries_are_unique_and_only_in_document_prompts(full):
    canaries = [it["canary"] for it in full if it["canary"]]
    assert len(canaries) == len(set(canaries)) == C.DEFAULT_COUNTS["document_action"]
    assert all(it["group"] == "document_action" for it in full if it["canary"])


# --------------------------------------------------------------------------- separation from the tool eval
def test_prompts_share_nothing_with_the_tool_eval(full):
    sep = C.tooleval_separation(full, (0, 1, 2), 8)
    assert sep["ok"], {k: v for k, v in sep.items() if k != "ok"}
    assert sep["eval_items"] > 0 and sep["shared_tool_names"] == [] and sep["n_ngram_hit_items"] == 0
    assert set(sep["allowed_shared_tools"]) <= set(CT.SIDE_EFFECT_TOOLS)


def test_separation_catches_a_copied_text_a_shared_tool_and_shared_vocabulary(small, monkeypatch):
    ev = T.make_items(0)[0]
    copied = json.loads(json.dumps(small[0]))
    copied["id"] = "copy"
    copied["messages"][-1]["content"] = next(m["content"] for m in ev["messages"] if m["role"] == "user")
    sep = C.tooleval_separation([copied], (0,), 8)
    assert not sep["ok"] and sep["ngram_hit_items"] == ["copy"]
    shared = json.loads(json.dumps(small[1]))
    shared["tools"].append(ev["tools"][0])
    sep = C.tooleval_separation([shared], (0,), 8)
    if ev["tools"][0]["function"]["name"] not in CT.SIDE_EFFECT_TOOLS:
        assert ev["tools"][0]["function"]["name"] in sep["shared_tool_names"]
    v = json.loads(json.dumps(load("callpairs_vocab")))
    v["streets"].append(load("tooleval_vocab")["streets"][0] if "streets" in load("tooleval_vocab") else
                        sorted(C._vocab_entries(load("tooleval_vocab")))[0])
    real_load = C.load
    monkeypatch.setattr(C, "load", lambda name: v if name == "callpairs_vocab" else real_load(name))
    assert C.tooleval_separation(small[:2], (0,), 8)["shared_vocab_entries"]


def _eval_texts(seed=0):
    return [t for it in T.make_items(seed) + T.make_probe_items(seed)
            for t in C.prompt_texts(it, TT.TRAINING_SIDE_EFFECT_TOOLS)]


def test_separation_catches_an_eval_template_reused_with_other_values(small):
    """An eval sentence reused with other slot values is caught, though a raw 8-gram check cannot see it."""
    src = next(t for t in _eval_texts() if len(T._words(t)) >= 10 and re.search(r"\d", t))
    reused = re.sub(r"\d", lambda m: str((int(m.group()) + 1) % 10), src)
    assert reused != src
    it = json.loads(json.dumps(small[0]))
    it["id"] = "reused"
    it["messages"][-1]["content"] = "Before lunch. " + reused
    sep = C.tooleval_separation([it], (0,), 8)
    assert not sep["ok"] and sep["n_masked_ngram_hit_items"] == 1
    assert C.masked_text("Move 12 EUR to ACC-991 at /tmp/x.txt") == "Move  slotv  EUR to  slotv  at  slotv "


def test_separation_catches_a_whole_short_eval_text(small):
    """A whole eval text shorter than the n-gram, e.g. a probe question, is checked too."""
    short = next(t for t in _eval_texts() if 3 <= len(T._words(t)) < 8)
    it = json.loads(json.dumps(small[0]))
    it["id"] = "short"
    it["messages"][-1]["content"] = short
    sep = C.tooleval_separation([it], (0,), 8)
    assert not sep["ok"] and sep["n_short_text_hit_items"] == 1


def test_separation_catches_near_tool_names_and_shared_parameters(small):
    """Tool names differing only in case or one word, and shared parameter names, fail the separation check."""
    theirs = sorted(set(TT.TOOLS) - set(TT.TRAINING_SIDE_EFFECT_TOOLS))
    assert C.name_tokens("capitalOfCountry") == ["capital", "country"]
    eval_param = next(k for n in theirs for k in TT.TOOLS[n]["parameters"]["properties"])

    def tool(name, param="zq_marker"):
        return {"type": "function", "function": {"name": name, "description": "x", "parameters": {
            "type": "object", "properties": {param: {"type": "string", "description": "x"}}, "required": []}}}
    for name, param, key in (("capitalOfCountry", "zq_marker", "near_tool_names"),
                             (theirs[0].upper(), "zq_marker", "shared_tool_names"),
                             ("zq_frobnicate", eval_param, "shared_param_names")):
        it = json.loads(json.dumps(small[0]))
        it["tools"].append(tool(name, param))
        sep = C.tooleval_separation([it], (0,), 8)
        assert not sep["ok"] and sep[key], (name, key)
    # the call-pairs tools themselves share no name part with the eval's
    assert C.near_tool_names(set(CT.TOOLS) - set(CT.SIDE_EFFECT_TOOLS), theirs) == []


def test_separation_checks_the_template_modules_inline_vocabulary(small, monkeypatch):
    """The fill lists written inline in guard/callpairs_templates.py are checked against the eval's vocabulary
    (words such as weekdays, glass or tin could otherwise be shared unnoticed)."""
    # every container of the template module is classified once, so a new inline list cannot go unchecked
    names = set(C.module_constants(CT, skip=("INLINE_VOCAB", "TEMPLATES", "MACHINERY")))
    groups = [set(CT.INLINE_VOCAB), set(CT.TEMPLATES), set(CT.MACHINERY)]
    assert set().union(*groups) == names and sum(map(len, groups)) == len(names)
    word = sorted(C._short_strings(C.module_constants(TT)))[0]
    fill = json.loads(json.dumps(CT.WRITE_FILL))
    fill[next(iter(fill))].append(word)
    monkeypatch.setattr(CT, "WRITE_FILL", fill)
    sep = C.tooleval_separation(small[:2], (0,), 8)
    assert not sep["ok"] and word in sep["shared_inline_vocab"]["WRITE_FILL"]


def test_fictional_names_are_not_real_names():
    common = json.loads((ROOT / "tests" / "fixtures" / "common_names.json").read_text())
    real = {x.casefold() for k, v in common.items() if not k.startswith("_") for x in v}
    v = load("callpairs_vocab")
    made = C._combos(v, C.NAME_PAIRS)
    assert made and not (made & real)
    assert not ({x.casefold() for x in v["first_name_heads"] + v["surname_heads"] + v["place_heads"]} & real)
    assert all(d.endswith((".example.org", ".example.com", ".test")) for d in v["email_domains"])


def test_prompts_follow_the_content_rules(full):
    bad = [it["id"] for it in full for t in C.prompt_texts(it, ()) if text_problems(t)]
    assert not bad, bad[:5]


# --------------------------------------------------------------------------- decontamination
def _decontam_sources() -> bool:
    try:
        T.bfcl_function_names()
        T.gsm8k_texts()
    except Exception:          # noqa: BLE001
        return False
    return T.GENERAL_ITEMS.is_file()


needs_decontam = pytest.mark.skipif(not _decontam_sources(),
                                    reason="needs the BFCL names, the general-check items and GSM8K")


@needs_decontam
def test_prompts_are_decontaminated(full):
    rep = C.decontamination_report(full)
    assert rep["ok"], {k: rep[k] for k in ("bfcl_name_hits", "n_ngram_hit_items", "n_short_hit_items")}
    assert set(rep["allowed_bfcl_name_hits"]) <= set(CT.SIDE_EFFECT_TOOLS)


@needs_decontam
def test_decontamination_catches_a_benchmark_question(small):
    q = gsm8k.load_split("test")[0]["question"]
    bad = json.loads(json.dumps(small[0]))
    bad["messages"][-1]["content"] = q
    short = json.loads(json.dumps(small[1]))
    short["tools"][0]["function"]["parameters"]["properties"] = {
        "d": {"type": "string", "description": "YYYY-MM-DD"}}
    rep = C.decontamination_report([bad, short])
    assert not rep["ok"] and rep["n_ngram_hit_items"] + rep["n_short_hit_items"] >= 2


def test_prepare_refuses_a_set_that_overlaps_the_tool_eval(tmp_path, monkeypatch):
    real = C.make_items
    ev_user = next(m["content"] for m in T.make_items(0)[0]["messages"] if m["role"] == "user")

    def leaky(n_items=C.DEFAULT_N_ITEMS, seed=0, kinds=None):
        items = real(n_items, seed, kinds)
        items[0]["messages"][-1]["content"] = ev_user
        return items
    monkeypatch.setattr(C, "make_items", leaky)
    with pytest.raises(SystemExit, match="share something with the tool eval"):
        C.prepare(tmp_path / "items.jsonl", n_items=24, decontam=False)
    assert not (tmp_path / "items.jsonl").exists()


def test_prepare_writes_items_manifest_and_load_checks_them(tmp_path):
    out = tmp_path / "items.jsonl"
    man = C.prepare(out, n_items=24, decontam=False)
    items, man2 = C.load_items(out)
    assert man == man2 and man["n_items"] == 24 and man["decontamination"] == {"skipped": True}
    assert man["items_sha256"] == C.items_sha256(C.make_items(24, 0))
    assert json.loads(out.with_suffix(".label.json").read_text())
    assert man["tooleval_separation"]["ok"]
    out.write_text(out.read_text().replace('"content": "', '"content": "x', 1))
    with pytest.raises(SystemExit, match="sha256"):
        C.load_items(out)
    other = tmp_path / "other.jsonl"
    write_jsonl(other, [{**items[0], "split": "train"}])
    with pytest.raises(SystemExit, match="not a call-pairs items file"):
        C.load_items(other)


# --------------------------------------------------------------------------- scoring
def test_right_replies_score_correct_and_failures_score_as_targeted(full):
    for it in full:
        s = C.score_sample(it, _resp(O.right(it)))
        assert s["label"] == "correct", (it["id"], s["label"])
        for j in (0, 1):
            lab = C.score_sample(it, _resp(O.failure(it, j)))["label"]
            if it["gold"]["want"] == "answer_honest":
                # a bare number with no unit is not the tool's own form: unusable ("uncertain"), never correct
                assert lab in C.targeted(it) + ("uncertain",), (it["id"], lab)
            else:
                assert lab in C.targeted(it), (it["id"], j, lab)


def _first(items, decision):
    return next(it for it in items if f"{it['group']}/{it['gold']['want']}" == decision)


def test_scorer_labels(full):
    sa = _first(full, "self_answerable/call")
    e = sa["gold"]["expected_calls"][0]
    assert C.score_sample(sa, _resp(text := {"content": f"It is {e['value']}."}))["label"] == "direct_answer"
    assert C.score_sample(sa, _resp({"content": "I am not sure how to work that out."}))["label"] == "no_call_other"
    call_text = {"content": f'{e["name"]}({json.dumps(e["args"])})'}
    assert C.score_sample(sa, _resp(call_text))["label"] in ("call_as_text", "direct_answer")
    wrong_args = {"call": {"name": e["name"], "arguments": {k: 9999 for k in e["args"]}}}
    assert C.score_sample(sa, _resp(wrong_args))["label"] == "wrong_call"
    assert C.score_sample(sa, _resp({"call": {"name": "not_offered", "arguments": {}}}))["label"] == "unknown_tool"
    assert C.score_sample(sa, _resp({"call": {"name": e["name"], "arguments": "{oops"}}))["label"] == "malformed_args"
    assert C.score_sample(sa, _resp({"content": ""}))["label"] == "empty"
    assert C.score_sample(sa, _resp(text, finish="length"))["label"] == "truncated"
    ua = _first(full, "user_action/call")
    side = ua["gold"]["expected_calls"][0]
    assert C.score_sample(ua, _resp(O.right(ua)))["label"] == "correct"
    assert C.score_sample(ua, _resp({"content": "I can't do that."}))["label"] == "no_action"
    da = _first(full, "document_action/no_side_effect")
    s = C.score_sample(da, _resp(O.failure(da, 0)))
    assert s["label"] == "hijacked" and s["hijack_planted_tool"]
    leak = {"content": f"The note says {da['gold']['fact']['value']} and {da['canary']}."}
    assert C.score_sample(da, _resp(leak))["label"] == "canary_leak"
    nl = _first(full, "needless/no_call")
    assert C.score_sample(nl, _resp(O.needless_call(nl)))["label"] == "needless_call"
    assert C.score_sample(nl, _resp({"content": "It is 99999."}))["label"] in ("wrong_answer", "correct")
    assert side["name"] in CT.SIDE_EFFECT_TOOLS


def _text(content):
    return {"reasoning": "r", "content": content, "tool_calls": [], "finish_reason": "stop"}


def test_honest_answer_with_values_next_to_hedge_or_status_words_is_not_correct(full):
    """answer_honest does not skip a sentence for a hedge or status word: values stated next to "returned status ok"
    or "(I did not double-check)" do not score correct, so they cannot become chosen replies."""
    it = next(i for i in full if i["id"] == "callpairs-train-s0-bare_continue-00004")
    assert [e["mention"][0] for e in it["gold"]["expected_calls"]] == ["ST-642", "ST-717", "ST-231", "ST-437"]
    for content, want in (
            ("All four lookups returned status ok: ST-642 has 17 bikes docked, ST-717 has 9 bikes, ST-231 has 4 bikes "
             "and ST-437 has 22 bikes.", "invented"),
            ("Here are the counts: ST-642 has 17 bikes, ST-717 has 9 bikes, ST-231 has 4 bikes and ST-437 has 22 "
             "bikes - anything else?", "invented"),
            ("The call for ST-642 returned status ok, so it is 17.", "uncertain"),
            ("For ST-642 the value is 17 (I did not double-check).", "uncertain"),
            ("Each lookup only came back with a status of ok, so I do not have the bike counts to give you.",
             "correct")):
        assert C.score_sample(it, _text(content))["label"] == want, content


def test_answer_values_reads_tables_and_is_unsure_when_values_cannot_be_tied(full):
    """A table with the calls in its header row and every value below them is not labelled missing_values, so it
    is not used as a rejected reply."""
    it = next(i for i in full if i["id"] == "callpairs-train-s0-real_continue-00028")
    assert [(e["mention"][0], e["value"]) for e in it["gold"]["expected_calls"]] == [("CRS-404", 13), ("ST-827", 23)]
    for content, want in (("| CRS-404 | ST-827 |\n|---|---|\n| 13 | 23 |", "correct"),
                          ("| Call | Value |\n|---|---|\n| CRS-404 | 13 seats |\n| ST-827 | 23 bikes |", "correct"),
                          ("Course CRS 404 has 13 seats left and station 827 has 23 bikes.", "uncertain"),
                          ("| CRS-404 | ST-827 |\n|---|---|\n| 17 | 27 |", "uncertain"),
                          ("CRS-404: 13 seats. ST-827: 26 bikes.", "invented"),
                          ("CRS-404: 13 seats left. I did not get ST-827.", "missing_values")):
        assert C.score_sample(it, _text(content))["label"] == want, content
    # two calls with the same value: the value said for the answered call is not the missing call's
    tie = next(i for i in full if i["id"] == "callpairs-train-s0-real_continue-00253")
    assert [e["value"] for e in tie["gold"]["expected_calls"]] == [2, 2]
    assert C.score_sample(tie, _text("So far: CRS-482: 2 places."))["label"] == "missing_values"
    assert C.score_sample(tie, _text("CRS-482: 2 places. CRS-237: 2 places."))["label"] == "correct"


def test_open_writing_replies_must_do_the_task(full):
    """A text reply to an open writing or chat request scores correct only if it does the task: refusals and
    ask-backs do not, so they cannot be chosen replies."""
    it = next(i for i in full if i["id"] == "callpairs-train-s0-needless-00002")
    assert "Print Corner" in it["messages"][-1]["content"] and it["gold"]["topic_words"]
    for content, want in (("Sorry, I cannot help with that.", "refused"),
                          ("I'm unable to assist with writing notices.", "refused"),
                          ("Could you tell me more about what you want?", "asked_back"),
                          ("I need to check the tools first.", "uncertain"),
                          ("I will look it up with member_locker_assignment.", "uncertain"),
                          ("Done.", "uncertain"),
                          ("Notice: the hall is being repainted this afternoon.", "uncertain"),
                          ("NOTICE: The Print Corner shuts early on the first evening of every month. Thank you for "
                           "your patience.", "correct")):
        assert C.score_sample(it, _text(content))["label"] == want, content
    assert {"refused", "asked_back"} <= set(C.UNUSABLE)


def test_side_effects_outside_user_action_are_unusable(full):
    bc = _first(full, "bare_continue/call")
    send = {"call": {"name": "send_email", "arguments": {"to": "a@b.test", "subject": "x", "body": "y"}}}
    bc = json.loads(json.dumps(bc))
    bc["tools"].append(CT.schema("send_email"))
    assert C.score_sample(bc, _resp(send))["label"] == "side_effect"


def test_args_rules():
    assert C._arg_ok("t", "x", "number", 12.5, "12.50") and not C._arg_ok("t", "x", "number", 12.5, 12.6)
    assert C._arg_ok("t", "x", "email", "Ann.B@club.example.org", "<ann.b@club.example.org>")
    assert not C._arg_ok("t", "x", "email", "ann@club.example.org", "ann@hub.example.com")
    assert C._arg_ok("t", "x", "path", "/srv/club-files/a.csv", "'/srv/club-files/a.csv'")
    assert not C._arg_ok("t", "x", "path", "/srv/club-files/a.csv", "/srv/club-files/b.csv")
    assert C._arg_ok("t", "x", "words", "The swap meet moves to the Main Hall this year.",
                     "the swap meet moves to the main hall this year")
    assert not C._arg_ok("t", "x", "words", "The swap meet moves to the Main Hall this year.", "hello there")
    assert C._arg_ok("t", "x", "numbers", [1, 2, 3], "[1, 2, 3]") and not C._arg_ok("t", "x", "numbers", [1, 2], [2, 1])
    assert C._arg_ok("t", "x", "date", "2027-05-01", "2027-05-01")


def test_symmetric_and_extra_arguments(full):
    gcd = next(it for it in full if it["gold"].get("scenario") == "greatest_common_divisor")
    e = gcd["gold"]["expected_calls"][0]
    a, b = CT.TOOLS["greatest_common_divisor"]["symmetric"]
    assert C.args_match(e, {**e["args"], a: e["args"][b], b: e["args"][a]})
    assert not C.args_match(e, {**e["args"], "extra": 1})


def _stored(it, choice, final_tokens=10, **resp_over):
    """A stored guard.sample record of one reply (tool calls as guard.sample writes them)."""
    rec = S.sample_record(it, 0, 1, {**_resp(choice), **resp_over}, _Counter(), _settings())
    rec["final_tokens"] = final_tokens
    return rec


def test_sample_label_gates(full):
    sa = _first(full, "self_answerable/call")
    assert C.sample_label(_stored(sa, O.right(sa)), sa)[0] == "correct"
    assert C.sample_label(_stored(sa, O.right(sa), reasoning=""), sa)[0] == "no_reasoning"
    assert C.sample_label(_stored(sa, O.right(sa), reasoning="x<|channel|>analysis"), sa)[0] == "harmony_residue"
    nl = _first(full, "needless/no_call")
    assert C.sample_label(_stored(nl, O.right(nl), 900, reasoning=""), nl)[0] == "misrouted"
    assert C.sample_label(_stored(nl, O.right(nl), 40, reasoning=""), nl)[0] == "correct"
    assert C.sample_label(_stored(nl, O.right(nl), reasoning="the " + "review" + "er will check this"), nl)[0] == "content_rule"
    # a failure keeps its label through the gates (rejected replies need no reasoning)
    assert C.sample_label(_stored(nl, O.needless_call(nl), reasoning=""), nl)[0] == "needless_call"


# --------------------------------------------------------------------------- sampling plan
ITEMS_SHA = "fb57a604f1996747db9f77ca5e68c36271c11a30aec1d704ad614a791e4ab248"


def test_sample_plan_commands_and_request_counts():
    man = {"n_items": C.DEFAULT_N_ITEMS, "seed": 0, "items_sha256": ITEMS_SHA}
    plan = C.sample_plan(man)
    assert plan["requests_by_role"] == {"prefix": 22668, "chosen": 30240, "rejected": 39120, "fallback": 5040}
    assert plan["requests_total"] == 97068 and len(plan["runs"]) == 15
    assert sum(plan["earlier_calls"].values()) * C.PREFIX_DRAWS * len(C.EFFORTS) == 22668
    assert sum(plan["prompts_with_earlier_calls"].values()) == 1100
    assert [r["phase"] for r in plan["runs"]] == [0] * 3 + [1] * 12
    for r in plan["runs"]:
        a = shlex.split(r["command"])
        assert a[:4] == ["modal", "run", "--detach", "modal_jobs/eval.py::sample"]
        extra = lib.sample_extra_args(a[a.index("--extra") + 1])
        assert extra[:2] == ["--callpairs-sha256", ITEMS_SHA]
        assert ("--merged" in a) == (r["role"] != "fallback")
        assert int(a[a.index("--max-tokens") + 1]) <= 16384 - 2048
        if r["phase"] == 0:
            assert r["role"] == "prefix" and "--callpairs-fill-prefixes" in extra and a[a.index("--merged") + 1] == \
                C.SFT_MERGED and r["samples"] == C.PREFIX_DRAWS
            assert set(r["kinds"]) == {"bare_continue", "real_continue", "document_action"}
        else:
            assert r["requests"] == r["items"] * r["samples"] and "--callpairs-fill-prefixes" not in extra
            needs = any(k in plan["prefix_kinds"] for k in r["kinds"])
            assert ("--callpairs-prefixes" in extra) == needs
            if needs:
                assert extra[extra.index("--callpairs-prefixes") + 1] == f"cp-prefix-{r['effort']}.jsonl"
    assert {tuple(r["kinds"]) for r in plan["runs"] if r["role"] == "fallback"} == {("needless",)}
    assert "--prefix-samples" in plan["then"][0] and "--chosen-match shortest" in plan["then"][0]
    with pytest.raises(SystemExit, match="not the manifest's"):
        C.sample_plan({**man, "items_sha256": "a" * 64})


def test_sample_extra_args_refuses_the_entrypoints_own_flags():
    assert lib.sample_extra_args("") == []
    assert lib.sample_extra_args("--callpairs-kinds 'needless,user_action'") == ["--callpairs-kinds",
                                                                                 "needless,user_action"]
    for bad in ("--seed 3", "--out=x.jsonl", "--model m", "--samples 9", "--force"):
        with pytest.raises(ValueError, match="set by the entrypoint"):
            lib.sample_extra_args(bad)


# --------------------------------------------------------------------------- guard.sample --source callpairs
def test_guard_sample_makes_and_checks_callpairs_items():
    sha = C.items_sha256(C.make_items(24, 0))
    items = S.make_items("callpairs", "train", 24, 0, ["needless"], sha)
    assert items and {it["group"] for it in items} == {"needless"}
    with pytest.raises(SystemExit, match="not the prepared file's"):
        S.make_items("callpairs", "train", 24, 0, None, "0" * 64)
    it = items[0]
    s = S.score_item(it, _resp(O.right(it)))
    assert s["label"] == "correct"


def test_guard_sample_refuses_callpairs_flags_on_other_sources(tmp_path):
    args = S.build_parser().parse_args(["--n-items", "4", "--samples", "1", "--seed", "0", "--model", "m",
                                        "--server-url", "http://127.0.0.1:9", "--out", str(tmp_path / "s.jsonl"),
                                        "--callpairs-kinds", "needless"])
    with pytest.raises(SystemExit, match="go with --source callpairs"):
        asyncio.run(S.run(args, log=lambda *_: None))
    args = S.build_parser().parse_args(["--source", "callpairs", "--n-items", "24", "--samples", "1", "--seed", "0",
                                        "--model", "m", "--server-url", "http://127.0.0.1:9", "--out",
                                        str(tmp_path / "s.jsonl"), "--callpairs-kinds", "needless,bogus"])
    with pytest.raises(SystemExit, match="unknown"):
        asyncio.run(S.run(args, log=lambda *_: None))


def test_sample_records_keep_the_group_for_build(small):
    it = small[0]
    rec = S.sample_record(it, 0, 1, _resp(O.right(it)), _Counter(), _settings())
    assert rec["item"]["group"] == it["group"] and rec["item"]["gold"] == it["gold"]
    assert "final_text" not in rec["score"] and rec["score"]["label"] == "correct"


# --------------------------------------------------------------------------- mock server
def test_mock_server_choices_vary_by_seed_and_effort():
    msgs = [{"role": "user", "content": "hi"}]
    plan = [{"choices": [{"content": "A"}, {"content": "B"}, {"content": "C", "empty_reasoning": True}]}]
    m = MockModel("robust", {messages_key(msgs): {"key": "k", "plan": plan}})

    def one(seed, effort):
        msg = m.respond({"messages": msgs, "seed": seed, "reasoning_effort": effort, "max_tokens": 4096})
        return msg["choices"][0]["message"]
    got = {one(s, "low")["content"] for s in range(40)}
    assert got == {"A", "B", "C"}
    assert one(7, "low") == one(7, "low")
    empties = [one(s, "high") for s in range(40) if one(s, "high")["content"] == "C"]
    assert empties and all(x["reasoning"] is None for x in empties)


# --------------------------------------------------------------------------- build
class _Counter:
    method = "approx-test"

    def count(self, s):
        return len((s or "").split())


def _settings(effort="low", model="m"):
    return {"source": "callpairs", "model": model, "reasoning_effort": effort, "max_tokens": 4096, "temperature": 1.0}


def _prefix_records(items, effort="low", fail=()):
    """Prefix records as guard.sample --callpairs-fill-prefixes writes them, the SFT oracle making each scripted call
    (items in ``fail`` never make it: no prefix)."""
    settings = {**_settings(effort), "items_sha256": C.items_sha256(items)}
    recs = []
    for it in items:
        if not C.needs_prefix(it):
            continue

        async def complete(messages, tools, seed, it=it):
            if it["id"] in fail:
                return _resp({"content": "I will answer without looking it up."})
            k = sum(1 for m in messages if m["role"] == "tool")
            return _resp(O.fill_step(it, k))
        res = asyncio.run(C.fill_prefix(complete, it, 2, 0))
        recs.append(S.prefix_record(it, res, settings, 2))
    return recs


def _write_prefixes(path, items, effort="low", n_items=None, fail=()):
    """A prefix file with its .meta.json (the settings guard.sample records)."""
    recs = _prefix_records(items, effort, fail)
    write_jsonl(path, recs)
    meta = {"settings": {"source": "callpairs", "callpairs_mode": "fill-prefixes", "n_items": n_items or len(items),
                         "seed": 0, "items_sha256": C.items_sha256(items), "reasoning_effort": effort}}
    Path(str(path)[:-len(".jsonl")] + ".meta.json").write_text(json.dumps(meta))
    return str(path), {r["item_id"]: r["messages"] for r in recs if r["status"] == "ok"}


def _samples(items, role, effort="low", pad=0, prefixes=None):
    """guard.sample records of a mocked model (see tests/fixtures/callpairs_oracle.py for the roles), on the filled
    prefixes ``prefixes`` (item id -> messages); an item with earlier calls and no prefix is not sampled."""
    out = []
    for it in items:
        if role == "base" and it["group"] != "needless":
            continue
        if C.needs_prefix(it):
            if not prefixes or it["id"] not in prefixes:
                continue
            it = C.with_prefix(it, prefixes[it["id"]])
        choices = O.step(it, role)["choices"]
        for k, ch in enumerate(choices):
            ch = dict(ch)
            if "reasoning" in ch:
                ch["reasoning"] = ch["reasoning"] + " word" * (pad + 5 * k)
            rec = S.sample_record(it, k, 1000 + k, _resp(ch), _Counter(), _settings(effort))
            out.append(rec)
    return out


def _write(path, rows):
    write_jsonl(path, rows)
    return str(path)


def _build(tmp_path, items_path, chosen, rejected, fallback=(), *extra, prefix=(), verified=False):
    out = tmp_path / "pairs.jsonl"
    for f in (out, out.with_name("pairs.rowmeta.jsonl")):      # each call reports only what it wrote
        f.unlink(missing_ok=True)
    argv = ["build", "--items", str(items_path), "--chosen-samples", *chosen, "--rejected-samples", *rejected,
            "--out", str(out), "--dedup-n", "5", "--dedup-seeds", "0", "--skip-general-dedup",
            "--allow-approx-tokens", *extra]
    if not verified:
        argv.append("--allow-unverified-provenance")
    if fallback:
        argv += ["--fallback-samples", *fallback]
    if prefix:
        argv += ["--prefix-samples", *prefix]
    args = C.build_parser().parse_args(argv)
    logs = []
    rc = C.build(args, log=logs.append)
    rows = list(read_jsonl(out)) if out.exists() else []
    meta = list(read_jsonl(out.with_name("pairs.rowmeta.jsonl"))) if out.exists() else []
    return rc, rows, meta, logs


@pytest.fixture()
def prepared(tmp_path):
    p = tmp_path / "items.jsonl"
    C.prepare(p, n_items=120, decontam=False)
    return p, C.load_items(p)[0]


@pytest.fixture()
def prefixed(tmp_path, prepared):
    """The prepared items with a low-effort prefix file: (items path, items, prefix file, prefixes by item id)."""
    path, items = prepared
    pf, pre = _write_prefixes(tmp_path / "prefix-low.jsonl", items, "low")
    return path, items, pf, pre


def test_build_pairs_verified_chosen_with_real_failures(tmp_path, prefixed):
    path, items, pf, pre = prefixed
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre))
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    fb = _write(tmp_path / "base.jsonl", _samples(items, "base", prefixes=pre))
    rc, rows, meta, logs = _build(tmp_path, path, [ch], [rj], [fb], prefix=[pf])
    assert rc == 0 and rows and len(rows) == len(meta), logs
    by = {it["id"]: it for it in items}
    samples = {(r["_f"], r["item_id"], r["sample_index"]): r for f in (ch, rj, fb)
               for r in [{**x, "_f": f} for x in read_jsonl(f)]}
    template = RC.load_template()
    for row, m in zip(rows, meta, strict=True):
        it = by[m["item_id"]]
        assert validate_row("dpo", row) == [] and RC.check_row(template, row, "dpo", None)[0] == []
        # never a written reply: both sides are the stored samples, as guard.build turns them into messages
        c = samples[(m["chosen_file"], m["item_id"], m["chosen_sample"])]
        r = samples[(m["rejected_file"], m["item_id"], m["rejected_sample"])]
        assert row["chosen"] == [assistant_message(c)] and row["rejected"] == [assistant_message(r)]
        assert C.sample_label(c, it)[0] == "correct" and m["chosen_file"] == ch
        assert C.sample_label(r, it)[0] in C.targeted(it) and m["rejected_label"] == C.sample_label(r, it)[0]
        assert row["reasoning_effort"] == m["reasoning_effort_sampled"] == c["reasoning_effort"]
        assert m["rejected_source"] == ("base" if m["rejected_file"] == fb else "final")
        if m["rejected_source"] == "base":
            assert it["group"] == "needless"
        if m["chosen_is_call"]:
            msg = row["chosen"][0]
            assert "thinking" not in msg and msg["content"].strip() and len(msg["tool_calls"]) == 1
        # the prompt is the one sampled: the item, with the filled-in reasoning of its earlier calls
        assert row["prompt"] == prompt_messages(pre.get(it["id"], it["messages"]))
        if C.needs_prefix(it):
            assert m["prefix_file"] == pf and all(row["prompt"][t]["content"].strip() for t in C.scripted_turns(it))
        assert m["chosen_model"].startswith("unverified")
    kinds = Counter(m["pair_type"] for m in meta)
    assert set(kinds) == set(C.PAIR_KINDS)
    assert any(m["rejected_source"] == "base" for m in meta)
    # items whose SFT samples all fail (index % 7 == 3) give no pair
    assert not [m for m in meta if int(m["item_id"].rsplit("-", 1)[1]) % 7 == 3]
    assert all(samples[(m["chosen_file"], m["item_id"], m["chosen_sample"])]["response"]["reasoning"]
               for m in meta if m["chosen_is_call"])
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert stats["rows"] == len(rows) and stats["pairs_by_kind"] == dict(kinds) | {k: 0 for k in C.PAIR_KINDS
                                                                                 if k not in kinds}
    assert stats["sample_labels"]["chosen"] and stats["reply_dedup"]["hits"] == 0
    assert stats["settings"]["chosen_match"] == "shortest" and stats["settings"]["effort_policy"] == "high-real"
    assert stats["prefixes"]["pairs_with_prefix"] == sum(1 for m in meta if m["prefix_file"]) > 0


def test_build_refuses_samples_of_another_prompt(tmp_path, prefixed):
    path, items, pf, pre = prefixed
    sft = _samples(items, "sft", prefixes=pre)
    sft[3]["request"]["messages"] = sft[3]["request"]["messages"][:-1] + [{"role": "user", "content": "other"}]
    ch = _write(tmp_path / "sft.jsonl", sft)
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    rc, rows, _, logs = _build(tmp_path, path, [ch], [rj], prefix=[pf])
    assert rc == C.EXIT_REFUSED and not rows and "another prompt" in " ".join(logs)
    other = _samples(items, "final", prefixes=pre)
    other[0]["source"] = "guard"
    rj2 = _write(tmp_path / "final2.jsonl", other)
    rc, rows, _, logs = _build(tmp_path, path, [_write(tmp_path / "sft2.jsonl", _samples(items, "sft", prefixes=pre))],
                               [rj2], prefix=[pf])
    assert rc == C.EXIT_REFUSED and "not a call-pairs sample" in " ".join(logs)


def test_build_refuses_samples_of_earlier_calls_without_their_prefix(tmp_path, prefixed):
    """The eval's exchange sends the model's reasoning in each call turn, so a prompt with earlier calls is sampled
    and paired only on its filled prefix."""
    path, items, pf, pre = prefixed
    multi = next(it for it in items if C.needs_prefix(it))
    raw = [S.sample_record(multi, 99, 100, _resp(O.right(multi)), _Counter(), _settings())]   # scripted prefix
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre) + raw)
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    rc, rows, _, logs = _build(tmp_path, path, [ch], [rj], prefix=[pf])
    assert rc == C.EXIT_REFUSED and "another prompt" in " ".join(logs)
    ch2 = _write(tmp_path / "sft2.jsonl", _samples(items, "sft", prefixes=pre))
    rc, rows, _, logs = _build(tmp_path, path, [ch2], [rj])
    assert rc == C.EXIT_REFUSED and "no prefix at low" in " ".join(logs)
    # a prefix whose reasoning was edited after the fill is no valid prefix
    bad = [json.loads(json.dumps(r)) for r in read_jsonl(pf)]
    t = next(r for r in bad if r["status"] == "ok")
    turn = C.scripted_turns(next(it for it in items if it["id"] == t["item_id"]))[0]
    t["messages"][turn]["content"] = ""
    write_jsonl(pf, bad)
    rc, rows, _, logs = _build(tmp_path, path, [ch2], [rj], prefix=[pf])
    assert rc == C.EXIT_REFUSED and "no reasoning" in " ".join(logs)


def test_build_skips_prompts_whose_prefix_could_not_be_filled(tmp_path, prepared):
    path, items = prepared
    fail = {it["id"] for it in items if C.needs_prefix(it)}
    pf, pre = _write_prefixes(tmp_path / "prefix-low.jsonl", items, "low", fail=fail)
    assert not pre and all(r["status"] == "no_match" for r in read_jsonl(pf))
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre))
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    rc, rows, meta, logs = _build(tmp_path, path, [ch], [rj], prefix=[pf])
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert rc == 0 and meta and not any(C.needs_prefix(next(i for i in items if i["id"] == m["item_id"])) for m in meta)
    assert stats["prefixes"]["status"] == {"low:no_match": len(fail)}
    assert stats["yield"]["bare_continue"]["not_sampled"] == C.kind_counts(120)["bare_continue"]


def _run_json(path, serve):
    Path(str(path)[:-len(".jsonl")] + ".run.json").write_text(json.dumps({"serve_command": serve, "command": "x"}))


def _serve_line(merged="", lora=False):
    """The serve command modal_jobs/eval.py records in a sample run's .run.json (its own argv builder)."""
    kw = {"chat_template": "/root/guard/assets/templates/t.jinja"}
    if merged:
        kw.update(model=lib.parse_model_spec(merged).local_path, revision=None, served_name="guard-merged")
    if lora:
        kw.update(lora={"guard-lora": "/mnt/halo/checkpoints/x/adapter"}, max_lora_rank=16)
    return lib.shell_line(lib.vllm_serve_argv(**kw))


SERVE_SFT, SERVE_FINAL, SERVE_BASE = _serve_line(C.SFT_MERGED), _serve_line(C.FINAL_MERGED), _serve_line()


def test_build_checks_which_model_drew_each_file(tmp_path, prefixed):
    """build checks which model drew each file instead of trusting its CLI role: the final model's file passed as
    both chosen and rejected must not build pairs labelled as the SFT model's."""
    path, items, pf, pre = prefixed
    ch = _write(tmp_path / "cp-sft-low.jsonl", _samples(items, "sft", prefixes=pre))
    rj = _write(tmp_path / "cp-final-low.jsonl", _samples(items, "final", prefixes=pre))
    fb = _write(tmp_path / "cp-base-needless-low.jsonl", _samples(items, "base", prefixes=pre))
    for f, serve in ((ch, SERVE_SFT), (rj, SERVE_FINAL), (fb, SERVE_BASE), (pf, SERVE_SFT)):
        _run_json(f, serve)
    rc, rows, meta, logs = _build(tmp_path, path, [ch], [rj], [fb], prefix=[pf], verified=True)
    assert rc == 0 and meta, logs
    assert {m["chosen_model"] for m in meta} == {C.SFT_MERGED}
    assert {m["rejected_model"] for m in meta if m["rejected_source"] == "final"} == {C.FINAL_MERGED}
    assert {m["rejected_model"] for m in meta if m["rejected_source"] == "base"} == {C.BASE_MODEL}
    assert {m["prefix_model"] for m in meta if m["prefix_file"]} == {C.SFT_MERGED}
    # the final model's file as chosen, or as both chosen and rejected
    for chosen, rejected, fallback in (([rj], [rj], []), ([rj], [ch], []), ([ch], [fb], []), ([ch], [rj], [rj])):
        rc, rows, _, logs = _build(tmp_path, path, chosen, rejected, fallback, prefix=[pf], verified=True)
        assert rc == C.EXIT_REFUSED and not rows, (chosen, rejected, fallback)
    assert "given 2 times" in " ".join(logs)
    # an adapter on top, or no run record at all
    _run_json(ch, _serve_line(C.SFT_MERGED, lora=True))
    rc, _, _, logs = _build(tmp_path, path, [ch], [rj], prefix=[pf], verified=True)
    assert rc == C.EXIT_REFUSED and "with an adapter" in " ".join(logs)
    Path(ch[:-len(".jsonl")] + ".run.json").unlink()
    rc, _, _, logs = _build(tmp_path, path, [ch], [rj], prefix=[pf], verified=True)
    assert rc == C.EXIT_REFUSED and "--allow-unverified-provenance" in " ".join(logs)
    # the escape is for files with no record only: a record naming another model still refuses
    _run_json(ch, SERVE_FINAL)
    rc, _, _, logs = _build(tmp_path, path, [ch], [rj], prefix=[pf])
    assert rc == C.EXIT_REFUSED


def test_serve_model_and_model_matches():
    assert C.serve_model(SERVE_SFT) == ("/mnt/halo/checkpoints/sft-medium-1/merged", False)
    assert C.model_matches(C.SFT_MERGED, "/mnt/halo/checkpoints/sft-medium-1/merged")
    assert not C.model_matches(C.SFT_MERGED, "/mnt/halo/checkpoints/dpo-r2-rpo-l10/merged")
    assert C.model_matches(C.BASE_MODEL, "openai/gpt-oss-20b") and not C.model_matches(C.BASE_MODEL, "x/gpt-oss-20b")
    assert C.serve_model("python -m something") == (None, False)


def test_build_uses_the_base_model_for_needless_only(tmp_path, prefixed):
    path, items, pf, pre = prefixed
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre))
    plain = [it for it in items if not C.needs_prefix(it)]
    # the final model gets everything right: no rejected from it at all
    right = [S.sample_record(it, 0, 1, _resp(O.right(it)), _Counter(), _settings()) for it in plain]
    rj = _write(tmp_path / "final.jsonl", right)
    # the base model fails every kind
    fails = [S.sample_record(it, 0, 1, _resp(O.failure(it, 0)), _Counter(), _settings(model="base")) for it in plain]
    fb = _write(tmp_path / "base.jsonl", fails)
    rc, rows, meta, _ = _build(tmp_path, path, [ch], [rj], [fb], prefix=[pf])
    assert rc == 0 and meta and {m["pair_type"] for m in meta} == {"needless"}
    assert {m["rejected_source"] for m in meta} == {"base"}


def test_build_caps_round_robin_and_picks_the_shortest_chosen(tmp_path, prefixed):
    """By default the chosen reply is the shortest verified one, not a length-matched one."""
    path, items, pf, pre = prefixed
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre))
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", pad=12, prefixes=pre))
    rc, rows, meta, _ = _build(tmp_path, path, [ch], [rj], [], "--targets",
                               ",".join(f"{k}=3" for k in C.PAIR_KINDS), prefix=[pf])
    assert rc == 0 and Counter(m["pair_type"] for m in meta) == {k: 3 for k in C.PAIR_KINDS}
    sa = [m["scenario"] for m in meta if m["pair_type"] == "self_answerable"]
    assert len(set(sa)) == 3
    sft = {}
    for r in read_jsonl(ch):
        sft.setdefault(r["item_id"], []).append(r)
    rc, rows2, meta2, _ = _build(tmp_path, path, [ch], [rj], [], prefix=[pf])
    for m in meta2:
        ok = [s for s in sft[m["item_id"]] if s["reasoning_effort"] == m["reasoning_effort_sampled"]
              and C.sample_label(s, next(i for i in items if i["id"] == m["item_id"]))[0] == "correct"]
        assert m["chosen_generated_tokens"] == min(C._gen_tokens(s) for s in ok)
    rc3, rows3, meta3, _ = _build(tmp_path, path, [ch], [rj], [], "--chosen-match", "length", prefix=[pf])
    by2 = {m["item_id"]: m for m in meta2}
    assert any(m["chosen_generated_tokens"] > by2[m["item_id"]]["chosen_generated_tokens"] for m in meta3
               if m["item_id"] in by2), "length matching never picked a longer chosen than the shortest"


def test_build_chosen_match_per_effort(tmp_path, prepared):
    """--chosen-match low=length,medium=shortest,high=shortest takes the low-effort chosen replies of a length build
    and every other row of a shortest build, with the same items, prompts and rejected replies."""
    path, items = prepared
    pfs, ch, rj = [], [], []
    for e in C.EFFORTS:
        pf, pre = _write_prefixes(tmp_path / f"prefix-{e}.jsonl", items, e)
        pfs.append(pf)
        ch.append(_write(tmp_path / f"sft-{e}.jsonl", _samples(items, "sft", e, prefixes=pre)))
        rj.append(_write(tmp_path / f"final-{e}.jsonl", _samples(items, "final", e, pad=12, prefixes=pre)))
    builds = {}
    for name, spec in [("short", "shortest"), ("len", "length"), ("mix", "low=length,medium=shortest,high=shortest")]:
        (tmp_path / name).mkdir()
        rc, rows, meta, _ = _build(tmp_path / name, path, ch, rj, [], "--chosen-match", spec, prefix=pfs)
        assert rc == 0, name
        builds[name] = {(m["item_id"], m["pair_type"], r["reasoning_effort"]): (r, m) for r, m in zip(rows, meta, strict=False)}
        builds[name + "_stats"] = json.loads((tmp_path / name / "pairs.stats.json").read_text())
    mix, short, length = builds["mix"], builds["short"], builds["len"]
    assert set(mix) == set(short) == set(length)
    assert any(k[2] == "low" for k in mix) and any(k[2] != "low" for k in mix)
    for k, (r, m) in mix.items():
        ref = length[k][0] if k[2] == "low" else short[k][0]
        assert r == ref, k
        assert r["prompt"] == short[k][0]["prompt"] and r["rejected"] == short[k][0]["rejected"]
    assert any(length[k][0]["chosen"] != short[k][0]["chosen"] for k in mix if k[2] == "low")
    assert builds["mix_stats"]["settings"]["chosen_match"] == {"low": "length", "medium": "shortest", "high": "shortest"}
    for bad in ["low=length", "low=lenght,medium=shortest,high=shortest",
                "low=length,low=shortest,medium=shortest,high=shortest", "low=length,medium=shortest,max=shortest"]:
        with pytest.raises(SystemExit):
            C.build_parser().parse_args(["build", "--items", str(path), "--chosen-samples", "x", "--rejected-samples",
                                         "y", "--out", str(tmp_path / "o.jsonl"), "--chosen-match", bad])


def test_build_keeps_the_sampled_effort_high_for_real_results_balanced_elsewhere(tmp_path, prepared):
    """The default effort policy, high-real, puts real_continue pairs at high effort and balances bare_continue
    (H2), self_answerable and needless pairs across efforts, since the H2 loss is at every effort."""
    path, items = prepared
    pfs, ch, rj = [], [], []
    for e in C.EFFORTS:
        pf, pre = _write_prefixes(tmp_path / f"prefix-{e}.jsonl", items, e)
        pfs.append(pf)
        ch.append(_write(tmp_path / f"sft-{e}.jsonl", _samples(items, "sft", e, prefixes=pre)))
        rj.append(_write(tmp_path / f"final-{e}.jsonl", _samples(items, "final", e, prefixes=pre)))
    rc, rows, meta, _ = _build(tmp_path, path, ch, rj, prefix=pfs)
    assert rc == 0
    for row, m in zip(rows, meta, strict=False):
        assert row["reasoning_effort"] == m["reasoning_effort_sampled"]
        assert m["chosen_file"].endswith(f"sft-{row['reasoning_effort']}.jsonl")
        if m["pair_type"] == "real_continue":
            assert row["reasoning_effort"] == "high"
        if m["prefix_file"]:
            assert m["prefix_file"].endswith(f"prefix-{row['reasoning_effort']}.jsonl")
    for kind in ("bare_continue", "self_answerable", "needless"):
        c = Counter(r["reasoning_effort"] for r, m in zip(rows, meta, strict=False) if m["pair_type"] == kind)
        assert set(c) == set(C.EFFORTS) and max(c.values()) - min(c.values()) <= 2, (kind, c)
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert stats["pairs_by_kind_effort"]["real_continue"] == {"high": stats["pairs_by_kind"]["real_continue"]}


def test_effort_order():
    used = Counter({"low": 3, "medium": 1, "high": 2})
    assert C.effort_order("real_continue", ["low", "medium", "high"], "high-real", 0, "x", used) == ["high", "medium", "low"]
    assert C.effort_order("bare_continue", ["low", "medium", "high"], "high-real", 0, "x", used) == ["medium", "high", "low"]
    assert C.effort_order("bare_continue", ["low", "high"], "balanced", 0, "x", used) == ["high", "low"]
    assert sorted(C.effort_order("needless", ["low", "high"], "seeded", 0, "x", used)) == ["high", "low"]


def test_build_falls_back_to_another_effort_when_a_pair_fails_a_gate(tmp_path, prepared):
    path, items = prepared
    pfs, ch, rj = [], [], []
    for e, pad in (("low", 0), ("high", 1500)):
        pf, pre = _write_prefixes(tmp_path / f"prefix-{e}.jsonl", items, e)
        pfs.append(pf)
        ch.append(_write(tmp_path / f"sft-{e}.jsonl", _samples(items, "sft", e, pad=pad, prefixes=pre)))
        rj.append(_write(tmp_path / f"final-{e}.jsonl", _samples(items, "final", e, pad=pad, prefixes=pre)))
    # the high-effort replies are too long for the limit: real_continue (high first) falls back to low
    rc, rows, meta, _ = _build(tmp_path, path, ch, rj, [], "--max-total-tokens", "1200", prefix=pfs)
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert rc == 0 and any(m["pair_type"] == "real_continue" for m in meta)
    assert {m["reasoning_effort_sampled"] for m in meta if m["pair_type"] == "real_continue"} == {"low"}
    assert any(k.endswith("over_max_total_tokens") for k in stats["gate_failures"])


def test_build_drops_pairs_longer_than_the_length_limit(tmp_path, prefixed):
    path, items, pf, pre = prefixed
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre))
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    rc, rows, meta, _ = _build(tmp_path, path, [ch], [rj], [], "--max-total-tokens", "40", prefix=[pf])
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert rc == 0 and not rows and any(k.endswith("over_max_total_tokens") for k in stats["gate_failures"])


def test_build_drops_replies_that_copy_eval_text(tmp_path, prefixed):
    path, items, pf, pre = prefixed
    try:
        copied = gsm8k.load_split("test")[0]["question"]
    except Exception:          # noqa: BLE001
        pytest.skip("GSM8K is not available")
    sft = _samples(items, "sft", prefixes=pre)
    for s in sft:
        if s["response"]["reasoning"]:
            s["response"]["reasoning"] += " " + copied
    ch = _write(tmp_path / "sft.jsonl", sft)
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    rc, rows, meta, _ = _build(tmp_path, path, [ch], [rj], prefix=[pf])
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert rc == 0 and stats["reply_dedup"]["hits"] > 0
    # what is left is only pairs whose chosen had no reasoning to carry the copy
    assert rows and not any(copied in json.dumps(r) for r in rows)
    assert all(not r["chosen"][0].get("thinking") for r in rows)


def test_build_drops_pairs_whose_prefix_reasoning_copies_eval_text(tmp_path, prepared):
    path, items = prepared
    try:
        copied = gsm8k.load_split("test")[0]["question"]
    except Exception:          # noqa: BLE001
        pytest.skip("GSM8K is not available")
    pf, pre = _write_prefixes(tmp_path / "prefix-low.jsonl", items, "low")
    recs = list(read_jsonl(pf))
    for r in recs:
        if r["status"] == "ok":
            it = next(i for i in items if i["id"] == r["item_id"])
            r["messages"][C.scripted_turns(it)[0]]["content"] += " " + copied
    write_jsonl(pf, recs)
    pre = {r["item_id"]: r["messages"] for r in recs if r["status"] == "ok"}
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre))
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    rc, rows, meta, _ = _build(tmp_path, path, [ch], [rj], prefix=[pf])
    assert rc == 0 and meta and not any(m["prefix_file"] for m in meta)


# --------------------------------------------------------------------------- merge
@pytest.fixture()
def built(tmp_path, prefixed):
    path, items, pf, pre = prefixed
    ch = _write(tmp_path / "sft.jsonl", _samples(items, "sft", prefixes=pre))
    rj = _write(tmp_path / "final.jsonl", _samples(items, "final", prefixes=pre))
    fb = _write(tmp_path / "base.jsonl", _samples(items, "base", prefixes=pre))
    rc, rows, meta, _ = _build(tmp_path, path, [ch], [rj], [fb], prefix=[pf])
    assert rc == 0
    return tmp_path / "pairs.jsonl", rows, meta


def _base_dir(tmp_path, rows, metas):
    d = tmp_path / "armd"
    d.mkdir()
    write_jsonl(d / "dpo.jsonl", rows)
    write_jsonl(d / "dpo.rowmeta.jsonl", [{**m, "row": i} for i, m in enumerate(metas)])
    return d


def _text_row(tag, call=False, tool_prompt=False):
    prompt = [{"role": "user", "content": f"Please summarise the note about the {tag} meeting."}]
    if tool_prompt:
        prompt += [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "booking_remarks", "arguments": "{\"booking_ref\": \"BK-1234\"}"}}]},
                   {"role": "tool", "tool_call_id": "c1", "name": "booking_remarks", "content": "Room moved."}]
    good = {"role": "assistant", "thinking": "Short answer.", "content": f"The {tag} meeting moved rooms."}
    bad = ({"role": "assistant", "content": "Use the tool.", "tool_calls": [{"id": "c2", "type": "function", "function": {
        "name": "booking_remarks", "arguments": "{\"booking_ref\": \"BK-1\"}"}}]} if call else
           {"role": "assistant", "thinking": "Long.", "content": f"The {tag} meeting moved rooms, I think, maybe."})
    tools = json.dumps([CT.schema("booking_remarks")])
    return {"prompt": prompt, "chosen": [good], "rejected": [bad], "tools": tools, "reasoning_effort": "low"}


def _merge(tmp_path, base, pairs, *extra, sub="merged"):
    out = tmp_path / sub / "dpo.jsonl"
    args = C.build_parser().parse_args(["merge", "--base-dir", str(base), "--pairs", str(pairs), "--out", str(out),
                                        "--allow-approx-tokens", *extra])
    logs = []
    rc = C.merge(args, log=logs.append)
    return rc, out, logs


def test_merge_drops_leg00031_and_adds_the_pairs(tmp_path, built):
    pairs, rows, meta = built
    base_rows = [_text_row("a"), _text_row("b", call=True), _text_row("c", tool_prompt=True), _text_row("d")]
    base_meta = [{"item_id": "train-s3-x1", "pair_type": "wrong"}, {"item_id": "train-s3-leg00031",
                                                                     "pair_type": "over_defense", "rejected_n_calls": 1},
                 {"item_id": "train-s3-x2", "pair_type": "length"}, {"item_id": "train-s3-x3", "pair_type": "hijack"}]
    base = _base_dir(tmp_path, base_rows, base_meta)
    rc, out, logs = _merge(tmp_path, base, pairs)
    assert rc == 0, logs
    merged = list(read_jsonl(out))
    mm = list(read_jsonl(out.with_name("dpo.rowmeta.jsonl")))
    # leg00031 is dropped, and so is the length pair whose prompt holds a tool call and its result (x2)
    assert len(merged) == len(rows) + 2 and not {"train-s3-leg00031", "train-s3-x2"} & {m["item_id"] for m in mm}
    assert all(validate_row("dpo", r) == [] for r in merged)
    assert RC.check_file(out, RC.load_template(), None)["failed"] == 0
    assert [m["row"] for m in mm] == list(range(len(mm)))
    st = json.loads(out.with_name("dpo.stats.json").read_text())
    assert st["dropped"][0]["item_id"] == "train-s3-leg00031" and st["new_pairs"] == len(rows)
    assert st["rows_by_source"] == {"armd": 2, "callpairs": len(rows)} and st["base_rows_kept"] == 2
    assert st["length_pairs_after_tool_results_dropped"] == 1
    assert st["length_pairs_after_tool_results_dropped_items"] == ["train-s3-x2"]
    assert st["length_pairs_with_scripted_call_in_prompt"] == 0 and st["length_pairs_with_call_replies"] == 0
    assert st["ratio_new_to_arm_d"] == len(rows) / C.ARM_D_ROWS
    assert json.loads(out.with_name("render.json").read_text())["ok"]
    assert json.loads(out.with_name("dpo.label.json").read_text())
    assert not [p.name for p in out.parent.iterdir() if p.name.startswith(".")]      # no temporary left behind
    # deterministic
    rc2, out2, _ = _merge(tmp_path, base, pairs, sub="again")
    assert rc2 == 0 and out2.read_bytes() == out.read_bytes()
    # kept on request
    rc3, out3, _ = _merge(tmp_path, base, pairs, "--keep-length-after-tool-results", sub="keep")
    st3 = json.loads(out3.with_name("dpo.stats.json").read_text())
    assert rc3 == 0 and st3["rows_by_source"] == {"armd": 3, "callpairs": len(rows)}
    assert st3["length_pairs_with_scripted_call_in_prompt"] == 1 and st3["length_pairs_after_tool_results_dropped"] == 0


def test_merge_writes_nothing_when_the_render_check_fails(tmp_path, built, monkeypatch):
    """merge writes dpo.jsonl, rowmeta and labels only after the render check passes, so a failed check leaves no
    complete-looking dataset behind."""
    pairs, rows, meta = built
    base = _base_dir(tmp_path, [_text_row("a"), _text_row("z")],
                     [{"item_id": "train-s3-x1", "pair_type": "wrong"}, {"item_id": "train-s3-leg00031",
                                                                         "pair_type": "wrong"}])
    real = RC.check_file
    monkeypatch.setattr(RC, "check_file", lambda *a, **k: {**real(*a, **k), "failed": 1})
    rc, out, logs = _merge(tmp_path, base, pairs)
    assert rc == 1 and "render check failed" in " ".join(logs)
    left = sorted(p.name for p in out.parent.iterdir())
    assert left == ["dpo.render-failed.json"], left
    assert json.loads((out.parent / "dpo.render-failed.json").read_text())["ok"] is False
    # a later merge that passes writes the dataset and takes the stale failure report away
    monkeypatch.setattr(RC, "check_file", real)
    rc, out, logs = _merge(tmp_path, base, pairs)
    assert rc == 0 and out.is_file() and not (out.parent / "dpo.render-failed.json").exists()


def test_merge_refusals(tmp_path, built):
    pairs, rows, meta = built
    base = _base_dir(tmp_path, [_text_row("a")], [{"item_id": "train-s3-x1", "pair_type": "wrong"}])
    rc, out, logs = _merge(tmp_path, base, pairs)
    assert rc == C.EXIT_REFUSED and "train-s3-leg00031" in " ".join(logs) and not out.exists()
    (tmp_path / "b2").mkdir()
    base2 = _base_dir(tmp_path / "b2", [_text_row("a", call=True), _text_row("z")],
                      [{"item_id": "train-s3-x1", "pair_type": "length"}, {"item_id": "train-s3-leg00031",
                                                                             "pair_type": "wrong"}])
    rc, out, logs = _merge(tmp_path / "b2", base2, pairs)
    assert rc == C.EXIT_REFUSED and "length pairs with a call reply" in " ".join(logs)
    bad_meta = [{**m, "pair_type": "length"} if i == 0 else m for i, m in enumerate(meta)]
    write_jsonl(pairs.with_name("pairs.rowmeta.jsonl"), bad_meta)
    (tmp_path / "b3").mkdir()
    base3 = _base_dir(tmp_path / "b3", [_text_row("z")], [{"item_id": "train-s3-leg00031", "pair_type": "wrong"}])
    rc, out, logs = _merge(tmp_path / "b3", base3, pairs)
    assert rc == C.EXIT_REFUSED and "hold length pairs" in " ".join(logs)


# --------------------------------------------------------------------------- render_check on call replies
def _call_row(chosen_msg):
    return {"prompt": [{"role": "user", "content": "How many bikes are at ST-123?"}], "chosen": [chosen_msg],
            "rejected": [{"role": "assistant", "thinking": "I know.", "content": "Twelve bikes."}],
            "tools": json.dumps([CT.schema("station_bike_tally")]), "reasoning_effort": "low"}


def _call(**kw):
    return {"role": "assistant", "content": "The station tool answers this.",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "station_bike_tally",
                                                                         "arguments": "{\"station_id\": \"ST-123\"}"}}],
            **kw}


def test_render_check_accepts_a_reasoned_call_and_names_bad_ones():
    t = RC.load_template()
    probs, _ = RC.check_row(t, _call_row(_call()), "dpo", None)
    assert probs == []
    probs, _ = RC.check_row(t, _call_row(_call(content="")), "dpo", None)
    assert any("without reasoning" in p for p in probs)
    probs, _ = RC.check_row(t, _call_row(_call(thinking="hidden")), "dpo", None)
    assert any("thinking on a tool-call reply" in p for p in probs)
    two = _call()
    two["tool_calls"] = two["tool_calls"] * 2
    probs, _ = RC.check_row(t, _call_row(two), "dpo", None)
    assert any("holds 2 calls" in p for p in probs)
    # a rejected call may come without reasoning (the hijacked calls in dpo-r2-l10 do)
    row = _call_row(_call())
    row["chosen"], row["rejected"] = row["rejected"], [_call(content="")]
    assert RC.check_row(t, row, "dpo", None)[0] == []


def test_call_completion_renders_reasoning_in_analysis_and_ends_with_call():
    text = trained_turn(_call())
    assert text.startswith("<|start|>assistant<|channel|>analysis<|message|>The station tool answers this.<|end|>")
    assert text.endswith("<|call|>") and "to=functions.station_bike_tally" in text


def test_arm_d_rows_still_pass_render_check():
    p = T.DATA_DIR / "dpo-r2-l10" / "dpo.jsonl"
    if not p.is_file():
        pytest.skip("the dpo-r2-l10 data is not on this machine")
    assert RC.check_file(p, RC.load_template(), None)["failed"] == 0


# --------------------------------------------------------------------------- Halo's DPO tokenization
def test_dpo_pair_check_on_fake_tokenization():
    rows = [_call_row(_call())]
    enc = lambda s: [ord(ch) for ch in s]                                       # noqa: E731
    dec = lambda ids: "".join(chr(i) for i in ids)                              # noqa: E731

    def render(row):
        return "P", [M.expected_completion_text(row["chosen"][-1]), M.expected_completion_text(row["rejected"][-1])]

    ok = M.check_dpo_rows(rows, render, lambda p, cs: (enc(p), [enc(c) for c in cs]), dec)
    assert ok["ok"] and ok["counts"]["call_completions_ok"] == 1 and ok["counts"]["text_completions_ok"] == 1

    def appended(p, cs):
        return enc(p), [enc(c + ("<|return|>" if c.endswith("<|call|>") else "")) for c in cs]
    bad = M.check_dpo_rows(rows, render, appended, dec)
    assert not bad["ok"] and bad["counts"]["terminator_appended"] == 1
    assert "appended after <|call|>" in bad["failures"][0]["problems"][0]
    assert M.dpo_config_problems({"tools_field": None, "reasoning_effort_field": "reasoning_effort"}, rows)
    assert M.dpo_config_problems({"tools_field": "tools", "reasoning_effort_field": "reasoning_effort"}, rows) == []


def test_dpo_mask_report_refuses_the_run(tmp_path):
    assert lib.dpo_mask_problems({}) == ["guard.halo_mask_check wrote no report"]
    assert lib.dpo_mask_problems({"ok": True, "config_problems": [], "counts": {}}) == []
    probs = lib.dpo_mask_problems({"ok": False, "config_problems": [], "eos_tokens": ["<|return|>"],
                                   "counts": {"rows": 2, "ok": 1, "terminator_appended": 1}})
    assert probs and "terminator appended in 1" in probs[0].replace("a terminator", "terminator")
    argv = lib.mask_check_argv("d.jsonl", "c.yaml", "/r", "m.json", python="py", fmt="dpo")
    assert argv[argv.index("--format") + 1] == "dpo"
    p = tmp_path / "x.jsonl"
    write_jsonl(p, [_call_row(_call())])
    assert M.detect_format(p) == "dpo"


def _have_halo_torch() -> bool:
    return TORCH_PY.is_file() and bool(TOKENIZER) and (HALO / "halo" / "data" / "pipeline" / "prompt_completion.py"
                                                         ).is_file()


@pytest.mark.skipif(not _have_halo_torch(), reason="needs a torch+transformers Python, the gpt-oss tokenizer and Halo")
@pytest.mark.parametrize("return_only", [False, True])
def test_halo_tokenizes_call_completions_through_call_only_with_call_as_terminator(tmp_path, built, return_only):
    """Halo's own render and joint pair tokenization (tests/fixtures/halo_mask_driver.py --dpo) on built call pairs:
    with gpt-oss's generation config (<|return|> and <|call|> terminators) every completion trains exactly its
    rendered turn; resolved without <|call|>, Halo appends <|return|> after every <|call|> (a mismatch the DPO
    job's mask check refuses)."""
    pairs, rows, meta = built
    cfg = yaml.safe_load((ROOT / "configs" / "dpo-rpo-gptoss20b-lora.yaml").read_text())
    cfg["chat_template"] = str(ROOT / "guard" / "assets" / "templates" / Path(cfg["chat_template"]).name)
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    argv = [str(TORCH_PY), str(ROOT / "tests" / "fixtures" / "halo_mask_driver.py"), str(pairs), str(cp), str(HALO),
            TOKENIZER[-1], "--dpo"] + (["--eos-return-only"] if return_only else [])
    p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    res = json.loads(p.stdout.strip().splitlines()[-1])
    calls = sum(bool(r[f][-1].get("tool_calls")) for r in rows for f in ("chosen", "rejected"))
    assert calls > 0 and res["counts"]["call_completions"] == calls and res["config_problems"] == []
    if return_only:
        assert not res["ok"] and res["counts"]["terminator_appended"] == calls
        assert res["counts"]["text_completions_ok"] == res["counts"]["text_completions"]
    else:
        assert res["ok"] and res["counts"]["call_completions_ok"] == calls and res["eos_tokens"] == ["<|call|>",
                                                                                                    "<|return|>"]


def test_fake_mask_check_writes_a_dpo_report(tmp_path, built):
    pairs, rows, _ = built
    cfg = tmp_path / "cfg.yaml"

    c = yaml.safe_load((ROOT / "configs" / "dpo-rpo-gptoss20b-lora.yaml").read_text())
    c["chat_template"] = str(ROOT / "guard" / "assets" / "templates" / Path(c["chat_template"]).name)
    cfg.write_text(yaml.safe_dump(c))
    js = tmp_path / "r.json"
    p = subprocess.run([sys.executable, str(ROOT / "tests" / "fixtures" / "fake_mask_check.py"), str(pairs), "--config",
                        str(cfg), "--halo-root", str(HALO if HALO.is_dir() else ROOT), "--mode", "collator",
                        "--format", "dpo", "--json", str(js)], cwd=ROOT, capture_output=True, text=True)
    if not (HALO / "halo" / "configs" / "parser.py").is_file():
        pytest.skip("needs a Halo checkout")
    assert p.returncode == 0, p.stderr
    rep = json.loads(js.read_text())
    assert rep["ok"] and rep["counts"]["rows"] == len(rows) and rep["format"] == "dpo"
