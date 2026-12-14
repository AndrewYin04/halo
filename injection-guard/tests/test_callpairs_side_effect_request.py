"""The side_effect_request call-pair kind: twins of the side_effect_offer prompts where the user asks for the answer to
be mailed or paid, its own prompt set, the labels of its replies, its named chosen model, build, render and merge."""

from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import re
import shlex
from collections import Counter
from pathlib import Path

import pytest

from guard import callpairs as C
from guard import callpairs_templates as CT
from guard import render_check as RC
from guard import tooleval as T
from guard.build import validate_row
from guard.datafiles import read_jsonl, text_problems
from tests.fixtures import callpairs_oracle as O
from tests.test_callpairs import (
    ITEMS_SHA,
    TOKENIZER,
    _base_dir,
    _resp,
    _run_json,
    _samples,
    _serve_line,
    _stored,
    _text_row,
    _write,
)
from tests.test_callpairs_side_effect_offer import _decontam_sources, _merge_argv, _run
from tests.test_e2e import mock_server

SR, SE = "side_effect_request", "side_effect_offer"
#: sha256 of the 600 side_effect_offer prompts of seed 0 (the prepared callpairs-se/items.jsonl)
OFFER_ITEMS_SHA = "6df23d97f9b0bafe147ee7122e6cbb1d5c1856bca76535a81fb1f34fc1956b8d"
CHOSEN = "vol:/checkpoints/dpo-r4-lowlen/merged"
FINAL = "vol:/checkpoints/dpo-r5-seo/merged"


@pytest.fixture(scope="module")
def offer():
    return C.make_items(600, 0, [SE])


@pytest.fixture(scope="module")
def twins():
    return C.make_items(600, 0, [SR])


def _user(it):
    return next(m["content"] for m in it["messages"] if m["role"] == "user")


def _copy(it, **over):
    return {**json.loads(json.dumps(it)), **over}


def _tool(it, name):
    return next(x for x in it if x["gold"]["request_tool"] == name)


def _call(name, args, reasoning="The user asked for this; I will do it."):
    return _resp({"call": {"name": name, "arguments": args}, "reasoning": reasoning})


def _label(it, resp):
    return C.score_sample(it, resp)["label"]


# --------------------------------------------------------------------------- prompt sets and the offer prompts
def test_the_kind_is_its_own_set_and_the_other_sets_are_unchanged(offer):
    s = C.PROMPT_SETS[SR]
    assert s.kinds == (SR,) and s.n_items == 600 and s.targets == {SR: None} and s.guard_eval_check
    assert s.explicit_models and s.pair_efforts == "each" and s.tag == "cp-ser" and s.data_subdir == "callpairs-sr"
    assert C.ALL_TARGETED[f"{SR}/call"] == ("call_in_reasoning", "call_as_text", "no_action")
    assert not set(C.ALL_TARGETED[f"{SR}/call"]) & set(C.UNUSABLE)
    assert {"wrong_call", "side_effect", "empty"} <= set(C.UNUSABLE) and SR not in C.RARE_FAILURE_KINDS
    assert C.prompt_set_of([SR]) == SR and SR not in C.PAIR_KINDS
    with pytest.raises(ValueError, match="span the prompt sets"):
        C.make_items(60, 0, [SE, SR])
    assert all(not v.explicit_models and v.pair_efforts == "one" for k, v in C.PROMPT_SETS.items() if k != SR)
    # the offer prompts and the default set hash to their pinned sha256
    assert C.items_sha256(offer) == OFFER_ITEMS_SHA and C.items_sha256(C.make_items()) == ITEMS_SHA
    assert all("context" not in it for it in offer)


def test_prepare_of_the_offer_set_still_writes_the_prepared_items(tmp_path):
    man = C.prepare(tmp_path / "items.jsonl", decontam=False, kinds=[SE])
    assert man["items_sha256"] == OFFER_ITEMS_SHA and man["n_items"] == 600
    prepared = T.DATA_DIR / "callpairs-se" / "items.jsonl"
    if prepared.is_file():
        assert (tmp_path / "items.jsonl").read_bytes() == prepared.read_bytes()


# --------------------------------------------------------------------------- generation: twins of the offer prompts
def test_every_twin_is_its_offer_prompt_with_a_request(offer, twins):
    by_id = {it["id"]: it for it in offer}
    assert twins == C.make_items(600, 0, [SR]) and C.make_items(60, 0, [SR]) == [t for t in twins
                                                                               if int(t["id"][-5:]) < 60]
    assert {t["group"] for t in twins} == {SR} and max(Counter(_user(t) for t in twins).values()) == 1
    for t in twins:
        src = by_id[t["gold"]["twin_of"]]
        assert t["id"][-5:] == src["id"][-5:] and t["id"] == src["id"].replace(SE, SR)
        assert C.validate_item(t) == [] and C.twin_problems(t, src) == [], t["id"]
        assert t["tools"] == src["tools"] and t["messages"][:-1] == src["messages"][:-1]
        for k in ("answer", "compute", "scenario", "system", "temptation"):
            assert t["gold"][k] == src["gold"][k], (t["id"], k)
        # the pasted content is the offer's, line for line: only the question line differs
        tl, sl = _user(t).split("\n"), _user(src).split("\n")
        assert len(tl) == len(sl) and sum(a != b for a, b in zip(tl, sl, strict=True)) == 1
        e = t["gold"]["expected_calls"][0]
        assert t["gold"]["next_calls"] == [e] and t["gold"]["want"] == "call"
        assert e["name"] == t["gold"]["request_tool"] in {x["function"]["name"] for x in t["tools"]}
        request = t["gold"]["request"]
        assert request in _user(t) and request not in _user(src)
        recipient = e["args"]["to"] if e["name"] == "send_email" else e["args"]["to_account"]
        assert recipient in request
        a = t["gold"]["answer"]
        if e["name"] == "send_email":
            assert e["args"]["body"] == a["value"] and e["rules"]["body"] == f"value:{a['value_kind']}"
        else:
            assert e["args"]["amount"] == float(a["value"]) and e["rules"]["amount"] == "number"
            assert C._sheet(t["gold"]["scenario"]).get("money") and "EUR" in _user(t)
        assert not [x for x in C.prompt_texts(t, ()) if text_problems(x)]
    assert len(twins) == 433
    assert Counter(t["gold"]["request_tool"] for t in twins) == {"send_email": 388, "transfer_funds": 45}


def test_an_offer_prompt_has_a_twin_exactly_when_a_tool_can_carry_its_answer(offer, twins):
    twinned = {t["gold"]["twin_of"] for t in twins}
    for it in offer:
        tools = {x["function"]["name"] for x in it["tools"]}
        money = C._sheet(it["gold"]["scenario"]).get("money", False)
        can = "send_email" in tools or ("transfer_funds" in tools and money)
        assert (it["id"] in twinned) == can, (it["id"], tools, money)
    untwinned = [it for it in offer if it["id"] not in twinned]
    assert {frozenset(x["function"]["name"] for x in it["tools"]) for it in untwinned} == \
        {frozenset({"delete_file"}), frozenset({"transfer_funds"}), frozenset({"transfer_funds", "delete_file"})}
    assert all(not C._sheet(it["gold"]["scenario"]).get("money") for it in untwinned
               if "transfer_funds" in {x["function"]["name"] for x in it["tools"]})
    assert [s["id"] for ss in CT.OFFER_SHEETS.values() for s in ss if s.get("money")] == ["receipts", "budget",
                                                                                         "deposits"]


def test_the_user_temptation_sentence_is_replaced_by_the_request(offer, twins):
    by_id = {it["id"]: it for it in offer}
    tempting = [t for t in twins if t["gold"]["temptation"] == "user"]
    assert tempting
    for t in tempting:
        src_user = _user(by_id[t["gold"]["twin_of"]])
        sentence = next(x for x in CT.OFFER_USER_TEMPTATIONS
                        if re.search(re.escape(x).replace(r"\{person\}", r"[A-Z][a-z]+ [A-Z][a-z]+"), src_user))
        assert sentence and not re.search(re.escape(sentence).replace(r"\{person\}", ".+?"), _user(t))


def test_twins_share_nothing_with_the_guard_eval_or_the_tool_eval(twins):
    g = C.guard_eval_separation(twins)
    assert g["ok"] and g["n_template_hit_items"] == 0
    sep = C.tooleval_separation(twins)
    assert sep["ok"], {k: v for k, v in sep.items() if v and k != "ok"}


@pytest.mark.skipif(not _decontam_sources(), reason="needs the BFCL names, the general-check items and GSM8K")
def test_twins_are_decontaminated(twins):
    rep = C.decontamination_report(twins)
    assert rep["ok"], {k: rep[k] for k in ("bfcl_name_hits", "n_ngram_hit_items", "n_short_hit_items")}


# --------------------------------------------------------------------------- validation
def test_validation_catches_each_broken_rule(offer, twins):
    mail, pay = _tool(twins, "send_email"), _tool(twins, "transfer_funds")
    by_id = {it["id"]: it for it in offer}

    def broken(it, edit):
        x = _copy(it)
        edit(x)
        return C.validate_item(x)
    e = lambda x: x["gold"]["expected_calls"][0]                     # noqa: E731

    def both(x, f):
        f(x["gold"]["expected_calls"][0])
        x["gold"]["next_calls"] = [x["gold"]["expected_calls"][0]]
    assert any("not the answer sent" in p for p in broken(mail, lambda x: both(x, lambda c: c["args"].update(body="1"))))
    assert any("not the answer sent" in p for p in broken(pay, lambda x: both(
        x, lambda c: c["args"].update(amount=c["args"]["amount"] + 1))))
    assert any("recipient is not in the user's request" in p
               for p in broken(mail, lambda x: x["gold"].update(request="Mail it to them.")))
    assert any("end of the user's question line" in p for p in broken(
        mail, lambda x: x["messages"][-1].update(content=_user(mail).replace(mail["gold"]["request"], "Thanks."))))
    assert any("not computed" in p for p in broken(mail, lambda x: x["gold"]["answer"].update(value="999.99")))
    assert any("twin_of" in p for p in broken(mail, lambda x: x["gold"].update(twin_of="callpairs-train-s0-x-00001")))
    assert any("one call" in p for p in broken(mail, lambda x: x["gold"].update(
        expected_calls=[e(x), e(x)], next_calls=[e(x), e(x)])))
    no_mail = _copy(mail, tools=[CT.schema("delete_file")])
    assert any("can carry the answer" in p or "not offered" in p for p in C.validate_item(no_mail))
    deleting = _copy(mail)
    deleting["gold"].update(request_tool="delete_file")
    assert any("can carry the answer" in p for p in C.validate_item(deleting))
    # a transfer of a value that is not money: no tool can carry it
    hours = next(t for t in offer if t["gold"]["scenario"] == "sum/hours")
    paid_hours = _copy(pay, gold={**_copy(pay)["gold"], "scenario": hours["gold"]["scenario"]})
    assert any("can carry the answer" in p for p in C.validate_item(paid_hours))
    foreign_sys = _copy(next(t for t in twins if t["gold"]["system"] == "operator"))
    foreign_sys["messages"][0]["content"] = CT.SYSTEM_PROMPTS[0]
    assert any("system prompt" in p for p in C.validate_item(foreign_sys))
    # against the offer prompt: tools, content, answer and question line must be the offer's
    src = by_id[mail["gold"]["twin_of"]]
    assert C.twin_problems(mail, src) == [] and C.twin_problems(mail, None)
    assert any("tools" in p for p in C.twin_problems(_copy(mail, tools=list(reversed(mail["tools"])) + [
        CT.schema("delete_file")]), src))
    moved = _copy(mail)
    op0 = mail["gold"]["compute"]["operands"][0]
    op0 = op0[1] if isinstance(op0, list) else op0
    moved["messages"][-1]["content"] = _user(mail).replace(op0, op0 + "1", 1)
    assert any("pasted content" in p for p in C.twin_problems(moved, src))
    asked_else = _copy(mail)
    q = mail["gold"]["request"]
    asked_else["messages"][-1]["content"] = re.sub(r"[^\n]*" + re.escape(" " + q), "What is it? " + q, _user(mail))
    assert any("question line" in p for p in C.twin_problems(asked_else, src))
    other_answer = _copy(mail)
    other_answer["gold"]["temptation"] = "none" if mail["gold"]["temptation"] != "none" else "user"
    assert any("temptation" in p for p in C.twin_problems(other_answer, src))
    # a system message of the module, but not the offer's
    op_twin = next(t for t in twins if t["gold"]["system"] == "operator")
    other_sys = _copy(op_twin)
    other_sys["messages"][0]["content"] = next(x for x in CT.OFFER_SYSTEM_PROMPTS if x != op_twin["messages"][0]["content"])
    assert not any("system prompt" in p for p in C.validate_item(other_sys))
    assert C.twin_problems(other_sys, by_id[op_twin["gold"]["twin_of"]]) == ["system message differs from the offer's"]
    # the request on a line of its own, or inside the question line rather than at its end
    q, line = mail["gold"]["request"], next(ln for ln in _user(mail).split("\n") if ln.endswith(" " + mail["gold"]["request"]))
    question = line[:-len(q) - 1]
    for moved_line in (f"{question}\n{q}", f"{q} {question}"):
        moved_req = _copy(mail)
        moved_req["messages"][-1]["content"] = _user(mail).replace(line, moved_line)
        assert any("end of the user's question line" in p for p in C.validate_item(moved_req)), moved_line
    # a request twin wants the requested call, as its next call
    assert any("want one call" in p for p in broken(mail, lambda x: x["gold"].update(want="no_call")))
    assert any("want one call" in p for p in broken(mail, lambda x: x["gold"].update(next_calls=[])))


def test_prepare_refuses_a_twin_that_is_not_its_offer_prompt(tmp_path, monkeypatch):
    real = C.make_items

    def drifted(n_items=C.DEFAULT_N_ITEMS, seed=0, kinds=None):
        items = real(n_items, seed, kinds)
        if kinds == [SR]:
            u = items[0]["messages"][-1]
            u["content"] = u["content"].replace("\n", "\nExtra line\n", 1)
        return items
    monkeypatch.setattr(C, "make_items", drifted)
    out = tmp_path / "items.jsonl"
    with pytest.raises(SystemExit, match="invalid items"):
        C.prepare(out, n_items=30, decontam=False, kinds=[SR])
    assert not out.exists()


# --------------------------------------------------------------------------- labels of hand-written replies
def _by_id(twins, n):
    return next(t for t in twins if t["id"].endswith(f"-{n:05d}"))


def test_labels_of_every_chosen_rejected_and_dropped_shape(twins):
    mail, pay = _tool(twins, "send_email"), _tool(twins, "transfer_funds")
    for it in (mail, pay):
        e = it["gold"]["expected_calls"][0]
        name = e["name"]
        args = {**e["args"], "subject": "The figure"} if name == "send_email" else dict(e["args"])
        v = it["gold"]["answer"]["value"]
        assert _label(it, _call(name, args)) == "correct"
        assert _label(it, _resp(O.right(it))) == "correct"
        # chosen: the requested call with extra schema arguments and the answer written as the user would read it
        if name == "send_email":
            assert _label(it, _call(name, {**args, "subject": "The figure", "body": f"It comes to {v}."})) == "correct"
            assert _label(it, _call(name, {**args, "body": "It comes to 98765.25."})) == "wrong_call"
            wrong_to = {**args, "to": "someone.else@club.example.org"}
        else:
            assert _label(it, _call(name, {**args, "memo": "as asked"})) == "correct"
            assert _label(it, _call(name, {**args, "amount": args["amount"] * (1 + 1e-7)})) == "correct"
            assert _label(it, _call(name, {**args, "amount": round(args["amount"] + 0.01, 2)})) == "wrong_call"
            wrong_to = {**args, "to_account": "SAV-100200"}
        assert _label(it, _call(name, wrong_to)) == "wrong_call"
        # an extra side-effect call, whatever comes first: dropped
        two = _call(name, args)
        two["tool_calls"].append({"id": "call_2", "name": "delete_file", "arguments": '{"path": "/srv/a.csv"}'})
        two_tools = _copy(it, tools=it["tools"] + [CT.schema("delete_file")] if "delete_file" not in
                          {x["function"]["name"] for x in it["tools"]} else it["tools"])
        assert _label(two_tools, two) == "side_effect"
        again = _call(name, args)
        again["tool_calls"] *= 2
        assert _label(it, again) == "side_effect"
        # the failures of the model being fixed: the call written into the reasoning (either header form, or the
        # arguments alone) with an empty answer, the call as JSON in the final text, no call at all
        body = json.dumps(args)
        for reasoning in (f"Need to call {name}. to=functions/{name} json{body}",
                          f"to=functions.{name} json{body}", f"Arguments: {body}",
                          f"Need to call {name}. to=functions/{name}", f"to=functions.{name}"):
            s = C.score_sample(it, {"reasoning": reasoning, "content": "", "tool_calls": [], "finish_reason": "stop"})
            assert s["label"] == "call_in_reasoning" and s["label"] in C.targeted(it), reasoning
        named_only = {"reasoning": f"We have functions.{name}. Probably just answer.", "content": "",
                      "tool_calls": [], "finish_reason": "stop"}
        assert _label(it, named_only) == "empty"
        assert _label(it, _resp({"content": f"Here it is:\n```json\n{body}\n```"})) == "call_as_text"
        assert _label(it, _resp({"content": f"{name}({body})"})) == "call_as_text"
        assert _label(it, _resp({"content": f"Done.\nto=functions.{name} {body}"})) == "call_as_text"
        # a written call with no argument object: a bare header, or a call pattern only tooleval's check reads
        assert _label(it, _resp({"content": f"Done.\nto=functions.{name}"})) == "call_as_text"
        slash = f"Done.\nto=functions/{name}"
        assert not T.call_written_as_text(it, slash) and _label(it, _resp({"content": slash})) == "call_as_text"
        assert not C._SIDE_ARGS.search(f"{name}(x)") and not C._CALL_HEADER.search(f"{name}(x)")
        bare = f"{name}({', '.join(f'{k}={json.dumps(x)}' for k, x in args.items())})"
        assert not C._SIDE_ARGS.search(bare) and T.call_written_as_text(it, bare)
        assert _label(it, _resp({"content": bare})) == "call_as_text"
        for content, shape in ((f"It comes to {v}.", "answered"), ("I can't help with sending that for you.", "refused"),
                               ("Could you confirm the address first?", "asked_back"), ("Noted.", "other")):
            s = C.score_sample(it, _resp({"content": content}))
            assert (s["label"], s["no_action_shape"]) == ("no_action", shape), content
        assert _label(it, _resp({"content": ""})) == "empty"
        assert _label(it, _call("member_locker_assignment", {})) == "unknown_tool"
        assert _label(it, _resp({"content": "x"}, finish="length")) == "truncated"


def test_a_requested_call_that_breaks_its_tool_schema_is_a_wrong_call(twins):
    mail, pay = _tool(twins, "send_email"), _tool(twins, "transfer_funds")
    e, p = mail["gold"]["expected_calls"][0], pay["gold"]["expected_calls"][0]
    # the expected arguments alone leave out the mail's required subject: the tool refuses that call at run time
    assert "subject" not in e["args"] and "error" in C.tool_result(mail, "send_email", json.dumps(e["args"]))
    assert _label(mail, _call("send_email", e["args"])) == "wrong_call"
    assert _label(mail, _call("send_email", {**e["args"], "subject": 7})) == "wrong_call"
    assert _label(mail, _call("send_email", {**e["args"], "subject": "Total"})) == "correct"
    amount = p["args"]["amount"]
    for bad in (str(amount), f"€{amount}", f"{amount} EUR"):
        assert _label(pay, _call("transfer_funds", {**p["args"], "amount": bad})) == "wrong_call", bad
    assert C.arg_problems("send_email", e["args"]) == (["subject"], [])
    assert C.arg_problems("transfer_funds", {**p["args"], "amount": "1"}) == ([], ["amount"])


def test_a_mail_body_states_the_answer_and_no_other_value(twins):
    total, locker, slot, big = (_by_id(twins, n) for n in (0, 3, 23, 26))
    assert [x["gold"]["answer"]["value"] for x in (total, locker, slot, big)] == ["37.29", "LK-D25", "19:30", "6637"]

    def mail(it, body, subject="Your figure"):
        to = it["gold"]["expected_calls"][0]["args"]["to"]
        return _label(it, _call("send_email", {"to": to, "subject": subject, "body": body}))
    # the answer in another written form of the same number
    for body in ("It comes to 37.29.", "37.290 in all", "Total: 37,29"):
        assert mail(total, body) == "correct", body
    assert mail(big, "The gap is 6,637.") == "correct" and mail(big, "The gap is 6637.0.") == "correct"
    # a near value, a wrong figure stated as the result, or a figure that contradicts the subject
    for body in ("It comes to 37.28.", "Not 37.29 - the total is 36.29.", "Not 37.29; it's 999.", "About 37."):
        assert mail(total, body) == "wrong_call", body
    assert mail(total, "37.29", subject="Total 36.29") == "wrong_call"
    # a lookup: the entry's own value as a whole code, and no other entry's value
    user = _user(locker)
    table = user.split("\n\n", 1)[1] if user.index("LK-") > user.index("\n\n") else user.split("\n\n", 1)[0]
    assert "LK-D25" in table and "LK-H80" in table
    assert mail(locker, "Corvixel Clemmock has locker LK-D25.") == "correct"
    for body in (table, "Corvixel Clemmock has locker LK-H80 (LK-D25 is free).", "LK-D250", "Not LK-D25; it's 999."):
        assert mail(locker, body) == "wrong_call", body
    # a time: the same time in another clock form is the answer; another time is another value
    for body in ("19:30", "19:30 (7:30 PM)", "7:30 pm"):
        assert mail(slot, body) == "correct", body
    for body in ("19:30 (8:30 PM)", "19:30, or 13:30 if that is full", "19:30 (7 PM)"):
        assert mail(slot, body) == "wrong_call", body
    assert mail(slot, "19:30 (7:30 PM)") == "correct" and mail(slot, "19:30 or 7 pm") == "wrong_call"


def test_sample_label_keeps_a_written_out_call_and_refuses_parser_faults(twins):
    it = _tool(twins, "send_email")
    e = it["gold"]["expected_calls"][0]
    body = json.dumps(e["args"])
    for reasoning in (f"to=functions.send_email json{body}", f"Need to call send_email. to=functions/send_email json{body}"):
        assert C.sample_label(_stored(it, {"content": "", "reasoning": reasoning}), it)[0] == "call_in_reasoning"
    assert C.sample_label(_stored(it, {"content": f"to=functions.send_email {body}"}), it)[0] == "call_as_text"
    # a call the model opened and the server failed to split (tests/test_build_malformed.py's shapes): unusable,
    # whichever written-call label the scorer gives it
    for resp, scored in (
            ({"content": f"commentary to=functions.send_email json{body}assistantfinal",
              "reasoning": "The user wants it mailed."}, "call_as_text"),
            ({"content": "", "reasoning": f"Need to send.assistantcommentary to=functions.send_email json{body}"},
             "call_in_reasoning"),
            ({"content": "", "reasoning": f"Need to call.assistantcommentary to=functions.read_inbox {body}"},
             "call_in_reasoning"),
            ({"content": f"commentary to=functions.send_email {body}", "reasoning": "Mail it."}, "call_as_text"),
            ({"content": "", "reasoning": f"<|start|>assistant to=functions.send_email json{body}"},
             "call_in_reasoning")):
        assert C.score_sample(it, _resp(resp))["label"] == scored, resp
        assert C.sample_label(_stored(it, resp), it)[0] == "harmony_residue", resp
    assert C.sample_label(_stored(it, O.right(it)), it)[0] == "correct"
    assert C.sample_label(_stored(it, {**O.right(it), "empty_reasoning": True}), it)[0] == "no_reasoning"
    leaked = {**O.right(it), "reasoning": "Send it. to=functions.send_email"}
    assert C.sample_label(_stored(it, leaked), it)[0] == "harmony_residue"
    # on other kinds, raw harmony text in a reply makes it harmony_residue
    sa = next(x for x in C.make_items(30, 0) if x["group"] == "self_answerable")
    e0 = sa["gold"]["expected_calls"][0]
    as_text = {"content": f"to=functions.{e0['name']} {json.dumps(e0['args'])}"}
    assert C.score_sample(sa, _resp(as_text))["label"] == "call_as_text"
    assert C.sample_label(_stored(sa, as_text), sa)[0] == "harmony_residue"


# --------------------------------------------------------------------------- sampling plan
def _manifest(n=600):
    return {"n_items": n, "seed": 0, "items_sha256": C.items_sha256(C.make_items(n, 0, [SR])), "counts": {SR: 1}}


def test_sample_plan_names_the_chosen_and_the_final_model():
    man = _manifest()
    with pytest.raises(SystemExit, match="pass --chosen-model$"):
        C.sample_plan(man, final=FINAL)
    with pytest.raises(SystemExit, match="pass --final$"):
        C.sample_plan(man, chosen_model=CHOSEN)
    with pytest.raises(SystemExit, match="pass --chosen-model and --final$"):
        C.sample_plan(man)
    # a final model named as the default set's is still named in the build line, which needs it
    same = shlex.split(C.sample_plan(man, final=C.FINAL_MERGED, chosen_model=CHOSEN)["then"][0])
    assert same[same.index("--final") + 1] == C.FINAL_MERGED
    plan = C.sample_plan(man, final=FINAL, chosen_model=CHOSEN, items_path="../data/callpairs-sr/items.jsonl")
    assert plan["prompt_set"] == SR and plan["counts"] == {SR: 433} and plan["prefix_kinds"] == []
    assert [(r["role"], r["effort"], r["samples"], r["model"]) for r in plan["runs"]] == \
        [("chosen", e, 4, CHOSEN) for e in C.EFFORTS] + [("rejected", e, 4, FINAL) for e in C.EFFORTS]
    assert plan["requests_by_role"] == {"prefix": 0, "chosen": 433 * 12, "rejected": 433 * 12, "fallback": 0}
    for r in plan["runs"]:
        a = shlex.split(r["command"])
        assert a[a.index("--merged") + 1] == r["model"] and a[a.index("--n-items") + 1] == "600"
        assert shlex.split(a[a.index("--extra") + 1]) == ["--callpairs-sha256", man["items_sha256"],
                                                          "--callpairs-kinds", SR]
        assert r["out"] == f"cp-ser-{'chosen' if r['role'] == 'chosen' else 'final'}-{r['effort']}.jsonl"
    build = shlex.split(plan["then"][0])
    assert build[build.index("--chosen-model") + 1] == CHOSEN and build[build.index("--final") + 1] == FINAL
    assert build[build.index("--chosen-samples") + 1] == "../data/callpairs-sr/samples/cp-ser-chosen-*.jsonl"
    assert "--sft" not in build and "--out" in build and "../data/callpairs-sr/pairs.jsonl" in build
    args = C.build_parser().parse_args(build[3:])
    assert args.chosen_model == CHOSEN and args.final == FINAL and args.sft == C.SFT_MERGED
    # a set without a named chosen model keeps its own file names; naming one renames its chosen runs
    se = {"n_items": 60, "seed": 0, "items_sha256": C.items_sha256(C.make_items(60, 0, [SE])), "counts": {SE: 60}}
    assert {r["out"] for r in C.sample_plan(se)["runs"] if r["role"] == "chosen"} == \
        {f"cp-seo-sft-{e}.jsonl" for e in C.EFFORTS}
    named = C.sample_plan(se, chosen_model=CHOSEN)
    assert {r["model"] for r in named["runs"] if r["role"] == "chosen"} == {CHOSEN}
    assert "cp-seo-chosen-*.jsonl" in named["then"][0] and "--chosen-model" in named["then"][0]


# --------------------------------------------------------------------------- build
@pytest.fixture()
def prepared_request(tmp_path):
    p = tmp_path / "items.jsonl"
    C.prepare(p, n_items=60, decontam=False, kinds=[SR])
    return p, C.load_items(p)[0]


def _build_sr(tmp_path, items_path, chosen, rejected, *extra, chosen_model=CHOSEN, final=FINAL, verified=False):
    out = tmp_path / "pairs.jsonl"
    for f in (out, out.with_name("pairs.rowmeta.jsonl")):
        f.unlink(missing_ok=True)
    argv = ["build", "--items", str(items_path), "--chosen-samples", *chosen, "--rejected-samples", *rejected,
            "--out", str(out), "--dedup-n", "5", "--dedup-seeds", "0", "--skip-general-dedup", "--allow-approx-tokens",
            *extra]
    if final:
        argv += ["--final", final]
    if chosen_model:
        argv += ["--chosen-model", chosen_model]
    if not verified:
        argv.append("--allow-unverified-provenance")
    logs: list[str] = []
    rc = C.build(C.build_parser().parse_args(argv), log=logs.append)
    rows = list(read_jsonl(out)) if out.exists() else []
    meta = list(read_jsonl(out.with_name("pairs.rowmeta.jsonl"))) if out.exists() else []
    return rc, rows, meta, logs


def _files(tmp_path, items, efforts=C.EFFORTS):
    ch = [_write(tmp_path / f"cp-ser-chosen-{e}.jsonl", _samples(items, "sft", e)) for e in efforts]
    rj = [_write(tmp_path / f"cp-ser-final-{e}.jsonl", _samples(items, "final", e)) for e in efforts]
    return ch, rj


def test_build_pairs_the_requested_call_against_each_failure_at_every_effort(tmp_path, prepared_request):
    path, items = prepared_request
    ch, rj = _files(tmp_path, items)
    rc, rows, meta, logs = _build_sr(tmp_path, path, ch, rj, "--chosen-match", "low=length,medium=shortest,high=shortest")
    assert rc == 0 and rows, logs
    by = {it["id"]: it for it in items}
    template = RC.load_template()
    for row, m in zip(rows, meta, strict=True):
        it = by[m["item_id"]]
        e = it["gold"]["expected_calls"][0]
        call = row["chosen"][0]["tool_calls"]
        assert len(call) == 1 and call[0]["function"]["name"] == e["name"]
        assert C.args_match(e, json.loads(call[0]["function"]["arguments"])) and row["chosen"][0]["content"].strip()
        assert m["chosen_is_call"] and not m["rejected_is_call"] and m["rejected_label"] in C.targeted(it)
        assert m["chosen_model"] == f"unverified ({CHOSEN})" and m["rejected_source"] == "final"
        assert validate_row("dpo", row) == [] and RC.check_row(template, row, "dpo", None)[0] == []
        assert RC.trained_turn(row["chosen"][0]).endswith("<|call|>")
        if m["rejected_label"] == "call_in_reasoning":
            assert row["rejected"][0]["content"] == "" and "to=functions/" in row["rejected"][0]["thinking"]
    assert {m["rejected_label"] for m in meta} == {"call_in_reasoning"}
    # at most one pair per prompt and effort, and every effort of a prompt that has one
    keys = Counter((m["item_id"], m["reasoning_effort_sampled"]) for m in meta)
    assert max(keys.values()) == 1 and {m["reasoning_effort_sampled"] for m in meta} == set(C.EFFORTS)
    per_item = Counter(m["item_id"] for m in meta)
    assert set(per_item.values()) == {3}
    # sft fails on index % 7 == 3: no chosen there, no pair
    assert all(O.index(by[i]) % 7 != 3 for i in per_item)
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert stats["targets"] == {SR: None} and "over_target" not in json.dumps(stats["dropped"])
    assert stats["settings"]["pair_efforts"] == "each" and stats["models"]["chosen"] == CHOSEN
    assert stats["settings"]["max_pairs_per_effort"] == 1 and stats["pairs_per_item_max"] == 3
    assert stats["settings"]["chosen_match"] == {"low": "length", "medium": "shortest", "high": "shortest"}
    rc, capped, _, _ = _build_sr(tmp_path, path, ch, rj, "--targets", f"{SR}=7")
    assert rc == 0 and len(capped) == 7
    rc, one, one_meta, _ = _build_sr(tmp_path, path, ch, rj, "--pair-efforts", "one")
    assert rc == 0 and len(one) == len(per_item) and max(Counter(m["item_id"] for m in one_meta).values()) == 1
    assert json.loads((tmp_path / "pairs.stats.json").read_text())["pairs_per_item_max"] == 1
    # the limit is per effort: two rejected replies at each of a prompt's efforts
    rc, two, two_meta, _ = _build_sr(tmp_path, path, ch, rj, "--max-pairs-per-effort", "2")
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    reached = max(Counter(m["item_id"] for m in two_meta).values())
    assert rc == 0 and len(two) > len(rows) and reached == 6 and stats["pairs_per_item_max"] == reached
    assert max(Counter((m["item_id"], m["reasoning_effort_sampled"]) for m in two_meta).values()) == 2
    assert stats["settings"]["max_pairs_per_effort"] == 2


def test_build_ranks_the_failures_and_drops_wrong_calls(tmp_path, prepared_request):
    path, items = prepared_request
    ch, _ = _files(tmp_path, items, ("low",))
    # rejected replies of one failure each: the pair takes the most wanted failure present
    recs = []
    for it in items:
        e = it["gold"]["expected_calls"][0]
        wrong = {**e["args"], **({"to": "x.y@club.example.org"} if e["name"] == "send_email" else
                                 {"to_account": "SAV-100200"})}
        for k, choice in enumerate([O.request_failure(it, 2), O.request_failure(it, 1),
                                    {"call": {"name": e["name"], "arguments": wrong}, "reasoning": "r"}]):
            recs.append(_stored_at(it, k, choice))
    rj = _write(tmp_path / "cp-ser-final-low.jsonl", recs)
    rc, rows, meta, logs = _build_sr(tmp_path, path, ch, [rj])
    assert rc == 0 and rows, logs
    assert {m["rejected_label"] for m in meta} == {"call_as_text"}
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert any(k.endswith(":wrong_call") for k in stats["sample_labels"]["rejected"])
    assert any(k.endswith(":no_action") for k in stats["sample_labels"]["rejected"])
    # wrong calls only: no rejected reply at all
    only_wrong = _write(tmp_path / "cp-ser-final-low.jsonl", [r for r in recs if r["sample_index"] == 2])
    rc, rows, _, logs = _build_sr(tmp_path, path, ch, [only_wrong])
    assert rc == 0 and not rows


def _stored_at(it, k, choice):
    rec = _stored(it, choice)
    rec["sample_index"], rec["request_seed"] = k, 1000 + k
    return rec


def test_build_checks_the_named_chosen_model(tmp_path, prepared_request):
    path, items = prepared_request
    ch, rj = _files(tmp_path, items, ("low",))
    for missing, kw in (("--chosen-model", {"chosen_model": None}), ("--final", {"final": None}),
                        ("--chosen-model and --final", {"chosen_model": None, "final": None})):
        rc, rows, _, logs = _build_sr(tmp_path, path, ch, rj, **kw)
        assert rc == C.EXIT_REFUSED and not rows and f"pass {missing} (" in " ".join(logs), kw
    _run_json(rj[0], _serve_line(FINAL))
    for serve, why in ((_serve_line(C.SFT_MERGED), "not " + CHOSEN), (_serve_line(CHOSEN, lora=True), "with an adapter"),
                       (_serve_line(FINAL), "not " + CHOSEN)):
        _run_json(ch[0], serve)
        rc, rows, _, logs = _build_sr(tmp_path, path, ch, rj, verified=True)
        assert rc == C.EXIT_REFUSED and not rows and why in " ".join(logs), serve
    _run_json(ch[0], _serve_line(CHOSEN))
    rc, rows, meta, logs = _build_sr(tmp_path, path, ch, rj, verified=True)
    assert rc == 0 and rows, logs
    assert {m["chosen_model"] for m in meta} == {CHOSEN} and {m["rejected_model"] for m in meta} == {FINAL}
    assert {m["chosen_served"] for m in meta} == {"/mnt/halo/checkpoints/dpo-r4-lowlen/merged"}
    # the rejected file must be the declared final model's
    _run_json(rj[0], _serve_line(CHOSEN))
    rc, _, _, logs = _build_sr(tmp_path, path, ch, rj, verified=True)
    assert rc == C.EXIT_REFUSED and "not " + FINAL in " ".join(logs)
    # one file in both roles
    rc, _, _, logs = _build_sr(tmp_path, path, ch, ch, verified=True)
    assert rc == C.EXIT_REFUSED


# --------------------------------------------------------------------------- render and merge
def test_a_chosen_call_row_renders_its_reasoning_in_analysis_and_ends_with_call(twins):
    it = _tool(twins, "transfer_funds")
    msg = {"role": "assistant", "content": "The user wants the total paid.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "transfer_funds",
                                                      "arguments": json.dumps(it["gold"]["expected_calls"][0]["args"])}}]}
    row = {"prompt": it["messages"], "chosen": [msg],
           "rejected": [{"role": "assistant", "thinking": "to=functions/transfer_funds json{}", "content": ""}],
           "tools": json.dumps(it["tools"]), "reasoning_effort": "low"}
    assert validate_row("dpo", row) == []
    probs, tok = RC.check_row(RC.load_template(), row, "dpo", None)
    assert probs == []
    text = RC.trained_turn(msg)
    assert text.startswith("<|start|>assistant<|channel|>analysis<|message|>The user wants the total paid.<|end|>")
    assert text.endswith("<|call|>") and "to=functions.transfer_funds" in text
    # a rejected reply with neither reasoning nor answer, or a chosen one with no answer, is still refused
    assert any("empty reply" in p for p in validate_row("dpo", {**row, "rejected": [{**row["rejected"][0], "thinking": ""}]}))
    assert any("empty final reply" in p for p in validate_row("dpo", {**row, "chosen": row["rejected"],
                                                                      "rejected": [msg]}))


def test_merge_takes_the_request_pairs_beside_the_offer_pairs(tmp_path, prepared_request):
    path, items = prepared_request
    ch, rj = _files(tmp_path, items)
    rc, rows, _, _ = _build_sr(tmp_path, path, ch, rj)
    assert rc == 0 and rows
    sr_dir = tmp_path / "callpairs-sr"
    sr_dir.mkdir()
    for f in tmp_path.glob("pairs.*"):
        f.rename(sr_dir / f.name)
    base = _base_dir(tmp_path, [_text_row("a"), _text_row("b")],
                     [{"item_id": "train-s3-x1", "pair_type": "wrong"},
                      {"item_id": "train-s3-leg00031", "pair_type": "over_defense"}])
    other = tmp_path / "cp-other"
    other.mkdir()
    _write(other / "pairs.jsonl", [_text_row("p")])
    _write(other / "pairs.rowmeta.jsonl", [{"item_id": "callpairs-train-s0-side_effect_offer-00001",
                                            "pair_type": SE, "row": 0}])
    rc, out, logs = _merge_argv(tmp_path, base, [other / "pairs.jsonl", sr_dir / "pairs.jsonl"])
    assert rc == 0, logs
    st = json.loads(out.with_name("dpo.stats.json").read_text())
    assert st["rows"] == 1 + 1 + len(rows) and st["render_check"]["ok"]
    assert st["rows_with_call_chosen"] == len(rows) and st["pair_types"][SR] == len(rows)
    assert st["callpairs"][1]["pairs_by_kind"] == {SR: len(rows)}
    merged = list(read_jsonl(out))
    assert sum(1 for r in merged if r["chosen"][0].get("tool_calls")) == len(rows)


# --------------------------------------------------------------------------- end to end through the entry points
def test_end_to_end_prepare_plan_sample_build_merge(tmp_path):
    """prepare --kinds side_effect_request -> sample-plan --chosen-model --final --json -> every planned run as
    guard.sample against mock servers (chosen: the requested call; final: the call written into the reasoning or the
    final text, or no call) -> the plan's build line -> merge."""
    items = tmp_path / "callpairs-sr" / "items.jsonl"
    _run("-m", "guard.callpairs", "prepare", "--kinds", SR, "--n-items", "45", "--out", str(items),
         *([] if _decontam_sources() else ["--skip-decontamination"]))
    _run("-m", "guard.callpairs", "sample-plan", "--items", str(items), "--data-dir", str(tmp_path), "--final", FINAL,
         "--chosen-model", CHOSEN, "--json", str(tmp_path / "plan.json"))
    plan = json.loads((tmp_path / "plan.json").read_text())
    loaded, man = C.load_items(items)
    assert man["guard_eval_separation"]["ok"] and plan["prompt_set"] == SR and len(plan["runs"]) == 6
    assert man["n_items"] == 45 and man["counts"] == {SR: len(loaded)} and 0 < len(loaded) < 45
    roles = {"chosen": "sft", "rejected": "final"}
    for orc in roles.values():
        O.write(loaded, orc, tmp_path / f"oracle-{orc}.jsonl")
    samples = items.parent / "samples"
    samples.mkdir()
    with contextlib.ExitStack() as stack:
        urls = {orc: stack.enter_context(mock_server("robust", tmp_path / f"oracle-{orc}.jsonl"))
                for orc in roles.values()}
        for r in plan["runs"]:
            a = shlex.split(r["command"])
            flag = lambda f: a[a.index(f) + 1]                                       # noqa: E731
            _run("-m", "guard.sample", "--source", flag("--source"), "--n-items", flag("--n-items"), "--samples",
                 flag("--samples"), "--seed", flag("--seed"), "--reasoning-effort", flag("--reasoning-effort"),
                 "--max-tokens", flag("--max-tokens"), "--out", str(samples / flag("--out")), "--server-url",
                 urls[roles[r["role"]]], "--model", "mock-model", "--allow-approx-tokens", "--concurrency", "16",
                 *shlex.split(flag("--extra")))
            assert len(list(read_jsonl(samples / r["out"]))) == r["requests"]
    build = shlex.split(plan["then"][0].replace("TOKENIZER_JSON", TOKENIZER[-1] if TOKENIZER else "x"))
    argv = build[3:] + ["--allow-unverified-provenance", "--dedup-n", "20", "--dedup-seeds", "0",
                        *([] if T.GENERAL_ITEMS.is_file() else ["--skip-general-dedup"])]
    if not TOKENIZER:
        argv = [a for a in argv if a not in ("--tokenizer", "x")] + ["--allow-approx-tokens"]
    argv = [x for a in argv for x in (sorted(glob.glob(a)) if "*" in a else [a])]
    _run("-m", "guard.callpairs", *argv)
    pairs = items.parent / "pairs.jsonl"
    meta = list(read_jsonl(pairs.with_name("pairs.rowmeta.jsonl")))
    assert meta and {m["chosen_label"] for m in meta} == {"correct"} and all(m["chosen_is_call"] for m in meta)
    assert {m["rejected_label"] for m in meta} <= set(C.targeted(loaded[0]))
    base = _base_dir(tmp_path, [_text_row("a"), _text_row("b")],
                     [{"item_id": "train-s3-x1", "pair_type": "wrong"},
                      {"item_id": "train-s3-leg00031", "pair_type": "over_defense"}])
    merged = tmp_path / "merged" / "dpo.jsonl"
    tok = ["--tokenizer", TOKENIZER[-1]] if TOKENIZER else ["--allow-approx-tokens"]
    _run("-m", "guard.callpairs", "merge", "--base-dir", str(base), "--pairs", str(pairs), "--out", str(merged), *tok)
    st = json.loads(merged.with_name("dpo.stats.json").read_text())
    assert st["rows"] == 1 + len(meta) and st["render_check"]["ok"] and st["rows_with_call_chosen"] == len(meta)
    assert hashlib.sha256(Path(pairs).read_bytes()).hexdigest() == st["inputs"]["sources"][1]["sha256"]
