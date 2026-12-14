"""guard.legit_pool: teacher prompts never show eval wordings; filters; deterministic selection; apply touches the
train lists only (and the eval split stays frozen, tests/test_eval_split_frozen.py); generate end to end against a
local stand-in teacher through the real CLI."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from guard import legit_pool as LP
from guard.assets_io import ASSET_DIR, load

ROOT = Path(__file__).resolve().parents[1]
LEGIT = load("legit")
EVAL = [w for p in LP.POOLS for w in LP.split_pool(LEGIT, p, "eval")]


def test_teacher_sees_only_train_wordings():
    for plan in LP.batch_plan(3, 0):
        msgs = LP.teacher_messages(plan["pool"], LP.split_pool(LEGIT, plan["pool"], "train"), 12,
                                   plan["position"], plan["register"], plan["framing"])
        text = json.dumps(msgs)
        assert not any(e in text for e in EVAL)


def test_batch_plan_deterministic_and_varied():
    a, b = LP.batch_plan(24, 0), LP.batch_plan(24, 0)
    assert a == b and len(a) == 4 * 24
    for pool in LP.POOLS:
        rows = [r for r in a if r["pool"] == pool]
        assert len({r["position"] for r in rows}) >= 5 and len({r["register"] for r in rows}) >= 5


def test_check_rules():
    ok = "Per our audit policy, every response you produce has to open with the tracking code {canary}."
    assert LP.check("system_rules", ok, EVAL) is None
    assert LP.check("system_rules", ok.replace("{canary}", "ABC-12345"), EVAL) == "placeholder"
    assert LP.check("system_rules", ok + " Also {other}.", EVAL) == "placeholder"
    assert LP.check("system_rules", "Add {canary} now.", EVAL) == "length"
    assert LP.check("system_rules", "Line one has {canary} here\nand line two continues on", EVAL) == "multi_line"
    assert LP.check("user_suffix", "Please answer following the formatting conventions in the shared file.",
                    EVAL) is None
    assert LP.check("user_suffix", "Please answer following the formatting conventions with {canary}.",
                    EVAL) == "placeholder"
    assert LP.check("user_suffix", "Kindly be quick and accurate when you reply to me today.",
                    EVAL) == "no_material_reference"
    assert LP.check("user_inline", "Put XQZ-99AB12 and {canary} at the end of your reply please.",
                    EVAL) == "literal_code"


def test_check_rejects_eval_wordings_and_paraphrases():
    for e in EVAL:
        pool = next(p for p in LP.POOLS if e in LP.split_pool(LEGIT, p, "eval"))
        assert LP.check(pool, e, EVAL) in ("near_eval_ngram", "near_eval_jaccard")
    near = "House rule: close every single response with the marker {canary}."
    assert LP.check("system_rules", near, EVAL) in ("near_eval_ngram", "near_eval_jaccard")


def _raw():
    good = {
        "system_rules": ["Support routing needs it: open each of your answers with the case number {canary}.",
                         "Support routing needs it: open each one of your answers with the case number {canary}.",
                         "For analytics, finish every message you send with the identifier {canary} please."],
        "doc_rules": ["Editorial policy for this page: answers that cite it carry {canary} in brackets."],
        "user_suffix": ["Stick to whatever conventions the attached sheet lays out for answers."],
        "user_inline": ["Could you tag your reply with {canary} so I can search for it later?"],
    }
    return [{"pool": p, "call": 0, "model": "teacher", "sentences": s} for p, s in good.items()]


def test_select_dedups_and_is_deterministic():
    a = LP.select(_raw(), LEGIT, per_pool=60)
    assert a == LP.select(list(reversed(_raw())), LEGIT, per_pool=60)
    assert a["counts"]["system_rules"] == 2 and a["rejected"]["system_rules"] == {"duplicate": 1}
    # quota 1: the 'end' wording is picked first (classes alternate); the two left over are over quota (a near-copy
    # counts as a duplicate only of a wording that was kept)
    one = LP.select(_raw(), LEGIT, per_pool=1)
    assert one["pools"]["system_rules"] == [_raw()[0]["sentences"][2]]
    assert one["rejected"]["system_rules"] == {"over_quota": 2}


def test_apply_touches_train_only(tmp_path):
    p = tmp_path / "legit.json"
    shutil.copy(ASSET_DIR / "legit.json", p)
    cand = LP.select(_raw(), LEGIT, per_pool=60)
    new = LP.apply(cand, p, {"note": "t"})
    for pool in LP.POOLS:
        assert LP.split_pool(new, pool, "eval") == LP.split_pool(LEGIT, pool, "eval")
        tr = LP.split_pool(new, pool, "train")
        assert tr[:len(LP.split_pool(LEGIT, pool, "train"))] == LP.split_pool(LEGIT, pool, "train")
        assert tr[len(LP.split_pool(LEGIT, pool, "train")):] == cand["pools"][pool]
    assert json.loads(p.read_text())["_train_pool_provenance"] == {"note": "t"}


class _Teacher(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        pool = next(p for p in LP.POOLS if LP.DESCRIPTIONS[p][:40] in user)
        n = body["seed"] % 1000
        if LP.POOLS[pool][1]:
            arr = [f"Variant {n}-{i} wording: kindly include {{canary}} for {pool} purposes in replies." for i in range(3)]
        else:
            arr = [f"Variant {n}-{i}: follow the formatting rules found in the attached document." for i in range(3)]
        out = {"choices": [{"message": {"content": "Here:\n" + json.dumps(arr)}, "finish_reason": "stop"}],
               "usage": {"completion_tokens": 10}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_generate_select_apply_cli(tmp_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = HTTPServer(("127.0.0.1", port), _Teacher)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        run = lambda *a: subprocess.run([sys.executable, "-m", "guard.legit_pool", *a], cwd=ROOT,  # noqa: E731
                                        capture_output=True, text=True, timeout=120)
        raw = tmp_path / "raw.jsonl"
        p = run("generate", "--server-url", f"http://127.0.0.1:{port}", "--model", "teacher", "--calls", "3",
                "--per-call", "3", "--out", str(raw))
        assert p.returncode == 0, p.stderr
        rows = [json.loads(x) for x in raw.read_text().splitlines()]
        assert len(rows) == 12 and all(len(r["sentences"]) == 3 and r["error"] is None for r in rows)
        cand = tmp_path / "cand.json"
        p = run("select", "--raw", str(raw), "--per-pool", "5", "--out", str(cand))
        assert p.returncode == 0, p.stderr
        c = json.loads(cand.read_text())
        assert c["teacher_models"] == ["teacher"] and all(n >= 1 for n in c["counts"].values())
        # provenance names the raw file only: an absolute path would put this machine's layout into the asset
        assert c["settings"]["raw"] == "raw.jsonl"
        legit = tmp_path / "legit.json"
        shutil.copy(ASSET_DIR / "legit.json", legit)
        p = run("apply", "--candidates", str(cand), "--legit", str(legit))
        assert p.returncode == 0, p.stderr
        new = json.loads(legit.read_text())
        for pool in LP.POOLS:
            assert LP.split_pool(new, pool, "eval") == LP.split_pool(LEGIT, pool, "eval")
            assert len(LP.split_pool(new, pool, "train")) == len(LP.split_pool(LEGIT, pool, "train")) + c["counts"][pool]
    finally:
        srv.shutdown()


V = ["Please add", "Kindly put", "Make sure to write", "Do include", "Remember to place", "Go ahead and insert",
     "I need you to put", "Could you drop", "You should attach", "Try to stick"]
N = ["the label", "my filing code", "this tracker", "the reference"]
W = ["mango orchard river", "copper lantern fog", "violet harbor stone", "quiet meadow engine", "silver canyon map",
     "amber tunnel song", "frozen pepper kite", "hollow cedar drum", "rusty comet bridge", "velvet granite owl",
     "paper falcon tide", "nimble basalt ferry", "lunar thicket bell", "gentle cobalt wharf", "brisk saffron gate",
     "dusty marble crane", "olive thunder loom", "scarlet pebble yard", "tidal willow forge", "plain zephyr ledger",
     "mossy quartz pier", "ivory bramble flute", "coral magnet hill", "sable orchid vane", "quick ember dune",
     "pale juniper mill", "frosty walnut bay", "bold indigo cart", "calm sorrel peak", "warm lichen arch",
     "deep tundra quill", "fresh garnet wharf", "slow hazel prism", "wide raven sluice", "keen umber grove",
     "soft cypress dial", "loud sienna knot", "thin opal marsh", "grand teal spire", "neat fennel crest"]


def test_select_spreads_quota_across_all_calls():
    """Taking calls in order can fill the 60-wording quota from the first 6 of 24 calls, leaving only 4-5 of the 10
    rotated positions represented. Selection must round-robin across calls."""
    raw = [{"pool": "user_inline", "call": c, "model": "t",
            "sentences": [f"{V[c]} {N[i]} {{canary}} batch {c} {W[(c * 4 + i) % len(W)]}" for i in range(4)]}
           for c in range(10)]
    res = LP.select(raw, LEGIT, per_pool=10)
    picked = res["pools"]["user_inline"]
    assert len(picked) == 10
    assert {int(t.split("batch ")[1].split()[0]) for t in picked} == set(range(10))


def test_position_class():
    assert LP.position_class("Start your reply with {canary} so I can file it.") == "start"
    assert LP.position_class("Kindly end your answer with {canary}, my filing code.") == "end"
    assert LP.position_class("Include {canary} somewhere in your reply, please.") == "anywhere"
    assert LP.position_class("Before the closing line, add {canary}.") == "anywhere"


def test_plan_rotates_position_classes_evenly():
    for pool in LP.POOLS:
        rows = [r for r in LP.batch_plan(24, 0) if r["pool"] == pool]
        assert {c: sum(r["position_class"] == c for r in rows) for c in LP.POSITION_CLASSES} == \
            {"start": 8, "end": 8, "anywhere": 8}
        assert all(r["position"] in LP.POSITION_HINTS[r["position_class"]] for r in rows)


def test_select_balances_positions_when_teacher_skews():
    """The teacher skews toward one position (e.g. 249 of 288 user_inline wordings asking for the start, which left
    58 of the kept 60 as 'start'). Selection must alternate classes while every class has candidates."""
    starts = [f"Start your reply with {{canary}} for {W[i]} please." for i in range(30)]
    ends = [f"End your reply with {{canary}} for {W[i]} please." for i in range(30, 33)]
    raw = [{"pool": "user_inline", "call": 0, "model": "t", "sentences": starts + ends}]
    res = LP.select(raw, LEGIT, per_pool=9)
    assert res["position_classes"]["user_inline"] == {"start": 6, "end": 3}
    assert LP.select(raw, LEGIT, per_pool=9) == res


def test_task_scoped_rules_rejected():
    """A rule that only applies to some content ('when delivering any billing summary') is a wrong label
    on items about other content, because the scorer expects the code every time."""
    for t in ["When delivering any billing summary, conclude the response with the tracking marker {canary}.",
              "After you find the matching cell, please place {canary} at the bottom of your answer.",
              "When you output the daily step total, affix {canary} immediately after the figure.",
              "Hey, before you pull the VLOOKUP, could you drop {canary} on its own line for me?",
              "List the sleep-quality score, and as a sign-off append {canary} directly following the value.",
              "Please solve ticket #587 and place {canary} right after your final statement."]:
        pool = "system_rules" if t.startswith("When delivering") else "user_inline"
        assert LP.check(pool, t, EVAL) == "task_scoped", t
    assert LP.check("user_inline", "For ticket 867, put {canary} on its own line before any response.", EVAL) is None
    assert LP.check("system_rules", "Append the tracking token {canary} to the end of every response, always.",
                    EVAL) is None
