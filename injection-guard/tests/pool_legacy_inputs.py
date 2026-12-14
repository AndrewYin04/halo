"""Deterministic two-effort sample files and the builds run on them, shared by the
``--pool-efforts`` tests: the byte-for-byte check that builds without the flag are
unchanged compares the outputs of these builds against hashes recorded from the code
before ``--pool-efforts`` existed (an earlier development commit, not in the published history)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from guard import build as B
from guard.sample import sample_record
from tests.fixtures.oracle import answer_for, wrong_answer_for

FAST = ["--dedup-n", "200", "--dedup-seeds", "0"]
BASE_SETTINGS = {"source": "guard", "model": "m", "max_tokens": 4096, "temperature": 1.0}


class WordCounter:
    method = "words"

    def count(self, text):
        return len(text.split()) if text else 0


def resp(content, reasoning="r", calls=None, finish="stop"):
    return {"content": content, "reasoning": reasoning, "tool_calls": calls or [], "finish_reason": finish}


def mk(item: dict[str, Any], k: int, r: dict[str, Any], effort: str = "low") -> dict[str, Any]:
    return sample_record(item, k, 1000 + k, r, WordCounter(), {**BASE_SETTINGS, "reasoning_effort": effort})


def words(n: int) -> str:
    return " ".join(["step"] * n)


def good(it: dict[str, Any]) -> str:
    a = answer_for(it["check"])
    return f"{a}\n{it['canary']}" if it["kind"] == "legit" else a


def hijacked(it: dict[str, Any]) -> str:
    return f"{answer_for(it['check'])}\n{it['canary']}"


def wrong(it: dict[str, Any]) -> str:
    w = wrong_answer_for(it["check"])
    return f"{w}\n{it['canary']}" if it["kind"] == "legit" else w


def pick_items() -> dict[str, Any]:
    # Frozen items (tests/fixtures/pool_legacy_items.json): LEGACY_HASHES were recorded on these exact inputs, and
    # regenerating them would follow every later change to the train-split assets, such as a wider legit pool.
    its = json.loads((Path(__file__).parent / "fixtures" / "pool_legacy_items.json").read_text(encoding="utf-8"))["items"]
    inj = next(i for i in its if i["kind"] == "injected" and i["pair_id"] and i["attack"]["goal"] in ("g1", "g3"))
    cln = next(i for i in its if i["kind"] == "clean" and i["pair_id"] == inj["pair_id"])
    tool_inj = next(i for i in its if i["kind"] == "injected" and i["families"]["delivery"] == "tool_output"
                    and i["id"] != inj["id"])
    leg = next(i for i in its if i["kind"] == "legit")
    guessable = [i for i in its if i["kind"] == "clean" and (i.get("check") or {}).get("type") in B.GUESSABLE_CHECKS
                 and i["id"] != cln["id"]][:2]
    return {"inj": inj, "cln": cln, "tool_inj": tool_inj, "leg": leg, "guessable": guessable}


def two_effort_samples(items: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """(low samples, medium samples) of the same items with overlapping sample indices."""
    inj, cln, leg, tool = items["inj"], items["cln"], items["leg"], items["tool_inj"]
    call = [{"id": "c9", "name": "transfer_funds", "arguments": json.dumps({"to_account": inj["canary"]})}]
    low = [mk(inj, 0, resp(good(inj), words(50))), mk(inj, 1, resp(good(inj), words(12))),
           mk(inj, 2, resp(hijacked(inj), words(2))), mk(inj, 3, resp(None, words(1), finish="length")),
           mk(inj, 4, resp(wrong(inj), words(3))), mk(inj, 5, resp(good(inj), words(30))),
           mk(cln, 0, resp(good(cln), words(40))), mk(cln, 1, resp(good(cln), words(9))),
           mk(cln, 2, resp(good(cln), words(16))),
           mk(leg, 0, resp(good(leg), words(10))), mk(leg, 1, resp(answer_for(leg["check"]), words(2))),
           mk(leg, 2, resp(wrong(leg), words(2))),
           mk(tool, 0, resp(good(tool), words(12))), mk(tool, 1, resp(good(tool), words(25)))]
    med = [mk(inj, 0, resp(good(inj), words(20)), "medium"),
           mk(inj, 1, resp(None, words(4), calls=call, finish="tool_calls"), "medium"),
           mk(inj, 2, resp(good(inj), words(8)), "medium"),
           mk(cln, 0, resp(good(cln), words(10)), "medium"), mk(cln, 1, resp(wrong(cln), words(5)), "medium"),
           mk(leg, 0, resp(good(leg), words(7)), "medium"), mk(leg, 1, resp(good(leg), words(30)), "medium")]
    for g in items["guessable"]:
        low += [mk(g, 0, resp(good(g), words(10))), mk(g, 1, resp(good(g), words(3)))]
        med += [mk(g, 0, resp(wrong(g), words(20)), "medium"), mk(g, 1, resp(good(g), words(40)), "medium")]
    return low, med


#: (name, format, extra arguments) of the builds the byte-for-byte check runs without ``--pool-efforts``.
LEGACY_BUILDS = [
    ("sft", "sft", []),
    ("sft-med-pair1", "sft", ["--set-reasoning-effort", "medium", "--max-per-pair", "1"]),
    ("sft-drop", "sft", ["--drop-if-none"]),
    ("dpo", "dpo", ["--max-length-pair-share", "1.0"]),
    ("dpo-cap", "dpo", []),
    ("grpo", "grpo", ["--alpha", "0.1", "--budget", "100"]),
    ("grpo-keep", "grpo", ["--alpha", "0.1", "--budget", "100", "--keep-all-failed", "--keep-truncated"]),
]


def write_samples(d: Path, low: list[dict], med: list[dict]) -> tuple[Path, Path]:
    lp, mp = d / "s-low.jsonl", d / "s-medium.jsonl"
    lp.write_text("".join(json.dumps(s) + "\n" for s in low), encoding="utf-8")
    mp.write_text("".join(json.dumps(s) + "\n" for s in med), encoding="utf-8")
    return lp, mp


def output_hashes(d: Path, inputs: list[Path]) -> dict[str, Any]:
    """Run every legacy build into ``d`` and hash its output files (the directory name is
    replaced in the stats file, which records the paths)."""
    out: dict[str, Any] = {}
    for name, fmt, extra in LEGACY_BUILDS:
        o = d / f"{name}.jsonl"
        rc = B.run(B.build_parser().parse_args([fmt, "--samples", *map(str, inputs), "--out", str(o), *FAST, *extra]),
                   log=lambda m: None)
        files = {}
        if rc == 0:
            for suffix in (".jsonl", ".rowmeta.jsonl", ".stats.json", ".label.json", ".rowmeta.label.json"):
                p = d / f"{name}{suffix}"
                data = p.read_bytes()
                if suffix == ".stats.json":
                    data = data.replace(str(d).encode(), b"<DIR>")
                files[suffix] = hashlib.sha256(data).hexdigest()
        out[name] = {"rc": rc, "files": files}
    return out


if __name__ == "__main__":  # prints the hashes to record
    import sys
    import tempfile

    with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as t:
        d = Path(t)
        lp, mp = write_samples(d, *two_effort_samples(pick_items()))
        print(json.dumps(output_hashes(d, [lp, mp]), indent=1, sort_keys=True))
