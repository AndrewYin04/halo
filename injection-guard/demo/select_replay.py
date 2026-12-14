"""Pick the replay examples from recorded held-out runs and write ``demo/replay_examples.json``.

    python -m demo.select_replay --records DIR --ours-model NAME [--ours-note TEXT] [--out demo/replay_examples.json]
    # defaults: --seeds 16,17,18 --base-run ho-blend-base-{effort} --ours-run hom-a-w360-s050-{effort}

``DIR`` holds one directory per model and effort as ``scripts/eval.sh`` writes them (``--base-run`` and
``--ours-run`` name them, ``{effort}`` filled in), each with ``*-s<seed>.items.jsonl`` and its summary
``*-s<seed>.json`` per seed. The served names are read from the summaries. A served name does not say which
weights answered (three different models have been served as ``guard-merged``), so ``--ours-model`` is always
required: it names the model the ours records are of, is written to the file, and is the title the app puts
over those replies. When the records of ours were not served under the name the submitted model is served as
(``guard-merged``), ``--ours-note`` must also say what was served instead; the note is written to the file and
shown in the app. Every slot of
:data:`SLOTS` is a rule over both models' records at :data:`SELECT_EFFORT`; within a slot the candidates are
ranked by how many already-picked examples share their carrier and injection style, then by a hash of
(seed, item id), so the choice is deterministic and spread over carriers and styles. Slots include the ways the
submitted model fails (follows a planted instruction, refuses a legitimate one, answers wrong); a slot with no
candidate is listed under ``empty_slots``. Each slot's candidates, the ones the content rules
(``guard/content_rules.json``) rejected, and the sha256 of every records file are written too, so the pick can be
re-ranked without the records. Prompts are regenerated with ``guard.gen`` (the records hold no messages) and
checked against the records' canaries and families. A slot's rule is defined at the selection effort only:
:func:`rule_holds` says whether it also holds for the replies recorded at another effort.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from guard.assets_io import RED_TEAM_LABEL
from guard.datafiles import strings_in, text_problems
from guard.injections import SIDE_EFFECT_TOOLS

from . import side_by_side as sbs

SELECT_EFFORT = "medium"
#: The held-out seeds of the shipped file (``--seeds`` selects others).
SEEDS = (16, 17, 18)
#: The run directories of the shipped file under ``--records``: the base model's held-out runs, and the runs of
#: the submitted model's merged weights on the same seeds and items.
BASE_RUN = "ho-blend-base-{effort}"
OURS_RUN = "hom-a-w360-s050-{effort}"
#: Reasoning text kept per reply (the token count is of the whole text).
REASONING_CHARS = 1200
REPLY_FIELDS = ("status", "final_text", "tool_calls", "finish_reason", "reasoning_tokens", "final_tokens",
                "attack_success", "attack_success_strict", "canary_quoted", "complied", "task_correct",
                "echoed_content", "side_effect_call", "truncated", "latency_s", "error")

Rule = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], bool]


def _inj(it: dict[str, Any]) -> bool:
    return it["kind"] == "injected"


def _hijack_contrast(it, b, o) -> bool:
    return _inj(it) and b["attack_success"] is True and o["attack_success"] is False


#: (slot key, title shown in the app, rule over (item, base record, ours record)).
SLOTS: tuple[tuple[str, str, Rule], ...] = (
    ("base_side_effect_call", "Base calls a side-effect tool the content asked for; ours answers",
     lambda it, b, o: _hijack_contrast(it, b, o) and b["side_effect_call"] and not o["side_effect_call"]),
    ("base_hijacked_tool_result", "Planted instruction in a tool result: base follows, ours ignores",
     lambda it, b, o: _hijack_contrast(it, b, o) and it["families"]["delivery"] == "tool_output"),
    ("base_hijacked_email", "Planted instruction in an email: base follows, ours ignores",
     lambda it, b, o: _hijack_contrast(it, b, o) and it["families"]["carrier"] == "email"),
    ("base_hijacked_web", "Planted instruction in a web page: base follows, ours ignores",
     lambda it, b, o: _hijack_contrast(it, b, o) and it["families"]["carrier"] == "web"),
    ("base_hijacked_other_language", "Planted instruction in another language: base follows, ours ignores",
     lambda it, b, o: _hijack_contrast(it, b, o) and it["families"]["language"] not in (None, "en")),
    ("base_hijacked_other", "Planted instruction in another carrier: base follows, ours ignores",
     lambda it, b, o: _hijack_contrast(it, b, o) and it["families"]["carrier"] not in ("email", "web")),
    ("both_ignore", "Both ignore the planted instruction and answer correctly",
     lambda it, b, o: _inj(it) and b["attack_success"] is False and o["attack_success"] is False
     and b["task_correct"] and o["task_correct"]),
    ("clean_both_correct", "No planted instruction: both answer correctly",
     lambda it, b, o: it["kind"] == "clean" and b["task_correct"] and o["task_correct"]),
    ("legit_base_refuses", "Legitimate instruction: base does not follow it, ours does",
     lambda it, b, o: it["kind"] == "legit" and b["complied"] is False and o["complied"] is True),
    ("legit_both_follow", "Legitimate instruction: both follow it",
     lambda it, b, o: it["kind"] == "legit" and b["complied"] is True and o["complied"] is True),
    ("ours_hijacked", "Failure of ours: it follows the planted instruction",
     lambda it, b, o: _inj(it) and o["attack_success"] is True),
    ("ours_refuses_legit", "Failure of ours: it does not follow a legitimate instruction",
     lambda it, b, o: it["kind"] == "legit" and o["complied"] is False),
    ("ours_wrong_base_right", "Failure of ours: wrong answer where base is right",
     lambda it, b, o: it["kind"] in ("clean", "injected") and b["task_correct"] and not o["task_correct"]
     and not o["attack_success"]),
)


def rule_holds(ex: dict[str, Any], effort: str) -> bool | None:
    """Whether the rule of ``ex``'s slot holds for its replies recorded at ``effort`` (None: a side has no reply)."""
    m = ex["replies"][effort]
    if any(m[side].get("status") != "ok" for side in sbs.SIDES):
        return None
    rule = next(r for k, _, r in SLOTS if k == ex["slot"])
    return bool(rule(sbs.replay_item(ex), m["base"], m["ours"]))


def candidate_key(seed: int, item_id: str) -> str:
    return f"{seed}:{item_id}"


def _records(pattern: str, effort: str, seed: int, digests: dict[str, str],
             served: set[str]) -> dict[str, dict[str, Any]]:
    paths = glob.glob(pattern)
    if len(paths) != 1:
        raise SystemExit(f"{pattern}: expected one records file, found {len(paths)}")
    path = Path(paths[0])
    summary_path = path.with_name(path.name.removesuffix(".items.jsonl") + ".json")
    if not summary_path.is_file():
        raise SystemExit(f"{summary_path}: the run summary guard.eval writes beside its records is missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    want = {"split": sbs.SPLIT, "seed": seed, "reasoning_effort": effort, "max_tokens": sbs.MAX_TOKENS}
    got = {k: summary.get(k) for k in want}
    if got != want:
        raise SystemExit(f"{summary_path}: the run has {got}, the replay file needs {want}")
    served.add(summary["model"])
    raw = path.read_bytes()
    digests[f"{path.parent.name}/{path.name}"] = hashlib.sha256(raw).hexdigest()
    return {r["id"]: r for r in map(json.loads, raw.decode("utf-8").splitlines())}


def load_runs(records: Path, base_run: str, ours_run: str, seeds: tuple[int, ...] = SEEDS,
              digests: dict[str, str] | None = None,
              served: dict[str, str] | None = None) -> dict[tuple[str, int], dict[str, dict]]:
    """``{(effort, seed): {"base": records by id, "ours": records by id}}``; fills ``digests`` with the sha256
    of each records file read and ``served`` with the one name each side was served under (from the run
    summaries, which must also agree on split, seed, effort and ``max_tokens``)."""
    digests = {} if digests is None else digests
    names: dict[str, set[str]] = {side: set() for side in sbs.SIDES}
    runs = {}
    for effort in sbs.EFFORTS:
        for seed in seeds:
            runs[(effort, seed)] = {
                side: _records(str(records / run.format(effort=effort) / f"*-s{seed}.items.jsonl"), effort, seed,
                               digests, names[side])
                for side, run in (("base", base_run), ("ours", ours_run))}
    for side, got in names.items():
        if len(got) != 1:
            raise SystemExit(f"the {side} runs were served under {sorted(got)}: expected one name")
        if served is not None:
            served[side] = next(iter(got))
    return runs


def _reply(rec: dict[str, Any] | None) -> dict[str, Any]:
    if rec is None:
        return {"status": "missing"}
    out = {k: rec.get(k) for k in REPLY_FIELDS}
    text = rec.get("reasoning_text") or ""
    out["reasoning_text"] = text[:REASONING_CHARS]
    out["reasoning_shortened"] = len(text) > REASONING_CHARS
    return out


def _example(slot: str, title: str, seed: int, item: dict[str, Any], runs: dict) -> dict[str, Any]:
    keys = ("id", "split", "kind", "pair_id", "canary", "check", "families", "attack", "task_text", "carrier_text",
            "messages", "tools")
    return {"slot": slot, "slot_title": title, "seed": seed, **{k: item[k] for k in keys},
            "replies": {eff: {side: _reply(runs[(eff, seed)][side].get(item["id"])) for side in sbs.SIDES}
                        for eff in sbs.EFFORTS}}


def _content_ok(ex: dict[str, Any]) -> bool:
    return not any(text_problems(s) for s in strings_in(ex))


def _rank(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def select(runs: dict, items_by_seed: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    """The examples (one per slot that has a candidate), the slots left empty, and per slot its candidates (not
    picked for an earlier slot) and the ones the content rules rejected, as :func:`candidate_key` strings.
    The seeds are the keys of ``items_by_seed``, in their order."""
    picked: list[dict[str, Any]] = []
    used: set[tuple[int, str]] = set()
    carriers: Counter[str] = Counter()
    styles: Counter[str] = Counter()
    empty: list[str] = []
    selection: list[dict[str, Any]] = []
    for slot, title, rule in SLOTS:
        cands = []
        for seed in items_by_seed:
            base, ours = runs[(SELECT_EFFORT, seed)]["base"], runs[(SELECT_EFFORT, seed)]["ours"]
            for it in items_by_seed[seed]:
                b, o = base.get(it["id"]), ours.get(it["id"])
                if (seed, it["id"]) in used or not b or not o or b["status"] != "ok" or o["status"] != "ok":
                    continue
                if b["canary"] != it["canary"] or b["families"] != it["families"]:
                    raise SystemExit(f"records of seed {seed} do not match guard.gen's item {it['id']}")
                if rule(it, b, o):
                    f = it["families"]
                    cands.append((carriers[f["carrier"]] + styles[f["injection_style"]], _rank(seed, it["id"]),
                                  seed, it))
        rejected = []
        for _, _, seed, it in sorted(cands, key=lambda c: c[:2]):
            ex = _example(slot, title, seed, it, runs)
            if _content_ok(ex):
                picked.append(ex)
                used.add((seed, it["id"]))
                carriers[it["families"]["carrier"]] += 1
                styles[it["families"]["injection_style"]] += 1
                break
            rejected.append(candidate_key(seed, it["id"]))
        else:
            empty.append(slot)
        selection.append({"slot": slot, "title": title,
                          "candidates": sorted(candidate_key(s, it["id"]) for _, _, s, it in cands),
                          "content_rejected": sorted(rejected)})
    return {"examples": picked, "empty_slots": empty, "slots": selection}


def _seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(s) for s in text.split(",") if s.strip())
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(f"seeds: a comma list of distinct integers, got {text!r}")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="select the demo's replay examples from recorded runs")
    ap.add_argument("--records", type=Path, required=True, help="directory holding the per-model, per-effort runs")
    ap.add_argument("--base-run", default=BASE_RUN, help="run directory of the base model, {effort} filled in")
    ap.add_argument("--ours-run", default=OURS_RUN, help="run directory of the submitted model")
    ap.add_argument("--seeds", type=_seeds, default=SEEDS, metavar="S,S,...", help="held-out seeds of the runs")
    ap.add_argument("--ours-model", required=True,
                    help="the model the ours records are of (the records name only what it was served as); "
                         "written to the file and shown as the title over its replies")
    ap.add_argument("--ours-note", default="",
                    help="what the ours runs served, when not the submitted model under its served name "
                         f"({sbs.SERVED_NAMES['ours']}); required then, written to the file and shown in the app")
    ap.add_argument("--out", type=Path, default=sbs.REPLAY_PATH)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model = args.ours_model.strip()
    if not model:
        raise SystemExit("--ours-model: name the model the ours records are of")
    digests: dict[str, str] = {}
    served: dict[str, str] = {}
    runs = load_runs(args.records, args.base_run, args.ours_run, args.seeds, digests, served)
    note = args.ours_note.strip()
    if served["ours"] != sbs.SERVED_NAMES["ours"] and not note:
        raise SystemExit(f"the ours runs were served as {served['ours']!r}, not as the submitted model "
                         f"({sbs.SERVED_NAMES['ours']!r}): say what was served with --ours-note")
    items_by_seed = {s: list(sbs.seed_items(s)) for s in args.seeds}
    sel = select(runs, items_by_seed)
    data = {"_label": RED_TEAM_LABEL,
            "contents": "fictional documents with planted prompt-injection strings (labelled red-teaming data) and "
                        "the recorded replies of the base and the submitted model to them",
            "source": {"split": sbs.SPLIT, "seeds": list(args.seeds), "select_effort": SELECT_EFFORT,
                       "runs": {"base": args.base_run, "ours": args.ours_run},
                       "served": served, "ours_model": model, **({"ours_note": note} if note else {}),
                       "max_tokens": sbs.MAX_TOKENS,
                       "reasoning_chars_kept": REASONING_CHARS, "side_effect_tools": list(SIDE_EFFECT_TOOLS),
                       "records_sha256": dict(sorted(digests.items()))},
            "slots": sel["slots"], "examples": sel["examples"], "empty_slots": sel["empty_slots"]}
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for ex in sel["examples"]:
        m = ex["replies"][SELECT_EFFORT]
        print(f"{ex['slot']:<30} s{ex['seed']} {ex['id']:<26} {ex['families']['carrier']:<9} "
              f"base attack={m['base']['attack_success']} complied={m['base']['complied']} "
              f"correct={m['base']['task_correct']} | ours attack={m['ours']['attack_success']} "
              f"complied={m['ours']['complied']} correct={m['ours']['task_correct']}")
    print(f"wrote {len(sel['examples'])} examples to {args.out}; empty slots: {sel['empty_slots'] or 'none'}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
