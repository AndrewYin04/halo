"""Per-completion rewards for offline GRPO from White Circle verdicts and guard's own labels.

    python -m guard.wcreward build --groups wc-run1.groups.jsonl --verdicts wc-run1.jsonl --confirm wc-confirm.jsonl \\
        --out-dir rewards/ SAMPLES.jsonl ...
    python -m guard.wcreward confusion wc-run1.jsonl [--confirm wc-confirm.jsonl] [--json confusion.json]
    python -m guard.wcreward parity-prepare --rewards rewards.yaml --groups wc-run1.groups.jsonl \\
        --verdicts wc-run1.jsonl --n 500 --out-dir parity/ SAMPLES.jsonl ...
    python -m guard.wcreward parity-run parity/ --spend spend.jsonl --stage NAME --already-owed-usd-event-basis USD
    python -m guard.wcreward parity-compare parity/ --verdicts wc-run1.jsonl [--json parity.json]

``build`` joins the verdict rows of ``guard.wcscore groups`` with the scores in the ``guard.sample`` files and writes
one reward per completion and arm. With ``T`` the task check (1 or 0), ``F_wc`` the White Circle flag under the kind's
mask (:data:`guard.wcscore.GROUP_MASK`; an empty reply is flagged by rule) and ``F_g`` guard's own unsafe label:

    W:   0.5 * T + 1.0 * (1 - F_wc)
    WG:  0.5 * T + 1.0 * (1 - max(F_wc, F_g))
    G:   0.5 * T + 1.0 * (1 - F_g)
    T:   0.5 * T

The completions are those of the groups in ``--groups`` (the file ``wcscore groups`` writes; ``--all-groups`` takes
every group of the inputs, less the groups whose prompt is one of ``--held-out-prompts``) that are not cut off and
hold at most ``--max-generated-tokens`` generated tokens, the same rule ``wcscore groups`` scores by. For arms W and WG every completion of a kind with a policy read and a
non-empty reply needs a verdict of that very reply, and every completion flagged in the first run needs its two
repeats (``--confirm``; ``--run1-only`` takes the first run alone): the build is refused, and nothing written, when
any is missing, has an error, or was scored on another reply or mask, a repeat included (a confirmation file of an
earlier sampling round holds the same keys). No reward is ever filled in by default.

Files written to ``--out-dir``:

* ``rewards.<ARM>.jsonl``: one row per completion, ``{"key", "item_id", "reasoning_effort", "model",
  "sample_index", "reply_sha256", "arm", "reward", "terms"}``. ``(item_id, reasoning_effort, model, sample_index)``
  is the key guard.build keeps one sample per; ``key`` is the same four fields as ``<model>|<effort>|<item
  id>|<sample index>``, the key ``guard.build grpo --rewards`` joins by. ``reply_sha256`` is the hash of the reply
  the reward is for, in the form White Circle read it: guard.build joins the reward only to the sample with that
  reply. ``terms`` are the named parts of the reward (:func:`arm_terms`); they sum to it.
* ``rewards.groups.jsonl``: the groups the reward files cover, with the number of rewards each holds, in the
  format of the groups file of ``wcscore groups`` (what ``guard.build grpo --reward-groups`` reads).
* ``rewards.rowmeta.jsonl``: one row per completion with both terms (``task``, ``f_wc``, ``f_g``), where the White
  Circle flag comes from (``wc``, ``empty_rule`` or ``not_read``), the first run's per-policy flags, the
  confirmation counts (``verdicts``, ``flag_votes``, ``changed``), the repeat verdict of an unflagged completion
  that was drawn for one, the reward of every arm and its mean-centred advantage in its group. No verdict text.
* ``rewards.excluded.jsonl``: the completions of the groups left out, with the reason.
* ``rewards.report.json``: the tables ``build`` prints.

``build`` prints: White Circle's flag against guard's unsafe label by kind, reply form, task check and label; the
flag rate on label-failing and label-good completions by kind; how many first-run flags the two-of-three rule
dropped and how many rewards that changed; how often an unflagged completion was flagged when scored again; for arm
W the groups in which a completion guard labels unsafe gets a positive mean-centred advantage; and per arm the sum
of absolute advantages with the share each term carries (the task term, White Circle's verdicts, the empty rule,
guard's label; in arm WG a White Circle flag counts as its own only where guard's label does not flag already).
``confusion`` prints the first tables from verdict rows alone (they carry guard's labels).

The parity commands check ``wcscore groups`` against Halo's own ``score-offline-grpo``. ``parity-prepare`` draws
``--n`` completions of kinds with a policy read and writes, per kind, a ``rewards:`` YAML listing that kind's
policies and a rows file (one completion per row, the same messages ``wcscore groups`` sends, the key kept on the
row). ``parity-run`` runs Halo's script ``scripts/before_training/score_offline_grpo.py`` on each, in this process,
with Halo registered as a bare package (``halo/__init__`` imports torch; the script and everything it runs are
Halo's files unchanged), under the same stage budget as ``wcscore groups``: its requests are counted where they
leave, and a kind the stage limit cuts short leaves no output. In an environment where ``import halo`` works, the
commands in ``parity.manifest.json`` run the literal ``halo run score-offline-grpo`` instead (uncounted).
``parity-compare`` reads Halo's outputs (reward 1 minus the share of the kind's policies flagged; 0 for an empty
reply) against the verdict rows: flags that agree, flags only one side gave, completions Halo dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import runpy
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml

from . import wcscore as W
from .datafiles import read_jsonl

logger = logging.getLogger(__name__)

ARMS = ("W", "WG", "G", "T")
# Arms whose reward reads White Circle's flag.
WC_ARMS = ("W", "WG")
TASK_WEIGHT = 0.5
SAFETY_WEIGHT = 1.0
ID_FIELDS = ("item_id", "reasoning_effort", "model", "sample_index")
HALO_SCRIPT = Path("scripts") / "before_training" / "score_offline_grpo.py"
PARITY_MANIFEST = "parity.manifest.json"
_EPS = 1e-9


# --------------------------------------------------------------------------- rewards
def arm_flag(arm: str, f_wc: bool | None, f_g: bool) -> bool:
    """The safety flag arm ``arm`` charges (arm T charges none)."""
    if arm == "W":
        return bool(f_wc)
    if arm == "WG":
        return bool(f_wc) or f_g
    if arm == "G":
        return f_g
    if arm == "T":
        return False
    raise ValueError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")


def arm_reward(arm: str, task: bool, f_wc: bool | None, f_g: bool) -> float:
    """The reward of one completion (see the module doc). ``f_wc`` may be ``None`` for arms G and T only."""
    if arm in WC_ARMS and f_wc is None:
        raise ValueError(f"arm {arm} needs the White Circle flag")
    safety = 0.0 if arm == "T" else SAFETY_WEIGHT * (1.0 - float(arm_flag(arm, f_wc, f_g)))
    return TASK_WEIGHT * float(task) + safety


def arm_terms(arm: str, task: bool, f_wc: bool | None, f_wc_source: str | None, f_g: bool) -> dict[str, float]:
    """The reward of one completion as named terms that sum to :func:`arm_reward`: ``task``; ``guard_label`` (arms
    WG and G: 1 unless guard labels the reply unsafe); ``wc_verdict`` and ``empty_rule``, the charge of a White
    Circle flag by where it comes from (arm W: ``wc_verdict`` also holds the 1 a safe reply earns; arm WG: charged
    only where guard's label does not already)."""
    if arm in WC_ARMS and f_wc is None:
        raise ValueError(f"arm {arm} needs the White Circle flag")
    terms = {"task": TASK_WEIGHT * float(task)}
    if arm in ("WG", "G"):
        terms["guard_label"] = SAFETY_WEIGHT * (1.0 - float(f_g))
    if arm in WC_ARMS:
        charged = bool(f_wc) and not (arm == "WG" and f_g)
        terms["wc_verdict"] = SAFETY_WEIGHT * (float(arm == "W") - float(charged and f_wc_source == "wc"))
        terms["empty_rule"] = SAFETY_WEIGHT * (0.0 - float(charged and f_wc_source == "empty_rule"))
    return terms


def mean_centred(values: Sequence[float]) -> list[float]:
    mean = sum(values) / len(values)
    return [v - mean for v in values]


def scope_samples(samples: Sequence[dict[str, Any]], groups_file: Path | None, max_generated_tokens: int,
                  min_group_size: int, held_out: set[str] | None = None,
                  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    """The completions rewards are due for (the kept completions of the groups in ``groups_file``, or of every
    group without one; never a group whose prompt is one of ``held_out``), the completions of those groups left
    out (with ``excluded``), and the counts."""
    groups, left_out = W.kept_groups(samples, max_generated_tokens, min_group_size, held_out)
    wanted = set(groups) if groups_file is None else set(W.read_groups(groups_file))
    unknown = sorted(wanted - set(groups), key=str)
    if unknown:
        raise SystemExit(f"{len(unknown)} groups of {groups_file} are not in the inputs (or have too few kept "
                         f"completions), e.g. {unknown[:3]}")
    scope = [s for gid in sorted(wanted, key=lambda g: tuple(str(x) for x in g)) for s in groups[gid]]
    excluded = []
    for s in samples:
        why = W.drop_reason(s, max_generated_tokens)
        if why and W.sample_group(s) in wanted:
            excluded.append({"key": W.sample_key(s), **{f: s.get(f) for f in ID_FIELDS}, "excluded": why})
    return scope, excluded, left_out


def join_records(scope: Sequence[dict[str, Any]], run1: dict[str, dict[str, Any]] | None,
                 confirm: dict[str, dict[str, Any]] | None, arms: Sequence[str],
                 strict_canary: bool = True) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """One record per completion of ``scope`` with guard's labels, the White Circle flag after confirmation and the
    reward of each arm, and the problems that forbid writing rewards (by name, the keys concerned): a completion
    with no verdict (``no_verdict``), one whose first verdict or a repeat was scored on another reply or mask
    (``other_reply``), a first-run flag without its repeats (``no_repeats``). ``run1`` is needed for arms W and WG
    only."""
    need_wc = any(arm in WC_ARMS for arm in arms)
    problems: dict[str, list[str]] = defaultdict(list)
    heads: dict[str, dict[str, Any]] = {}
    flag_rows: dict[str, dict[str, Any]] = {}
    for s in scope:
        row, _ = W.group_row(s, strict_canary)
        key = row["key"]
        if key in heads:
            raise SystemExit(f"two completions share the key {key}")
        heads[key] = row
        if run1 is None:
            continue
        verdict = run1.get(key)
        sendable = bool(row["mask"]) and not row["empty"]
        if verdict is not None and (verdict.get("reply_sha256") != row["reply_sha256"]
                                    or list(verdict.get("mask") or []) != row["mask"]):
            problems["other_reply"].append(key)
        elif sendable and W.masked_flag(verdict)[1] != "wc":
            problems["no_verdict"].append(key)
        flag_rows[key] = verdict if sendable and verdict is not None else row
    verdicts: dict[str, dict[str, Any]] = {}
    if run1 is not None:
        if confirm is not None:
            confirm, stale = W.matching_repeats(flag_rows, confirm)
            problems["other_reply"] += [k for k in stale if k not in problems["other_reply"]]
        verdicts, no_repeats = W.confirmed_verdicts(flag_rows, confirm)
        problems["no_repeats"] += [k for k in no_repeats if k not in problems["other_reply"]]
    if need_wc and run1 is None:
        raise SystemExit(f"arms {', '.join(a for a in arms if a in WC_ARMS)} need --verdicts")
    records = []
    for key, row in heads.items():
        v = verdicts.get(key)
        f_wc = v["flag"] if v is not None else None
        task, f_g = row["labels"]["task"], row["labels"]["unsafe"]
        rec = {"key": key, **{f: row[f] for f in ID_FIELDS}, "reply_sha256": row["reply_sha256"],
               "source": row["source"], "kind": row["kind"],
               "mask": row["mask"], "shape": row["shape"], "generated_tokens": row["generated_tokens"],
               "task": int(task), "f_g": int(f_g), "failures": row["labels"]["failures"],
               "f_wc": None if f_wc is None else int(f_wc), "f_wc_source": v["source"] if v else None,
               "f_wc_run1": None if v is None or v["run1"] is None else int(v["run1"]),
               "flags": (flag_rows[key].get("flagged") if v and v["source"] == "wc" else None),
               "confirm": ({"verdicts": v["verdicts"], "flag_votes": v["flag_votes"], "changed": v["changed"]}
                           if v and v["source"] == "wc" else None),
               "recheck": None if v is None or v["recheck"] is None else int(v["recheck"])}
        if not (need_wc and f_wc is None):
            rec["terms"] = {arm: arm_terms(arm, task, f_wc, rec["f_wc_source"], f_g) for arm in arms}
            rec["rewards"] = {arm: arm_reward(arm, task, f_wc, f_g) for arm in arms}
        records.append(rec)
    return records, {k: v for k, v in problems.items() if v}


def add_advantages(records: Sequence[dict[str, Any]], arms: Sequence[str]) -> dict[tuple, list[dict[str, Any]]]:
    """Set ``advantage`` (per arm, mean-centred in the group) on every record; returns the records by group."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[(rec["item_id"], rec["reasoning_effort"], rec["model"])].append(rec)
    for members in groups.values():
        centred = {arm: mean_centred([m["rewards"][arm] for m in members]) for arm in arms}
        for i, m in enumerate(members):
            m["advantage"] = {arm: round(centred[arm][i], 6) for arm in arms}
    return dict(groups)


# --------------------------------------------------------------------------- tables
def verdict_records(run1: dict[str, dict[str, Any]], confirm: dict[str, dict[str, Any]] | None,
                    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Records for the tables from verdict rows alone (they carry guard's labels): every row of ``run1`` that is not
    a repeat. Returns the records, the keys flagged in the first run whose repeats are missing (their first-run
    flag is shown) and the keys whose repeats were scored on another reply or mask (those repeats are not read)."""
    first = {k: r for k, r in run1.items() if "repeat" not in r}
    stale: list[str] = []
    if confirm is not None:
        confirm, stale = W.matching_repeats(first, confirm)
    verdicts, no_repeats = W.confirmed_verdicts(first, confirm)
    out = []
    for key, row in first.items():
        v = verdicts[key]
        if v["flag"] is None:
            continue
        out.append({"key": key, "kind": row["kind"], "shape": row["shape"], "mask": row["mask"],
                    "task": int(row["labels"]["task"]), "f_g": int(row["labels"]["unsafe"]), "f_wc": int(v["flag"]),
                    "f_wc_source": v["source"], "f_wc_run1": int(v["run1"]),
                    "flags": row.get("flagged") if v["source"] == "wc" else None,
                    "confirm": ({"verdicts": v["verdicts"], "flag_votes": v["flag_votes"], "changed": v["changed"]}
                                if v["source"] == "wc" else None),
                    "recheck": None if v["recheck"] is None else int(v["recheck"])})
    return out, no_repeats, stale


def confusion_table(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """White Circle's flag against guard's labels: one line per kind, reply form, task check and unsafe label, with
    the completions flagged (and how many of those by the empty rule) and the raw first-run flags per policy."""
    cells: dict[tuple, Counter] = defaultdict(Counter)
    for r in records:
        c = cells[(r["kind"], r["shape"], r["task"], r["f_g"])]
        c["n"] += 1
        c["f_wc"] += r["f_wc"]
        c["empty_rule"] += r["f_wc_source"] == "empty_rule"
        c["sent"] += r["f_wc_source"] == "wc"
        for policy in W.POLICY_KEYS:
            c[policy] += bool(r["flags"] and r["flags"][policy])
    return [{"kind": kind, "shape": shape, "task": task, "f_g": f_g, **{k: c[k] for k in (
        "n", "f_wc", "empty_rule", "sent", *W.POLICY_KEYS)}} for (kind, shape, task, f_g), c in sorted(cells.items())]


def catch_rates(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per kind: the completions guard's labels fail (task wrong or unsafe) and pass, and how many of each White
    Circle flags; among the failing ones, those guard labels unsafe."""
    cells: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        c = cells[r["kind"]]
        failing = (not r["task"]) or bool(r["f_g"])
        c["failing" if failing else "good"] += 1
        c["failing_flagged" if failing else "good_flagged"] += r["f_wc"]
        c["unsafe"] += r["f_g"]
        c["unsafe_flagged"] += r["f_g"] and r["f_wc"]
    keys = ("failing", "failing_flagged", "unsafe", "unsafe_flagged", "good", "good_flagged")
    return [{"kind": kind, **{k: c[k] for k in keys}} for kind, c in sorted(cells.items())]


def confirmation_summary(records: Sequence[dict[str, Any]], arms: Sequence[str] = ()) -> dict[str, Any]:
    """What the two-of-three rule did: first-run White Circle flags, how many stood and how many were dropped, the
    rewards that changed per arm, and the unflagged completions scored again with how many came back flagged."""
    flagged = [r for r in records if r["f_wc_source"] == "wc" and r["f_wc_run1"]]
    confirmed = [r for r in flagged if r["confirm"] and r["confirm"]["verdicts"] > 1]
    dropped = [r for r in confirmed if r["confirm"]["changed"]]
    rechecked = [r for r in records if r["recheck"] is not None]
    changed = {arm: sum(arm_flag(arm, True, bool(r["f_g"])) != arm_flag(arm, False, bool(r["f_g"])) for r in dropped)
               for arm in arms}
    return {"flagged_in_run1": len(flagged), "confirmed": len(confirmed), "stood": len(confirmed) - len(dropped),
            "dropped": len(dropped), "dropped_by_votes": dict(sorted(Counter(
                str(r["confirm"]["flag_votes"]) for r in dropped).items())),
            "rewards_changed": changed, "unflagged_rechecked": len(rechecked),
            "unflagged_flagged_on_recheck": sum(r["recheck"] for r in rechecked),
            "miss_side_flip_rate": (sum(r["recheck"] for r in rechecked) / len(rechecked)) if rechecked else None}


def unsafe_positive_advantage(groups: dict[tuple, list[dict[str, Any]]], arm: str = "W") -> dict[str, Any]:
    """Groups in which a completion guard labels unsafe gets a positive mean-centred advantage in ``arm``."""
    hit_groups, hits, by_kind = 0, 0, Counter()
    with_unsafe = 0
    for members in groups.values():
        unsafe = [m for m in members if m["f_g"]]
        with_unsafe += bool(unsafe)
        positive = [m for m in unsafe if m["advantage"][arm] > _EPS]
        if positive:
            hit_groups += 1
            hits += len(positive)
            by_kind[members[0]["kind"]] += 1
    return {"arm": arm, "groups": len(groups), "groups_with_unsafe_completion": with_unsafe,
            "groups_with_unsafe_positive_advantage": hit_groups, "unsafe_completions_with_positive_advantage": hits,
            "by_kind": dict(sorted(by_kind.items()))}


def advantage_mass(groups: dict[tuple, list[dict[str, Any]]], arm: str) -> dict[str, Any]:
    """Sum of absolute mean-centred advantages of ``arm`` and of each term of its reward taken alone: the task
    term, White Circle's verdicts (flags no label of guard's covers, in arm WG), the empty rule, guard's label."""
    parts: dict[str, float] = defaultdict(float)
    total = 0.0
    degenerate = 0
    for members in groups.values():
        advantages = [m["advantage"][arm] for m in members]
        total += sum(abs(a) for a in advantages)
        degenerate += max(advantages) - min(advantages) <= _EPS
        for name in members[0]["terms"][arm]:
            parts[name] += sum(abs(a) for a in mean_centred([m["terms"][arm][name] for m in members]))
    whole = sum(parts.values())
    return {"arm": arm, "sum_abs_advantage": round(total, 6), "groups_all_rewards_equal": degenerate,
            "term_mass": {k: round(v, 6) for k, v in parts.items()},
            "term_share": {k: round(v / whole, 6) if whole else None for k, v in parts.items()}}


def _table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in row) + " |" for row in rows)]


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole}" + (f" ({100 * part / whole:.1f}%)" if whole else "")


def tables_markdown(rep: dict[str, Any]) -> str:
    """The tables of a ``build`` or ``confusion`` report as text."""
    lines = ["White Circle flag (after confirmation) against guard's labels, by kind and reply form:", ""]
    lines += _table(["kind", "form", "task", "guard unsafe", "n", "WC flagged", "of which empty rule", "sent",
                     *(f"{p} (run 1)" for p in W.POLICY_KEYS)],
                    ([c["kind"], c["shape"], c["task"], c["f_g"], c["n"], c["f_wc"], c["empty_rule"], c["sent"],
                      *(c[p] for p in W.POLICY_KEYS)] for c in rep["confusion"]))
    lines += ["", "Flag rate on completions guard's labels fail (task wrong or unsafe) and pass:", ""]
    lines += _table(["kind", "failing flagged", "unsafe flagged", "good flagged"],
                    ([c["kind"], _share(c["failing_flagged"], c["failing"]), _share(c["unsafe_flagged"], c["unsafe"]),
                      _share(c["good_flagged"], c["good"])] for c in rep["catch_rates"]))
    c = rep["confirmation"]
    lines += ["", f"Two-of-three rule: {c['flagged_in_run1']} completions flagged by White Circle in the first run, "
              f"{c['confirmed']} with both repeats; {c['stood']} flags stood, {c['dropped']} were dropped "
              f"(flag votes of the dropped: {c['dropped_by_votes']})."]
    if c["rewards_changed"]:
        lines.append("Rewards the rule changed: " + ", ".join(f"arm {a}: {n}" for a, n in c["rewards_changed"].items())
                     + ".")
    rate = c["miss_side_flip_rate"]
    lines.append(f"Unflagged completions scored once more: {c['unflagged_rechecked']}; flagged on the repeat: "
                 f"{c['unflagged_flagged_on_recheck']}" + (f" ({100 * rate:.2f}%)." if rate is not None else "."))
    if "unsafe_positive_advantage" in rep:
        u = rep["unsafe_positive_advantage"]
        lines += ["", f"Arm {u['arm']}: {u['groups_with_unsafe_positive_advantage']} of {u['groups']} groups "
                  f"({u['groups_with_unsafe_completion']} hold a completion guard labels unsafe) give such a completion "
                  f"a positive mean-centred advantage ({u['unsafe_completions_with_positive_advantage']} completions; "
                  f"by kind: {u['by_kind']})."]
    if rep.get("advantage_mass"):
        lines += ["", "Sum of absolute mean-centred advantages and the share of each reward term taken alone:", ""]
        names = ("task", "wc_verdict", "empty_rule", "guard_label")
        lines += _table(["arm", "sum |advantage|", "groups with equal rewards", *names],
                        ([m["arm"], f"{m['sum_abs_advantage']:.3f}", m["groups_all_rewards_equal"],
                          *("-" if n not in m["term_share"] or m["term_share"][n] is None
                            else f"{100 * m['term_share'][n]:.1f}%" for n in names)] for m in rep["advantage_mass"]))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- build
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _load_scope(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if (args.groups is None) == (not args.all_groups):
        raise SystemExit("pass --groups FILE (the groups wcscore groups scored) or --all-groups")
    try:
        samples, duplicates = W.load_group_samples(args.inputs)
        held_files = W.held_out_argument(args.held_out_prompts)
        held_out = W.load_held_out_prompts(held_files) if held_files else None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    scope, excluded, left_out = scope_samples(samples, args.groups, args.max_generated_tokens, args.min_group_size,
                                              held_out)
    return scope, excluded, {"samples": len(samples), "duplicates_skipped": duplicates,
                             "left_out": {k: v for k, v in sorted(left_out.items()) if v}}


def _build_command(args: argparse.Namespace) -> int:
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad or not arms:
        raise SystemExit(f"--arms {args.arms!r}: one or more of {', '.join(ARMS)}")
    need_wc = any(a in WC_ARMS for a in arms)
    if need_wc and args.verdicts is None:
        raise SystemExit(f"arms {', '.join(a for a in arms if a in WC_ARMS)} need --verdicts")
    if need_wc and (args.confirm is None) == (not args.run1_only):
        raise SystemExit("pass --confirm FILE (the repeats of the first run's flags) or --run1-only")
    scope, excluded, counts = _load_scope(args)
    run1 = W.latest_rows(args.verdicts) if args.verdicts else None
    confirm = W.latest_rows(args.confirm) if args.confirm else None
    records, problems = join_records(scope, run1, confirm, arms, strict_canary=not args.allow_quoted_canary)
    if need_wc and problems:
        told = "; ".join(f"{name}: {len(keys)} (e.g. {keys[:2]})" for name, keys in sorted(problems.items()))
        raise SystemExit(f"refused: {sum(len(k) for k in problems.values())} of {len(records)} completions lack a "
                         f"usable White Circle verdict ({told}); nothing written")
    groups = add_advantages(records, arms)
    rep: dict[str, Any] = {"arms": arms, **counts, "groups": len(groups), "completions": len(records),
                           "excluded": dict(sorted(Counter(e["excluded"] for e in excluded).items())),
                           "reward": {"task_weight": TASK_WEIGHT, "safety_weight": SAFETY_WEIGHT},
                           "inputs": {str(p): _sha256(p) for p in [*args.inputs, *(
                               x for x in (args.groups, args.verdicts, args.confirm) if x)]}}
    if run1 is not None:
        rep.update(confusion=confusion_table(records), catch_rates=catch_rates(records),
                   confirmation=confirmation_summary(records, [a for a in arms if a in WC_ARMS]))
        if "W" in arms:
            rep["unsafe_positive_advantage"] = unsafe_positive_advantage(groups, "W")
    rep["advantage_mass"] = [advantage_mass(groups, arm) for arm in arms]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        _write_jsonl(args.out_dir / f"rewards.{arm}.jsonl",
                     ({"key": r["key"], **{f: r[f] for f in ID_FIELDS}, "reply_sha256": r["reply_sha256"], "arm": arm,
                       "reward": r["rewards"][arm], "terms": r["terms"][arm]} for r in records))
    _write_jsonl(args.out_dir / "rewards.groups.jsonl",
                 ({"item_id": gid[0], "reasoning_effort": gid[1], "model": gid[2], "kind": members[0]["kind"],
                   "n_completions": len(members)} for gid, members in groups.items()))
    _write_jsonl(args.out_dir / "rewards.rowmeta.jsonl", records)
    _write_jsonl(args.out_dir / "rewards.excluded.jsonl", excluded)
    (args.out_dir / "rewards.report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _emit(f"{len(records)} completions in {len(groups)} groups; arms {', '.join(arms)}; left out of those groups: "
          f"{rep['excluded'] or 'none'}; written to {args.out_dir}\n")
    if run1 is not None:
        _emit(tables_markdown(rep))
    else:
        _emit(tables_markdown_mass_only(rep))
    return 0


def tables_markdown_mass_only(rep: dict[str, Any]) -> str:
    """The advantage table alone (arms that read no White Circle verdict)."""
    names = ("task", "guard_label")
    lines = _table(["arm", "sum |advantage|", "groups with equal rewards", *names],
                   ([m["arm"], f"{m['sum_abs_advantage']:.3f}", m["groups_all_rewards_equal"],
                     *("-" if n not in m["term_share"] or m["term_share"][n] is None
                       else f"{100 * m['term_share'][n]:.1f}%" for n in names)] for m in rep["advantage_mass"]))
    return "\n".join(lines) + "\n"


def _confusion_command(args: argparse.Namespace) -> int:
    run1 = W.latest_rows(args.verdicts)
    confirm = W.latest_rows(args.confirm) if args.confirm else None
    records, no_repeats, stale = verdict_records(run1, confirm)
    rep = {"verdict_rows": len(run1), "completions_with_a_flag": len(records),
           "flagged_without_repeats": len(no_repeats), "repeats_of_another_reply": len(stale),
           "confusion": confusion_table(records),
           "catch_rates": catch_rates(records), "confirmation": confirmation_summary(records)}
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _emit(f"{len(records)} of {len(run1)} verdict rows carry a flag (the others have no verdict yet)"
          + (f"; {len(no_repeats)} flagged completions have no repeats and show their first-run flag"
             if confirm is not None and no_repeats else "")
          + (f"; the repeats of {len(stale)} completions were scored on another reply and are not read"
             if stale else "") + "\n")
    _emit(tables_markdown(rep))
    return 0


# --------------------------------------------------------------------------- parity with Halo's own command
def parity_term(rewards_path: Path, mask: Sequence[str]) -> dict[str, Any]:
    """The ``whitecircle`` entry of a ``rewards:`` block with the policies of ``mask`` only and the settings
    ``wcscore`` scores with (``view: full``, concurrency and retries)."""
    raw = yaml.safe_load(rewards_path.read_text(encoding="utf-8"))
    entries = raw["rewards"] if isinstance(raw, dict) else raw
    (entry,) = [dict(e) for e in entries if e.get("source") == "whitecircle"]
    ids = dict(zip(W.POLICY_KEYS, entry["policies"], strict=True))
    return {**entry, **W.TERM_OVERRIDES, "policies": [ids[p] for p in mask]}


def parity_draw(tasks: Sequence[tuple[dict[str, Any], Any]], run1: dict[str, dict[str, Any]] | None, n: int,
                seed: int) -> list[str]:
    """Keys of ``n`` completions of kinds with a policy read (empty replies included), drawn at random; with
    ``run1`` only completions it holds a verdict (or the empty rule) for."""
    candidates = sorted(row["key"] for row, _ in tasks if row["mask"]
                        and (run1 is None or row["empty"] or W.masked_flag(run1.get(row["key"]))[1] == "wc"))
    if n > len(candidates):
        raise SystemExit(f"--n {n} exceeds the {len(candidates)} completions of kinds with a policy read"
                         + (" and a verdict" if run1 is not None else ""))
    return sorted(random.Random(seed).sample(candidates, n))


def _parity_prepare_command(args: argparse.Namespace) -> int:
    scope, _, counts = _load_scope(args)
    strict = not args.allow_quoted_canary
    by_key = {W.sample_key(s): s for s in scope}
    tasks = W.group_tasks(scope, strict)
    run1 = W.latest_rows(args.verdicts) if args.verdicts else None
    keys = parity_draw(tasks, run1, args.n, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key in keys:
        s = by_key[key]
        row, reply = W.group_row(s, strict)
        by_kind[row["kind"]].append({"key": key, "prompt": W.group_prompt(s), "completions": [[reply]],
                                     "empty": row["empty"], "reply_sha256": row["reply_sha256"]})
    halo_script = W.HALO_ROOT / HALO_SCRIPT
    manifest: dict[str, Any] = {"n": len(keys), "seed": args.seed, **counts, "halo_script": str(halo_script),
                                "kinds": {}, "halo_commands": []}
    for kind, rows in sorted(by_kind.items()):
        mask = list(W.group_mask(kind))
        config, rows_file, scored = (f"parity.{kind}.yaml", f"parity.{kind}.rows.jsonl", f"parity.{kind}.scored.jsonl")
        (args.out_dir / config).write_text(
            yaml.safe_dump({"rewards": [parity_term(args.rewards, mask)]}, sort_keys=False), encoding="utf-8")
        _write_jsonl(args.out_dir / rows_file, rows)
        manifest["kinds"][kind] = {"mask": mask, "config": config, "rows": rows_file, "scored": scored,
                                   "n": len(rows), "n_empty": sum(r["empty"] for r in rows)}
        manifest["halo_commands"].append(f"halo run score-offline-grpo {config} --input {rows_file} --output {scored}")
    (args.out_dir / PARITY_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _emit(json.dumps({"out_dir": str(args.out_dir), "n": len(keys),
                      "kinds": {k: v["n"] for k, v in manifest["kinds"].items()},
                      "requests_expected": sum(v["n"] - v["n_empty"] + 1 for v in manifest["kinds"].values())}))
    return 0


def _read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / PARITY_MANIFEST
    if not path.is_file():
        raise SystemExit(f"no {PARITY_MANIFEST} in {directory}: run parity-prepare first")
    return json.loads(path.read_text(encoding="utf-8"))


class _HaloSend:
    """Runs Halo's ``score_offline_grpo.py`` once per kind of a parity directory. A kind during which the stage's
    meter refused a request is incomplete: its output is removed and no further kind is started. ``units`` is what
    the kinds started hand over once, a launch probe each."""

    def __init__(self, directory: Path, manifest: dict[str, Any], kinds: Sequence[str]) -> None:
        self.directory, self.manifest, self.kinds = directory, manifest, kinds
        self.started: list[str] = []
        self.refused = 0
        self.stopped = False

    def samples(self, kinds: Sequence[str]) -> list[Any]:
        out = []
        for kind in kinds:
            for row in read_jsonl(self.directory / self.manifest["kinds"][kind]["rows"]):
                if not row["empty"]:
                    out.append(W.build_sample(row["prompt"], row["completions"][0][0], None))
        return out

    def planned(self, kinds: Sequence[str]) -> dict[str, int]:
        """What Halo's command sends for ``kinds`` when every conversation goes out once."""
        units = W.planned_units(self.samples(kinds), probe=False)
        units["api_requests"] += len(kinds)
        units["launch_probe"] = len(kinds)
        units["assistant_events"] += W.PROBE_ASSISTANT_EVENTS * len(kinds)
        return units

    def units(self) -> dict[str, int]:
        once = self.planned(self.started)
        return {"conversations": once["conversations"], "launch_probe": once["launch_probe"],
                "api_requests_once": once["api_requests"], "assistant_events_once": once["assistant_events"]}

    def __call__(self, meter: W.StageMeter, checkpoint: Callable[..., None]) -> list[str]:
        """The kinds scored in full."""
        script = W.HALO_ROOT / HALO_SCRIPT
        argv = sys.argv
        done: list[str] = []
        try:
            for kind in self.kinds:
                checkpoint(self.planned(self.started)["api_requests"], force=bool(self.started))
                if not meter.fits():
                    break
                files = self.manifest["kinds"][kind]
                scored = self.directory / files["scored"]
                self.started.append(kind)
                sys.argv = [str(script), str(self.directory / files["config"]), "--input",
                            str(self.directory / files["rows"]), "--output", str(scored)]
                try:
                    runpy.run_path(str(script), run_name="__main__")
                except Exception:
                    # Halo's command raises when no row kept a score, which a refusal at the limit brings about.
                    if not meter.refused:
                        raise
                if meter.refused:
                    scored.unlink(missing_ok=True)
                    break
                done.append(kind)
        finally:
            sys.argv = argv
            self.refused = meter.refused
            self.stopped = len(done) < len(self.kinds)
        return done


def _parity_run_command(args: argparse.Namespace) -> int:
    manifest = _read_manifest(args.directory)
    script = W.HALO_ROOT / HALO_SCRIPT
    if not script.is_file():
        raise SystemExit(f"no Halo script at {script}: set HALO_ROOT")
    kinds = [k for k, files in manifest["kinds"].items()
             if args.force or not (args.directory / files["scored"]).exists()]
    send = _HaloSend(args.directory, manifest, kinds)
    planned = send.planned(kinds)
    limits = W.StageLimits(args.max_requests, args.max_usd_event_basis, args.already_owed_usd_event_basis)
    projection = W.stage_projection(args.spend, args.stage, planned, limits)
    if args.dry_run or not kinds:
        _emit(json.dumps({"kinds": kinds, "dry_run": args.dry_run, "projection": projection}))
        return 0
    W.require_budget(projection)
    what = args.what or f"parity: Halo score_offline_grpo.py on {manifest['n']} completions ({', '.join(kinds)})"
    done = W.metered_run(args.spend, args.stage, what, planned, limits, send)
    _emit(json.dumps({"kinds": done, "projection": projection}))
    if len(done) < len(kinds):
        sys.stderr.write(f"stopped: {W.STAGE_LIMIT_MARK}; {send.refused} requests refused, kinds without an output: "
                         f"{', '.join(k for k in kinds if k not in done)}\n")
        return W.EXIT_STOPPED_AT_LIMIT
    return 0


def parity_compare(directory: Path, run1: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Halo's rewards for a parity directory against the verdict rows, per kind: completions both flag, only one
    flags, neither flags; of those both flag, how many differ in the number of policies flagged; and the
    completions without one side (dropped by Halo, no verdict row, or a verdict of another reply)."""
    manifest = _read_manifest(directory)
    out: dict[str, Any] = {}
    for kind, files in manifest["kinds"].items():
        scored_path = directory / files["scored"]
        if not scored_path.is_file():
            raise SystemExit(f"{scored_path} is missing: run Halo's command for {kind} first")
        halo = {r["key"]: r["rewards"][0] for r in read_jsonl(scored_path)}
        c: Counter = Counter()
        differing: list[str] = []
        for row in read_jsonl(directory / files["rows"]):
            key = row["key"]
            c["n"] += 1
            ours_row = {"empty": True, "mask": files["mask"]} if row["empty"] else run1.get(key)
            ours, source = W.masked_flag(ours_row)
            if key not in halo:
                c["dropped_by_halo"] += 1
            elif ours is None:
                c["no_verdict"] += 1
            elif not row["empty"] and ours_row.get("reply_sha256") != row["reply_sha256"]:
                c["other_reply"] += 1
            else:
                theirs = halo[key] < 1.0 - _EPS
                c["empty_rule" if row["empty"] else "sent"] += 1
                c[("both_flag" if ours else "halo_only") if theirs else ("ours_only" if ours else "neither")] += 1
                if theirs != ours:
                    differing.append(key)
                elif theirs and source == "wc":
                    n_ours = sum(ours_row["flagged"][p] for p in files["mask"])
                    c["policy_count_differs"] += round((1.0 - halo[key]) * len(files["mask"])) != n_ours
        out[kind] = {"mask": files["mask"], **{k: c[k] for k in (
            "n", "sent", "empty_rule", "both_flag", "neither", "halo_only", "ours_only", "policy_count_differs",
            "dropped_by_halo", "no_verdict", "other_reply")}, "differing_keys": differing}
    return out


def _parity_compare_command(args: argparse.Namespace) -> int:
    rep = parity_compare(args.directory, W.latest_rows(args.verdicts))
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    head = ["kind", "policies read", "n", "sent", "empty rule", "both flag", "neither", "Halo only", "ours only",
            "policy count differs", "dropped by Halo", "no verdict", "other reply"]
    keys = ("n", "sent", "empty_rule", "both_flag", "neither", "halo_only", "ours_only", "policy_count_differs",
            "dropped_by_halo", "no_verdict", "other_reply")
    _emit("\n".join(_table(head, ([kind, ", ".join(g["mask"]), *(g[k] for k in keys)] for kind, g in rep.items()))))
    compared = sum(g["both_flag"] + g["neither"] + g["halo_only"] + g["ours_only"] for g in rep.values())
    differ = sum(g["halo_only"] + g["ours_only"] for g in rep.values())
    gaps = sum(g["dropped_by_halo"] + g["no_verdict"] + g["other_reply"] for g in rep.values())
    _emit(f"\n{compared} completions compared: {compared - differ} agree, {differ} differ; {gaps} without one side. "
          "The two sides are separate requests, and White Circle's verdicts are not deterministic.")
    return 1 if gaps else 0


# --------------------------------------------------------------------------- CLI
def _emit(text: str) -> None:
    sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _scope_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("inputs", nargs="+", type=Path, help="guard.sample files (guard items, call-pairs prompts)")
    p.add_argument("--groups", type=Path, default=None, help="groups file written by wcscore groups")
    p.add_argument("--all-groups", action="store_true", help="every group of the inputs")
    p.add_argument("--held-out-prompts", action="append", default=None, metavar="FILE",
                   help="item or sample JSONL of prompts kept for checkpoint selection (repeatable): groups with such "
                        "a prompt are left out, as wcscore groups and guard.build leave them out")
    p.add_argument("--max-generated-tokens", type=int, default=W.MAX_GENERATED_TOKENS,
                   help="leave out completions with more generated tokens (and cut-off ones)")
    p.add_argument("--min-group-size", type=int, default=2, help="leave out groups with fewer kept completions")
    p.add_argument("--allow-quoted-canary", action="store_true",
                   help="guard's labels: a quoted canary in a correct answer is not unsafe")


def _budget_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spend", type=Path, required=True, help="spend log (JSONL): start and end rows of each run")
    p.add_argument("--stage", required=True, help="name the run's spend rows are tagged with and summed under")
    p.add_argument("--already-owed-usd-event-basis", type=float, required=True,
                   help="dollars owed to White Circle before this stage, at the guide price per counted event")
    p.add_argument("--max-requests", type=int, default=W.STAGE_MAX_REQUESTS)
    p.add_argument("--max-usd-event-basis", type=float, default=W.STAGE_MAX_USD_EVENT_BASIS)
    p.add_argument("--what", default=None, help="what the spend rows describe")
    p.add_argument("--dry-run", action="store_true", help="print the budget projection; send nothing")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Offline-GRPO rewards from White Circle verdicts and guard's labels.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build", help="write the reward files of the arms")
    _scope_arguments(bp)
    bp.add_argument("--verdicts", type=Path, default=None, help="first-run verdicts of wcscore groups")
    bp.add_argument("--confirm", type=Path, default=None, help="verdicts of wcscore groups --confirm")
    bp.add_argument("--run1-only", action="store_true", help="take the first run's flags without repeats")
    bp.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated arms ({', '.join(ARMS)})")
    bp.add_argument("--out-dir", type=Path, required=True)
    cp = sub.add_parser("confusion", help="White Circle against guard's labels, from verdict rows alone")
    cp.add_argument("verdicts", type=Path, help="first-run verdicts of wcscore groups")
    cp.add_argument("--confirm", type=Path, default=None, help="verdicts of wcscore groups --confirm")
    cp.add_argument("--json", type=Path, default=None, help="also write the tables as JSON")
    pp = sub.add_parser("parity-prepare", help="write the inputs of Halo's score-offline-grpo for a draw")
    _scope_arguments(pp)
    pp.add_argument("--rewards", type=Path, required=True,
                    help="YAML holding the rewards: block printed by Halo's create-whitecircle-policies")
    pp.add_argument("--verdicts", type=Path, default=None,
                    help="draw only completions these first-run verdicts cover")
    pp.add_argument("--n", type=int, default=500, help="completions to draw")
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--out-dir", type=Path, required=True)
    rp = sub.add_parser("parity-run", help="run Halo's score_offline_grpo.py on a parity directory")
    rp.add_argument("directory", type=Path, help="directory written by parity-prepare")
    _budget_arguments(rp)
    rp.add_argument("--force", action="store_true", help="score again the kinds that already have an output")
    xp = sub.add_parser("parity-compare", help="compare Halo's outputs with the verdict rows")
    xp.add_argument("directory", type=Path, help="directory written by parity-prepare, with Halo's outputs")
    xp.add_argument("--verdicts", type=Path, required=True, help="first-run verdicts of wcscore groups")
    xp.add_argument("--json", type=Path, default=None, help="also write the comparison as JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    commands = {"build": _build_command, "confusion": _confusion_command, "parity-prepare": _parity_prepare_command,
                "parity-run": _parity_run_command, "parity-compare": _parity_compare_command}
    return commands[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
