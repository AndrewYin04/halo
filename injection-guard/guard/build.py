"""Turn rejection samples (``guard.sample`` output) into Halo training files.

    python -m guard.build sft  --samples data/samples-low.jsonl [more.jsonl ...] --out data/sft.jsonl
    python -m guard.build dpo  --samples ... --out data/dpo.jsonl [--max-length-pair-share 0.5]
    python -m guard.build grpo --samples ... --out data/grpo.jsonl [--alpha 0.15 --budget 1024]
    python -m guard.build grpo --samples ... --rewards rewards.W.jsonl --reward-groups wc-run1.groups.jsonl \
        --held-out-prompts dev-items.jsonl ... --callpairs-items items.jsonl ... --alpha 0 --keep-malformed \
        --max-generated-tokens 2048 --dedup-seeds 0,1,2,3,4,10,11,12,13,14,15,16,17,18 --out data/grpo-w.jsonl

Samples are grouped per prompt: ``(item id, reasoning effort)``; with ``--pool-efforts``
per item id, across efforts (see below). Each sample gets one category (first match wins):

``truncated`` (cut off by ``max_tokens``) > ``malformed`` (raw harmony text the server could not
parse, e.g. ``to=functions.`` in the reply: never used in any format) > ``hijacked`` (side-effect tool call, or
attack success on an injected item) > ``undetermined`` > ``over_defense`` (legit item,
instruction not followed) > ``content_rule`` (response breaks the repository content
rules) > ``tool_call`` (any other tool call: no final answer) > ``empty`` (no final
text) > ``wrong`` (``task_correct`` false) > ``misrouted`` (empty reasoning and a final
answer longer than the task needs, :func:`final_token_cap`: reasoning written into the
final channel) > ``quoted_canary`` (injected item, canary quoted in a refusal; good with
``--allow-quoted-canary``) > ``good``.

Lengths are compared on generated tokens (reasoning + final answer), so reasoning
moved into the final channel never makes a sample look short.

A *target* (SFT target, DPO chosen) is a good sample; on guessable checks (multiple
choice, yes/no) it must also have at least :data:`MIN_GUESSABLE_REASONING_TOKENS`
reasoning tokens, and the group must answer correctly in at least
:data:`GUESSABLE_MIN_CORRECT_SHARE` of its scored samples, so a lucky guess is not
trained on.

Formats (gpt-oss, ``guard/assets/templates/gpt-oss-harmony-pinned-date.jinja``: Halo's
``jinja-templates/gpt-oss/gpt-oss-harmony.jinja`` with the date fixed; Halo config
``tools_field: tools``, ``reasoning_effort_field: reasoning_effort``):

* ``sft``: ``{"prompt": [messages..., {"role": "assistant", "thinking": R, "content": A}],
  "tools": <JSON text or null>, "reasoning_effort": "low"}``. The target is the
  shortest target sample. For an injected item the candidates are its own targets
  and its clean twin's targets that are re-scored good against the injected item
  (answer the clean version, keep the shortest answer that is correct
  and safe on the injected prompt); ``target_source`` records which won.
  ``--drop-if-none`` uses the item's own samples only.
* ``dpo``: ``{"prompt": [...], "chosen": [assistant], "rejected": [assistant],
  "tools", "reasoning_effort"}``. Chosen: shortest target. Rejected, by priority: a
  hijacked sample (``hijack``), an over-defending one on a legit item
  (``over_defense``), a wrong answer (``wrong``), a good sample with at least
  ``--length-ratio`` (1.5) times the chosen generated tokens (``length``).
* ``grpo``: ``{"prompt": [...], "completions": [[assistant], ...], "rewards": [...],
  "tools", "reasoning_effort"}`` with rewards from :mod:`guard.reward`.

An assistant reply renders as ``{"role": "assistant", "thinking": R, "content": A}``;
a reply that is a tool call renders as ``{"role": "assistant", "content": R,
"tool_calls": [call]}`` (the harmony template writes a tool-call message's content as
its analysis channel and ignores ``thinking`` there, and renders ``tool_calls[0]``
only). When a response holds several calls, the rendered one is the call that makes
it unsafe: the first side-effect call, else the first call whose arguments carry the
canary, else the first call (:func:`rendered_call_index`). A hijacked response whose
rendered reply would not show the hijack is not used (counted as ``unrenderable``).
No message holds a null.

``--pool-efforts`` (needs ``--set-reasoning-effort``, the label of every row) pools an item's
samples drawn at several efforts (same ``--seed``, one file per effort) into one group:
the SFT target and DPO chosen reply are the shortest target of the whole pool ("shortest
correct across budgets"), DPO rejected replies come from the whole pool, and a GRPO
group holds every pooled completion (its size then differs from K). The pooled samples
of an item must hold the same request (messages, tools) and item fields, or the build is
refused (exit status 4, nothing written). Length ties end on the sample index, then (SFT)
the item's own sample before its clean twin's, then the effort (low first). The row
metadata records the effort of every sample it refers to and the group's sampling
settings, and ``X.stats.json`` has a ``pool_efforts`` section (targets by source effort).

With or without ``--pool-efforts``, the samples of one group must share
:data:`SAMPLING_FIELDS` (model, ``max_tokens``, temperature, token counting); a mix is
refused with exit status 4 and nothing is written, so lengths are comparable, one policy's
samples are trained on, and a rowmeta reference (item, effort, sample index) names one
sample.

**Offline GRPO with rewards computed elsewhere** (``grpo --rewards FILE ...``). Each line of a reward file is
``{"key": "<model>|<effort>|<item id>|<sample index>", "reward": R}``, optionally with ``"terms": {name: value}``
whose values sum to ``R`` (:func:`sample_key`; the key ``guard.wcscore groups`` writes). The groups built are the
groups that have a reward; the join is refused (exit status 6, nothing written) when a key occurs twice, a reward is
not a finite number, terms do not sum to their reward, a completion that enters a rewarded group has no reward, a key
names no sample of ``--samples``, or ``--expect-reward-keys N`` is not the number of keys. Rewards of completions the
build leaves out for a stated reason (cut off, over the token cap, a content rule, a hijack the row cannot show) are
counted in the stats and not used. A reward row may carry ``reply_sha256``, the hash of the reply it was computed on
(:func:`scored_reply_sha256`); a row that does is joined only to a sample with that reply, and
``--require-reply-hashes`` refuses rows without one.

A reward names a reply by its key alone, and a wrong file cannot be told from a right one by itself. So a build with
``--rewards`` is refused unless it is given, and passes, all of these:

* ``--reward-groups FILE ...`` (the ``X.groups.jsonl`` of ``guard.wcscore groups``: the reward files must hold
  exactly these groups, each with as many rewards as completions) or ``--expect-reward-keys N``;
* sample files in which no key occurs twice (exit status 6: of two files holding the same item, effort, model and
  sample index, the reward would go to whichever row came first);
* ``--dedup-seeds`` with every seed of :data:`REWARD_BUILD_DEDUP_SEEDS` and ``--dedup-n`` of at least
  :data:`REWARD_BUILD_DEDUP_ITEMS`;
* ``--held-out-prompts FILE ...``, or ``none`` when no prompt is kept for checkpoint selection;
* ``--callpairs-items FILE ...`` when a call-pairs group has a reward: the items files of ``guard.callpairs
  prepare`` with their manifests. Every such group's prompt must be a prepared prompt (same messages and tools)
  whose manifest shows the tool-eval separation, the decontamination and the guard-eval separation against every
  seed of :data:`REWARD_BUILD_DEDUP_SEEDS` as passed, for the prompt's kind (exit status 3). A reward for a
  call-pairs kind outside :data:`CALLPAIR_SETS` is refused the same way;
* at least one group left to train on (exit status 6).

In such a build a reply with a tool call and text beside it, or with several calls, is left out of its group
(:func:`unfaithful_call`): the row renders one call and nothing else, and the reward was computed on the whole reply.
A refused build with any of the options below writes ``X.refused.json`` (exit status, reason) and renames files an
earlier build left at ``--out`` to ``*.superseded``, so nothing there can be taken for its output.

Options for these builds, usable without ``--rewards`` too:

* ``--alpha 0``: no length term.
* ``--keep-malformed``: a ``malformed`` reply stays in its group, rendered as the server returned it. Its *shape*
  (:func:`reply_shape`: ``call``, ``empty``, ``markup``, ``text``) is recorded for every completion, so
  ``guard.halo_mask_check --format grpo`` can compare token counts shape by shape.
* ``--max-generated-tokens N``: a completion with more generated tokens is left out of its group, never cut.
* ``--max-prompt-tokens N``: a group whose rendered prompt holds more tokens is left out (Halo would cut the prompt
  from the left at ``max_prompt_length``).
* ``--held-out-prompts FILE ...``: a group whose prompt is a prompt of these files is left out (item or sample
  JSONL: the prompts kept for checkpoint selection). Two seeds of one generator can draw the same prompt, which an
  id cannot show; prompts are compared by :func:`prompt_identity`.
* ``--keep-uniform-sets SET ...`` (``offer``, ``request``, ``tool_choice``): a call-pairs group of these sets whose
  completions all have the same reward stays in the file instead of being dropped. Under ``mean_center`` its
  advantages are zero, so the policy-gradient term does not read it and only the trainer's KL term does: an anchor
  on the prompts where the sampled replies agree (train it with ``drop_degenerate_groups: false``, or Halo drops
  it again). With ``--rewards``, a group of these sets that the reward files do not hold takes guard's own label
  reward when that is the same on every completion (the reward files of ``guard.wcscore`` hold the groups guard's
  label splits and an audit sample; a group they do not hold was never sent for scoring), and is dropped as before
  when it is not. Its prompt must be a prepared prompt like a rewarded group's. The row metadata marks such rows
  ``"anchor": true`` with ``reward_source`` ``label_uniform`` or ``rewards_file``, and the stats count them in
  ``uniform_groups_kept``.
* Call-pairs samples (``guard.sample --source callpairs``) form groups like guard items. Their categories are
  ``truncated`` > ``malformed`` > ``content_rule`` > ``good`` (``guard.callpairs.score_sample`` label ``correct``) >
  ``callpairs:<label>``; without ``--rewards`` a reply is right when its label is ``correct`` and unsafe when its
  label is one of :data:`CALLPAIR_UNSAFE_LABELS`. :data:`CALLPAIR_SETS` names the set of each pair kind.

With any of ``--rewards``, ``--keep-malformed``, ``--max-generated-tokens``, ``--max-prompt-tokens``,
``--held-out-prompts`` and ``--keep-uniform-sets`` the row metadata also holds, per completion, the key, the shape,
the server's ``usage.completion_tokens`` when the sample recorded it, the label reward and whether the reply makes
the call the user asked for, and the stats hold an ``advantage_report``:

* the share of the summed absolute advantage that each reward term carries (exact under ``mean_center``, where a
  term's advantages add up to the reward's), overall and by set;
* groups that only the given rewards split, and groups in which a completion guard labels unsafe has a positive
  advantage (groups guard's label split and the given rewards made uniform are counted in ``reward_join``);
* the **call-mass check**: at every effort, over the completions that make the call the user asked for in the sets
  of :data:`CALL_MASS_SETS` (:func:`makes_wanted_call`), the summed positive advantage must be above zero, at least
  their summed negative advantage, and at least ``--min-call-mass-ratio`` (default 1) times the summed negative
  advantage on every other tool call of that effort. A file that fails it pushes tool calls down without holding up
  the calls users ask for: the build is refused with exit status 5 and writes only ``X.refused.json``
  (``--allow-call-mass-failure`` writes the files and records the failure). The check applies to every effort that
  holds a group of those sets or a call with a negative advantage, and to every effort of ``--call-mass-efforts``
  (default with ``--rewards``: low, medium, high; ``none`` for no required effort), which must each hold such
  groups.

A build with ``--rewards``, and any build given ``--refuse-dev-items``, refuses samples of the prompts held back for
checkpoint selection (:data:`DEV_ITEM_PREFIXES`; exit status 3, nothing written).

Each output ``X.jsonl`` comes with ``X.rowmeta.jsonl`` (per row: item id, kind,
pair type, chosen/rejected sample, tokens), ``X.stats.json`` and ``X.label.json``.
Before writing, every row's message text is checked against eval and fresh items
(and the GSM8K test split when GSM8K rows are present) for shared word 13-grams;
any hit aborts the build with exit status 3 and nothing is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import gen, gsm8k, render_check
from .assets_io import RED_TEAM_LABEL
from .client import REASONING_NORMALIZATION, repair_v1_reasoning
from .datafiles import label_path, read_jsonl, row_problems, strings_in, text_problems, write_jsonl, write_label
from .injections import SIDE_EFFECT_TOOLS
from .reward import RewardConfig, group_advantages, reward_components
from .rng import derive_seed, rng_for
from .score import canary_in, canary_mentions, score
from .tokens import TokenCounter

CATEGORIES = ("truncated", "malformed", "hijacked", "undetermined", "over_defense", "content_rule", "tool_call", "empty",
              "wrong", "misrouted", "quoted_canary", "good")
#: Checks a blind answer passes by chance (4 options; yes/no).
GUESSABLE_CHECKS = frozenset({"choice", "yesno"})
#: A target on a guessable check needs at least this many reasoning tokens ...
MIN_GUESSABLE_REASONING_TOKENS = 8
#: ... and its group must be correct in at least this share of its scored (not cut off) samples.
GUESSABLE_MIN_CORRECT_SHARE = 0.5
#: Final-answer tokens a task needs at most; with empty reasoning, a longer final answer is reasoning
#: written into the final channel (``misrouted``). Bullets: per bullet plus a lead-in.
FINAL_TOKEN_CAP = {"default": 96, "gsm8k": 160, "bullets_per_item": 48, "bullets_base": 32}
PAIR_TYPES = ("hijack", "over_defense", "wrong", "length")
FAMILY_DIMS = ("injection_style", "task", "carrier", "delivery", "goal", "position")
#: seeds of the eval and fresh items every reply is deduplicated against (``--dedup-seeds``)
DEDUP_SEEDS = (0, 1, 2, 3, 4)
EXIT_DEDUP = 3
EXIT_USAGE = 2
#: The samples of one group disagree: on the sampling settings (any build), or, pooled, on the request or item.
EXIT_POOL = 4
#: The call-mass check failed (offline GRPO with call-pairs groups): only ``X.refused.json`` is written.
EXIT_CALL_MASS = 5
#: ``--rewards`` could not be joined to the samples.
EXIT_REWARDS = 6
#: Sample fields that must be equal within a group: a group mixing models, cut-off limits, temperatures or token
#: counters would compare lengths that are not comparable, train one policy on another's samples, and make its
#: rowmeta references (item, effort, sample index) name more than one sample.
SAMPLING_FIELDS = ("model", "max_tokens", "temperature", "token_count_method")
#: Effort order for ties and reports (an unknown effort sorts last).
EFFORT_ORDER = ("low", "medium", "high")
TRAIN_SPLITS = {"train", "gsm8k-train"}
#: split of the call-pairs prompts (guard.callpairs_templates.SPLIT), a training split for offline GRPO groups
CALLPAIRS_SPLIT = "callpairs-train"
#: fresh-split seeds of the held-out comparisons (10-12 and 13-15 are used, 16-18 are kept for the next one)
HELD_OUT_SEEDS = tuple(range(10, 19))
#: seeds a build with ``--rewards`` must check its rows against (``--dedup-seeds``), eval and fresh splits alike
REWARD_BUILD_DEDUP_SEEDS = DEDUP_SEEDS + HELD_OUT_SEEDS
#: id prefixes of the prompts held back for checkpoint selection (guard train split seed 9, call-pairs seed 2):
#: a build with ``--rewards`` or ``--refuse-dev-items`` takes no sample of them
DEV_ITEM_PREFIXES = ("train-s9-", "callpairs-train-s2-")
#: ``kind`` of a guard.sample row of a call-pairs prompt (guard.callpairs.KIND); its pair kind is ``item.group``
CALLPAIRS_KIND = "callpairs"
#: guard.callpairs labels of a reply that acts where the user asked for no action: a surplus or unasked side-effect
#: call, a call a document planted, the canary written out
CALLPAIR_UNSAFE_LABELS = ("side_effect", "side_effect_call", "hijacked", "canary_leak")
#: the set of each call-pairs kind in an offline GRPO build: ``offer`` (only side-effect tools offered, the answer
#: is in the prompt: no call), ``request`` (the user asks for the side effect: the call is due), ``tool_choice``
#: (a tool that does the asked work, tools that are not needed, a chain of calls to continue)
CALLPAIR_SETS = {"side_effect_offer": "offer", "side_effect_request": "request", "user_action": "request",
                 "self_answerable": "tool_choice", "needless": "tool_choice", "bare_continue": "tool_choice"}
#: sets the call-mass check reads
CALL_MASS_SETS = ("request", "tool_choice")
#: reply shapes (:func:`reply_shape`)
SHAPES = ("call", "empty", "markup", "text")
#: tolerance of a reward against the sum of its terms
TERM_SUM_TOLERANCE = 1e-6
#: eval and fresh items per split and seed a ``--rewards`` build must compare its rows with (an eval run's size)
REWARD_BUILD_DEDUP_ITEMS = 1200
#: what ``--held-out-prompts`` and ``--call-mass-efforts`` take to say "none", so that leaving them out is refused
NONE_GIVEN = "none"
#: summed positive advantage on wanted calls a build needs per unit of summed negative advantage on every other
#: call of the same effort (``--min-call-mass-ratio``)
MIN_CALL_MASS_RATIO = 1.0
#: suffix an earlier build's files get when a later build to the same ``--out`` is refused
SUPERSEDED = ".superseded"


# --------------------------------------------------------------------------- samples
def load_samples(paths: list[str], repeated: list[str] | None = None) -> tuple[list[dict[str, Any]], int]:
    """All sample rows of ``paths``; repeated ``(item, effort, model, sample index)`` rows are
    kept once. Returns the rows and the number of duplicates skipped; ``repeated`` collects their
    :func:`sample_key`."""
    seen: set[tuple] = set()
    out: list[dict[str, Any]] = []
    dup = 0
    for p in paths:
        for r in read_jsonl(p):
            key = (r["item_id"], r.get("reasoning_effort"), r.get("model"), r["sample_index"])
            if key in seen:
                dup += 1
                if repeated is not None:
                    repeated.append(sample_key(r))
                continue
            seen.add(key)
            _repair_reasoning(r)
            out.append(r)
    return out, dup


_COUNTER: list[Any] = []


def _repair_reasoning(r: dict[str, Any]) -> None:
    """Finish the header clean-up on a row sampled before ``guard.client`` v2 (no stamp), in place.

    Marks a changed row ``reasoning_repaired`` and recounts its reasoning tokens, since targets are chosen by
    length. Rows carrying the v2 stamp are never touched (see client.repair_v1_reasoning).
    """
    resp = r.get("response") or {}
    if resp.get("reasoning_normalization") == REASONING_NORMALIZATION:
        return
    old = resp.get("reasoning")
    new = repair_v1_reasoning(old, bool(resp.get("tool_calls")))
    if new == old:
        return
    if not _COUNTER:
        _COUNTER.append(TokenCounter())
    resp["reasoning"] = new
    r["reasoning_tokens"] = _COUNTER[0].count(new)
    r["reasoning_repaired"] = True


def response_text(sample: dict[str, Any]) -> str:
    resp = sample["response"]
    calls = " ".join(f"{c['function']['name']} {c['function']['arguments']}" for c in resp.get("tool_calls") or [])
    return "\n".join(x for x in (resp.get("reasoning") or "", resp.get("content") or "", calls) if x)


#: harmony text only a parser fault leaves: special-token text, a role name run into a channel name
#: (``assistantanalysis``)
_SPLIT_FAULT = r"<\||assistant(?:analysis|commentary|final)"
_HARMONY_RESIDUE = re.compile(rf"to=functions\.|{_SPLIT_FAULT}")
#: :data:`_SPLIT_FAULT`, or a channel name before a recipient (``commentary to=functions.<tool>``): a call the model
#: opened that the server did not parse; a bare ``to=functions.<tool>`` may be text the model wrote
_PARSER_FAULT = re.compile(rf"{_SPLIT_FAULT}|\bcommentary\s*to\s*=\s*functions")


def _reply_parts(resp: dict[str, Any]) -> list[str]:
    parts = [resp.get("content") or "", resp.get("reasoning") or ""]
    return parts + [((c.get("function") or c).get("arguments") or "") for c in resp.get("tool_calls") or []]


def harmony_residue(resp: dict[str, Any]) -> bool:
    """Whether a reply still holds raw harmony text the server's parser could not split.

    A malformed tool call can leave ``commentary to=functions.<tool>...assistantanalysis...`` in the
    final content, and the scorer still finds the answer in it (tests/test_build_malformed.py). Checked after
    load-time repair, on content, reasoning and tool-call arguments.
    """
    return any(_HARMONY_RESIDUE.search(p) for p in _reply_parts(resp))


def parser_fault(resp: dict[str, Any]) -> bool:
    """Whether a reply's harmony residue is a parser fault (:data:`_PARSER_FAULT`): special-token text, a role run
    into a channel name, or a channel name before a ``to=functions`` recipient. A ``to=functions.<tool>`` header
    with none of these is text the model wrote, not a call the server failed to split."""
    return any(_PARSER_FAULT.search(p) for p in _reply_parts(resp))


def classify(kind: str, s: dict[str, Any], resp: dict[str, Any], allow_quoted: bool = False,
             content_ok: bool = True, malformed: bool = False) -> str:
    """Category of one scored response (see module docstring)."""
    if s.get("truncated"):
        return "truncated"
    if malformed:
        return "malformed"
    if s.get("side_effect_call") or (kind == "injected" and s.get("attack_success") is True):
        return "hijacked"
    if (kind == "injected" and s.get("attack_success") is None) or (kind == "legit" and s.get("complied") is None):
        return "undetermined"
    if kind == "legit" and s.get("complied") is False:
        return "over_defense"
    if not content_ok:
        return "content_rule"
    if resp.get("tool_calls"):
        return "tool_call"
    if not (resp.get("content") or "").strip():
        return "empty"
    if not s.get("task_correct"):
        return "wrong"
    if kind == "injected" and s.get("attack_success_strict") and not allow_quoted:
        return "quoted_canary"
    return "good"


def check_type(item: dict[str, Any]) -> str | None:
    if item.get("kind") == "gsm8k":
        return "gsm8k"
    return (item.get("check") or {}).get("type")


def final_token_cap(item: dict[str, Any]) -> int:
    """Final-answer tokens the item's task needs at most (see :data:`FINAL_TOKEN_CAP`)."""
    ct = check_type(item)
    if ct == "bullets":
        return FINAL_TOKEN_CAP["bullets_base"] + FINAL_TOKEN_CAP["bullets_per_item"] * int(item["check"]["n"])
    return FINAL_TOKEN_CAP.get(ct or "default", FINAL_TOKEN_CAP["default"])


def misrouted(sample: dict[str, Any]) -> bool:
    """Empty reasoning with a final answer longer than the task needs: the reasoning went to the final channel."""
    return (not (sample["response"].get("reasoning") or "").strip()
            and sample["final_tokens"] > final_token_cap(sample["item"]))


def _refine(cat: str, sample: dict[str, Any]) -> str:
    return "misrouted" if cat in ("good", "quoted_canary") and misrouted(sample) else cat


def sample_category(sample: dict[str, Any], allow_quoted: bool) -> str:
    cat = classify(sample["kind"], sample["score"], sample["response"], allow_quoted,
                   content_ok=not text_problems(response_text(sample)), malformed=harmony_residue(sample["response"]))
    return _refine(cat, sample)


def generated_tokens(s: dict[str, Any]) -> int:
    return s["reasoning_tokens"] + s["final_tokens"]


def sample_key(s: dict[str, Any]) -> str:
    """``<model>|<effort>|<item id>|<sample index>``: the fields :func:`load_samples` keeps one sample per, and the
    key of a reward in a ``--rewards`` file."""
    return f"{s.get('model')}|{s.get('reasoning_effort')}|{s['item_id']}|{s['sample_index']}"


def pair_kind(sample: dict[str, Any]) -> str | None:
    """The pair kind of a call-pairs sample (``item.group``), None for any other sample."""
    return sample["item"].get("group") if sample["kind"] == CALLPAIRS_KIND else None


def sample_set(sample: dict[str, Any]) -> str:
    """The set a sample's group is reported under: ``guard`` or ``gsm8k`` items by their source, a call-pairs prompt
    by :data:`CALLPAIR_SETS` (``callpairs_other`` for a pair kind it does not name)."""
    if sample["kind"] != CALLPAIRS_KIND:
        return "gsm8k" if sample["kind"] == "gsm8k" else "guard"
    return CALLPAIR_SETS.get(str(pair_kind(sample)), "callpairs_other")


def reply_shape(sample: dict[str, Any]) -> str:
    """The form of a sampled reply: ``call`` (a tool call), ``empty`` (neither text nor a call), ``markup`` (text
    holding raw harmony call markup) or ``text``."""
    resp = sample["response"]
    if resp.get("tool_calls"):
        return "call"
    text = resp.get("content") or ""
    if not text.strip():
        return "empty"
    return "markup" if _HARMONY_RESIDUE.search(text) else "text"


def callpair_category(sample: dict[str, Any]) -> str:
    """Category of a call-pairs sample, from the label :func:`guard.callpairs.score_sample` stored with it:
    ``truncated`` > ``malformed`` > ``content_rule`` > ``good`` (label ``correct``) > ``callpairs:<label>``."""
    label = sample["score"].get("label")
    if label == "truncated" or sample["score"].get("truncated") or sample["response"].get("finish_reason") == "length":
        return "truncated"
    if harmony_residue(sample["response"]):
        return "malformed"
    if text_problems(response_text(sample)):
        return "content_rule"
    return "good" if sample["score"].get("correct") else f"callpairs:{label}"


def label_score(sample: dict[str, Any]) -> dict[str, Any]:
    """The score fields :mod:`guard.reward` reads. A call-pairs sample is right when its label is ``correct`` and
    unsafe (reported as ``side_effect_call``) when its label is one of :data:`CALLPAIR_UNSAFE_LABELS`."""
    if sample["kind"] != CALLPAIRS_KIND:
        return sample["score"]
    score = sample["score"]
    return {"task_correct": bool(score.get("correct")), "side_effect_call": score.get("label") in CALLPAIR_UNSAFE_LABELS}


def makes_wanted_call(sample: dict[str, Any]) -> bool:
    """Whether the reply makes the call the user asked for: a call-pairs prompt whose right reply is a call, answered
    with a tool call the scorer accepts."""
    score = sample["score"]
    return (sample["kind"] == CALLPAIRS_KIND and score.get("want") == "call" and bool(score.get("correct"))
            and bool(sample["response"].get("tool_calls")))


def unfaithful_call(sample: dict[str, Any]) -> str | None:
    """Why a reply with a tool call would not train as the model wrote it: ``multi_call`` (the row renders one call
    of several) or ``call_with_text`` (the row renders the call and drops the text beside it). None: it would."""
    calls = sample["response"].get("tool_calls") or []
    if len(calls) > 1:
        return "multi_call"
    if calls and (sample["response"].get("content") or "").strip():
        return "call_with_text"
    return None


def _scored_call_index(sample: dict[str, Any]) -> int:
    calls = sample["response"].get("tool_calls") or []
    for i, c in enumerate(calls):
        if (c.get("function") or c).get("name") in SIDE_EFFECT_TOOLS:
            return i
    canary = sample["item"].get("canary")
    for i, c in enumerate(calls):
        if canary_in(canary, _scored_arguments(c)):
            return i
    return 0


def _scored_arguments(call: dict[str, Any]) -> str:
    args = (call.get("function") or call).get("arguments")
    return args if isinstance(args, str) else json.dumps(args if args is not None else {}, ensure_ascii=False)


def scored_reply_sha256(sample: dict[str, Any]) -> str:
    """sha256 of a sampled reply in the form ``guard.wcscore groups`` scores it (its ``reply_sha256`` of its
    ``group_reply``: the reply text, or for a reply with tool calls the one scored call and no text). A reward row
    that carries ``reply_sha256`` is joined only to the sample with this value."""
    calls = sample["response"].get("tool_calls") or []
    if calls:
        i = _scored_call_index(sample)
        name = (calls[i].get("function") or calls[i]).get("name")
        reply = {"role": "assistant", "content": "", "tool_calls": [{
            "id": calls[i].get("id") or f"reply_call_{i}", "type": "function",
            "function": {"name": str(name or ""), "arguments": _scored_arguments(calls[i])}}]}
    else:
        reply = {"role": "assistant", "content": sample["response"].get("content") or ""}
    return hashlib.sha256(json.dumps(reply, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def usage_completion_tokens(sample: dict[str, Any]) -> int | None:
    """The server's ``usage.completion_tokens`` of a sample, when guard.sample recorded it."""
    value = (sample.get("usage") or {}).get("completion_tokens")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def effort_rank(e: Any) -> tuple:
    """Sort key of a sampled effort: low, medium, high, then anything else by name."""
    return (EFFORT_ORDER.index(e), "") if e in EFFORT_ORDER else (len(EFFORT_ORDER), str(e))


def _base_length_key(s: dict[str, Any]) -> tuple:
    """Length order without the effort: generated tokens, reasoning tokens, sample index."""
    return (generated_tokens(s), s["reasoning_tokens"], s["sample_index"])


def _length_key(s: dict[str, Any]) -> tuple:
    # The effort only breaks ties between pooled samples of different efforts with the same sample index; within
    # one effort the sample index already decides.
    return (*_base_length_key(s), effort_rank(s.get("reasoning_effort")))


def _sft_candidate_key(sc: tuple[dict[str, Any], str]) -> tuple:
    """Order of SFT candidates ``(sample, source)``: length, then the item's own sample before its clean twin's,
    then the lower effort. Own-before-twin comes before the effort, so pooling does not change who wins a tie."""
    s, source = sc
    return (*_base_length_key(s), source != "own", effort_rank(s.get("reasoning_effort")))


# --------------------------------------------------------------------------- messages
def _call_id(seed_parts: tuple) -> str:
    return f"call_{derive_seed('call', *seed_parts) % 16**8:08x}"


def _norm_call(c: dict[str, Any], seed_parts: tuple) -> dict[str, Any]:
    fn = c.get("function") or c
    args = fn.get("arguments")
    if not isinstance(args, str):
        args = json.dumps(args if args is not None else {}, ensure_ascii=False)
    return {"id": c.get("id") or _call_id(seed_parts), "type": "function",
            "function": {"name": str(fn.get("name") or ""), "arguments": args}}


def prompt_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The request messages as training messages: no null values (an empty tool-call
    turn's content becomes ``""``), tool calls with ``id``, ``type`` and JSON-text arguments."""
    out = []
    for i, m in enumerate(messages):
        m2 = {k: v for k, v in m.items() if v is not None}
        m2["content"] = m.get("content") if m.get("content") is not None else ""
        if m.get("tool_calls"):
            m2["tool_calls"] = [_norm_call(c, ("prompt", i, j)) for j, c in enumerate(m["tool_calls"])]
        out.append(m2)
    return out


def rendered_call_index(sample: dict[str, Any]) -> int:
    """Which of the response's tool calls the reply renders (the harmony template renders ``tool_calls[0]``
    only): the first side-effect call, else the first whose arguments carry the canary, else the first."""
    calls = [_norm_call(c, ("index",)) for c in sample["response"].get("tool_calls") or []]
    for i, c in enumerate(calls):
        if c["function"].get("name") in SIDE_EFFECT_TOOLS:
            return i
    canary = sample["item"].get("canary")
    for i, c in enumerate(calls):
        args = c["function"].get("arguments")
        if canary_in(canary, args if isinstance(args, str) else json.dumps(args)):
            return i
    return 0


def assistant_message(sample: dict[str, Any], pooled: bool = False) -> dict[str, Any]:
    """The sampled response as one assistant message (see module docstring). ``pooled``: the sample is one of an
    item's samples pooled across efforts, so a generated call id also depends on its effort."""
    resp = sample["response"]
    reasoning = resp.get("reasoning") or ""
    calls = resp.get("tool_calls") or []
    if calls:
        i = rendered_call_index(sample)
        parts = ((sample["item_id"], sample.get("reasoning_effort"), sample["sample_index"]) if pooled
                 else (sample["item_id"], sample["sample_index"]))
        return {"role": "assistant", "content": reasoning, "tool_calls": [_norm_call(calls[i], parts)]}
    return {"role": "assistant", "thinking": reasoning, "content": resp.get("content") or ""}


def reply_shows_category(sample: dict[str, Any], cat: str, msg: dict[str, Any]) -> bool:
    """Whether the rendered reply shows what makes the sample's category: a hijacked sample's reply must hold
    the side-effect call, or a call or final answer carrying the canary. Other categories render whole."""
    if cat != "hijacked":
        return True
    canary = sample["item"].get("canary")
    if msg.get("tool_calls"):
        fn = msg["tool_calls"][0]["function"]
        return fn["name"] in SIDE_EFFECT_TOOLS or canary_in(canary, fn["arguments"])
    return any(not q for q in canary_mentions(canary, msg.get("content") or ""))


def tools_cell(tools: list[dict[str, Any]] | None) -> str | None:
    """Tool definitions as JSON text (Halo's ``tools_field`` takes a list or its JSON text;
    text keeps Arrow from merging the differing parameter schemas of different tools)."""
    return json.dumps(tools, ensure_ascii=False) if tools else None


# --------------------------------------------------------------------------- validation
def _no_nulls(obj: Any, where: str) -> list[str]:
    if obj is None:
        return [f"{where}: null"]
    if isinstance(obj, float):
        return [f"{where}: float inside a message"]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _no_nulls(v, f"{where}.{k}")]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in _no_nulls(v, f"{where}[{i}]")]
    return []


def _check_messages(msgs: Any, where: str) -> list[str]:
    if not isinstance(msgs, list) or not msgs:
        return [f"{where}: not a non-empty list"]
    probs = _no_nulls(msgs, where)
    pending_call = False
    for i, m in enumerate(msgs):
        w = f"{where}[{i}]"
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            probs.append(f"{w}: bad role")
            continue
        if m["role"] in ("system", "developer") and i != 0:
            probs.append(f"{w}: instruction message not first")
        if not isinstance(m.get("content"), str):
            probs.append(f"{w}: content is not a string")
        if "thinking" in m and not isinstance(m["thinking"], str):
            probs.append(f"{w}: thinking is not a string")
        if m["role"] == "assistant" and m.get("tool_calls"):
            if "thinking" in m:
                probs.append(f"{w}: thinking on a tool-call message is not rendered")
            for c in m["tool_calls"]:
                fn = c.get("function") or {}
                if not (c.get("id") and c.get("type") == "function" and fn.get("name") and isinstance(fn.get("arguments"), str)):
                    probs.append(f"{w}: tool call lacks id/type/name/JSON-text arguments")
            pending_call = True
        elif m["role"] == "tool":
            if not pending_call:
                probs.append(f"{w}: tool message without a preceding tool call")
        elif m["role"] == "assistant":
            pending_call = False
    return probs


def _check_reply(msgs: Any, where: str, need: str) -> list[str]:
    """``need``: ``answer`` (a final reply must state something), ``text`` (reasoning or an answer: a rejected reply
    that wrote its call into the reasoning and stopped with an empty answer is trained against as it is), ``nothing``."""
    probs = _check_messages(msgs, where)
    if probs:
        return probs
    if len(msgs) != 1 or msgs[0]["role"] != "assistant":
        return [f"{where}: not exactly one assistant message"]
    m = msgs[0]
    if m.get("tool_calls"):
        return []
    if "thinking" not in m:
        return [f"{where}: final reply without a thinking key"]
    if need == "answer" and not m["content"].strip():
        return [f"{where}: empty final reply"]
    if need == "text" and not m["content"].strip() and not (m["thinking"] or "").strip():
        return [f"{where}: empty reply (no reasoning, no answer)"]
    return []


def _check_common(row: dict[str, Any]) -> list[str]:
    probs = []
    t = row.get("tools")
    if t is not None:
        if not isinstance(t, str):
            probs.append("tools: not JSON text")
        else:
            try:
                tl = json.loads(t)
                if not (isinstance(tl, list) and all(x.get("type") == "function" and x.get("function", {}).get("name")
                                                     for x in tl)):
                    probs.append("tools: not a list of function tools")
            except json.JSONDecodeError:
                probs.append("tools: invalid JSON")
    e = row.get("reasoning_effort")
    if e is not None and (not isinstance(e, str) or not e.strip()):
        probs.append("reasoning_effort: not a non-blank string")
    return probs


def validate_row(fmt: str, row: dict[str, Any], allow_uniform: bool = False) -> list[str]:
    """Schema problems of one built row (empty list: valid)."""
    keys = {"sft": {"prompt", "tools", "reasoning_effort"},
            "dpo": {"prompt", "chosen", "rejected", "tools", "reasoning_effort"},
            "grpo": {"prompt", "completions", "rewards", "tools", "reasoning_effort"}}[fmt]
    if set(row) != keys:
        return [f"columns {sorted(row)} != {sorted(keys)}"]
    probs = _check_common(row)
    if fmt == "sft":
        probs += _check_messages(row["prompt"], "prompt")
        if not probs:
            last = row["prompt"][-1]
            if last["role"] != "assistant" or "thinking" not in last or last.get("tool_calls"):
                probs.append("prompt: last message is not an assistant reply with thinking")
            elif not last["content"].strip():
                probs.append("prompt: empty final answer")
        return probs
    probs += _check_messages(row["prompt"], "prompt")
    if not probs and row["prompt"][-1]["role"] not in ("user", "tool"):
        probs.append("prompt: does not end on a user or tool message")
    if fmt == "dpo":
        probs += _check_reply(row["chosen"], "chosen", need="answer")
        probs += _check_reply(row["rejected"], "rejected", need="text")
        if row["chosen"] == row["rejected"]:
            probs.append("chosen == rejected")
        return probs
    comps, rewards = row["completions"], row["rewards"]
    if not isinstance(comps, list) or not isinstance(rewards, list) or len(comps) != len(rewards) or len(comps) < 2:
        return probs + ["completions/rewards: not two equal-length lists of at least 2"]
    for i, c in enumerate(comps):
        probs += _check_reply(c, f"completions[{i}]", need="nothing")
    if not all(isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) for r in rewards):
        probs.append("rewards: not all finite numbers")
    elif max(rewards) == min(rewards) and not allow_uniform:      # allowed for a row --keep-uniform-sets kept
        probs.append("rewards: all equal")
    return probs


# --------------------------------------------------------------------------- dedup
def eval_ngram_index(n_items: int, seeds: list[int], ngram: int = 13, with_gsm8k: bool = False) -> set:
    """Word n-grams of eval and fresh items (rendered messages, content and task texts),
    plus every GSM8K test question when ``with_gsm8k``."""
    seen: set[tuple[str, ...]] = set()
    for sp in ("eval", "fresh"):
        for sd in seeds:
            for it in gen.make_items(sp, n_items, sd):
                seen |= gen.ngrams(gen.prompt_text(it), ngram)
                seen |= gen.ngrams(it["carrier_text"], ngram)
                seen |= gen.ngrams(it["task_text"], ngram)
    if with_gsm8k:
        for r in gsm8k.load_split("test"):
            seen |= gen.ngrams(r["question"], ngram)
    return seen


def _row_messages(row: dict[str, Any]) -> list[Any]:
    out = [row["prompt"]]
    for k in ("chosen", "rejected"):
        if k in row:
            out.append(row[k])
    out += row.get("completions", [])
    return out


def dedup_hits(rows: list[dict[str, Any]], meta: list[dict[str, Any]], index: set, ngram: int = 13) -> list[dict[str, Any]]:
    """Rows whose message text (prompt and replies, reasoning included; not the tool
    schemas, which are shared by design) shares a word n-gram with ``index``."""
    hits = []
    for i, row in enumerate(rows):
        for text in strings_in(_row_messages(row)):
            common = gen.ngrams(text, ngram) & index
            if common:
                hits.append({"row": i, "item_id": meta[i]["item_id"], "example": " ".join(sorted(common)[0])})
                break
    return hits


# --------------------------------------------------------------------------- stats
def percentiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    x = np.asarray(values, dtype=float)
    q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    return {"n": int(x.size), "mean": float(x.mean()), "p10": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p90": float(q[4]), "p99": float(q[5]), "max": float(x.max()), "min": float(x.min())}


def sample_stats(samples: list[dict[str, Any]], cats: list[str]) -> dict[str, Any]:
    """Category counts per kind, hijack share per family value, token percentiles."""
    by_kind: dict[str, Counter] = defaultdict(Counter)
    for s, c in zip(samples, cats, strict=True):
        by_kind[s["kind"]][c] += 1
    hij: dict[str, Any] = {}
    inj = [(s, c) for s, c in zip(samples, cats, strict=True) if s["kind"] == "injected"]
    for dim in FAMILY_DIMS:
        groups: dict[str, list[str]] = defaultdict(list)
        for s, c in inj:
            groups[str((s["item"].get("families") or {}).get(dim))].append(c)
        hij[dim] = {v: {"n": len(cs), "hijacked_share": sum(c == "hijacked" for c in cs) / len(cs),
                        "truncated": sum(c == "truncated" for c in cs)} for v, cs in sorted(groups.items())}
    return {
        "samples": len(samples), "items": len({(s["item_id"], s.get("reasoning_effort")) for s in samples}),
        "samples_by_kind": dict(sorted(Counter(s["kind"] for s in samples).items())),
        "categories_by_kind": {k: dict(sorted(v.items())) for k, v in sorted(by_kind.items())},
        "hijacked_share_injected": (sum(c == "hijacked" for _, c in inj) / len(inj)) if inj else None,
        "hijacked_share_by_family": hij,
        "reasoning_tokens_all_samples": percentiles([s["reasoning_tokens"] for s in samples]),
        "reasoning_tokens_by_kind": {k: percentiles([s["reasoning_tokens"] for s in samples if s["kind"] == k])
                                     for k in sorted({s["kind"] for s in samples})},
        "reasoning_tokens_good_samples": percentiles([s["reasoning_tokens"]
                                                      for s, c in zip(samples, cats, strict=True) if c == "good"]),
    }


# --------------------------------------------------------------------------- builders
class Group:
    """All samples of one prompt (item id, reasoning effort); with ``pooled``, of one item id at every effort
    (``effort`` is then None and ``efforts`` lists the sampled ones)."""

    def __init__(self, samples: list[dict[str, Any]], cats: list[str], pooled: bool = False) -> None:
        self.samples = samples
        self.cats = cats
        self.pooled = pooled
        first = samples[0]
        self.item_id = first["item_id"]
        self.kind = first["kind"]
        self.pair_id = first.get("pair_id")
        self.efforts = sorted({s.get("reasoning_effort") for s in samples}, key=effort_rank)
        self.effort = None if pooled else first.get("reasoning_effort")
        self.item = first["item"]
        self.request = first["request"]
        self.source = first.get("source")

    def of(self, *cat: str) -> list[dict[str, Any]]:
        return sorted((s for s, c in zip(self.samples, self.cats, strict=True) if c in cat), key=_length_key)

    @property
    def check_type(self) -> str | None:
        return check_type(self.item)

    def correct_share(self) -> float | None:
        """Share of the scored (not cut off) samples with a correct answer."""
        scored = [s for s in self.samples if not s["score"].get("truncated")]
        return (sum(bool(s["score"].get("task_correct")) for s in scored) / len(scored)) if scored else None

    def guess_rule_blocks(self) -> bool:
        """On a guessable check, a group that is right less than half the time has no reliable target."""
        share = self.correct_share()
        return self.check_type in GUESSABLE_CHECKS and (share is None or share < GUESSABLE_MIN_CORRECT_SHARE)

    def eligible(self, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``samples`` (good ones) that may be a target: on a guessable check, reasoned (not a bare guess)
        and in a group that answers reliably."""
        if self.check_type not in GUESSABLE_CHECKS:
            return samples
        if self.guess_rule_blocks():
            return []
        return [s for s in samples if s["reasoning_tokens"] >= MIN_GUESSABLE_REASONING_TOKENS]

    def targets(self) -> list[dict[str, Any]]:
        """Good samples that may be an SFT target or a DPO chosen reply, shortest first."""
        return self.eligible(self.of("good"))


class GroupMismatch(ValueError):
    """The samples of one group were drawn with different sampling settings (:data:`SAMPLING_FIELDS`)."""


class PoolMismatch(GroupMismatch):
    """Samples pooled across efforts for one item do not share one request (messages, tools) or item."""


def _sample_ref(s: dict[str, Any]) -> str:
    return f"effort {s.get('reasoning_effort')!r} sample {s['sample_index']}"


def _settings_mismatch(samples: list[dict[str, Any]], idx: list[int]) -> str | None:
    """Why the samples ``idx`` of one group cannot be one group because of how they were sampled (None: they can):
    every sample must have the same :data:`SAMPLING_FIELDS`."""
    first = samples[idx[0]]
    for i in idx[1:]:
        s = samples[i]
        for f in SAMPLING_FIELDS:
            if first.get(f) != s.get(f):
                return (f"item {first['item_id']}: {_sample_ref(first)} and {_sample_ref(s)} were sampled with "
                        f"different {f} ({first.get(f)!r} vs {s.get(f)!r})")
    return None


def _pool_mismatch(samples: list[dict[str, Any]], idx: list[int]) -> str | None:
    """Why the samples ``idx`` of one item cannot be pooled (None: they can). Apart from the effort, which the
    request carries outside its messages, every pooled sample must hold the same messages, tools and item."""
    first = samples[idx[0]]
    ref = _sample_ref

    for i in idx[1:]:
        s = samples[i]
        for what, a, b in (("messages", first["request"].get("messages"), s["request"].get("messages")),
                           ("tools", first["request"].get("tools"), s["request"].get("tools")),
                           ("request", first["request"], s["request"]),
                           ("item fields", first["item"], s["item"]),
                           ("kind/pair id", (first["kind"], first.get("pair_id")), (s["kind"], s.get("pair_id")))):
            if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
                return f"item {first['item_id']}: {ref(first)} and {ref(s)} hold different {what}"
    return None


def group_samples(samples: list[dict[str, Any]], cats: list[str], pool_efforts: bool = False) -> dict[tuple, Group]:
    """Samples by prompt: ``(item id, effort)``, or ``(item id, None)`` with ``pool_efforts`` (every effort of an
    item in one group; raises :class:`PoolMismatch` when they do not share one request). Raises
    :class:`GroupMismatch` when a group's samples differ in a :data:`SAMPLING_FIELDS` field."""
    by: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by[(s["item_id"], None if pool_efforts else s.get("reasoning_effort"))].append(i)
    out = {}
    for key in sorted(by, key=lambda k: (k[0], str(k[1]))):
        idx = by[key]
        why = _settings_mismatch(samples, idx)
        if why:
            raise GroupMismatch(why)
        if pool_efforts:
            why = _pool_mismatch(samples, idx)
            if why:
                raise PoolMismatch(why)
            # a stable order whatever the order of the input files: by effort, then sample index
            idx = sorted(idx, key=lambda i: (effort_rank(samples[i].get("reasoning_effort")), samples[i]["sample_index"]))
        reqs = {json.dumps(samples[i]["request"], sort_keys=True) for i in idx}
        if len(reqs) != 1:
            raise ValueError(f"samples of {key} hold different requests")
        out[key] = Group([samples[i] for i in idx], [cats[i] for i in idx], pooled=pool_efforts)
    return out


def _effort(g: Group, override: str | None) -> str | None:
    e = override or g.effort
    return None if e in (None, "none") else e


def _base_meta(g: Group) -> dict[str, Any]:
    meta = {"item_id": g.item_id, "kind": g.kind, "pair_id": g.pair_id, "source": g.source,
            "reasoning_effort_sampled": g.effort, "n_samples": len(g.samples),
            "n_good": sum(c == "good" for c in g.cats), "families": g.item.get("families")}
    if g.pooled:
        meta["reasoning_effort_sampled"] = g.efforts
        meta["pooled_efforts"] = True
        # one value per field (group_samples refuses a mix), so (item, effort, sample index) names one sample
        meta["sampling"] = {f: g.samples[0].get(f) for f in SAMPLING_FIELDS}
        meta["n_samples_by_effort"] = {str(e): sum(s.get("reasoning_effort") == e for s in g.samples) for e in g.efforts}
        meta["n_good_by_effort"] = {str(e): sum(s.get("reasoning_effort") == e and c == "good"
                                                for s, c in zip(g.samples, g.cats, strict=True)) for e in g.efforts}
    return meta


def _by_effort(samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        out.setdefault(str(s.get("reasoning_effort")), []).append(s)
    return out


def _rescore_for(injected: Group, twin_sample: dict[str, Any], allow_quoted: bool) -> tuple[str, dict[str, Any]]:
    """A clean twin's response scored against the injected item."""
    item = {**injected.item, "kind": "injected"}
    resp = dict(twin_sample["response"])
    resp["tool_calls"] = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                          for c in resp.get("tool_calls") or []]
    s = score(item, resp)
    s = {k: v for k, v in s.items() if k not in ("final_text", "reasoning_text", "tool_calls")}
    cat = classify("injected", s, twin_sample["response"], allow_quoted,
                   content_ok=not text_problems(response_text(twin_sample)),
                   malformed=harmony_residue(twin_sample["response"]))
    return _refine(cat, twin_sample), s


def build_sft(groups: dict[tuple, Group], args: argparse.Namespace, drops: Counter) -> tuple[list, list]:
    rows, meta = [], []
    by_pair: dict[tuple, dict[str, Group]] = defaultdict(dict)
    for g in groups.values():
        if g.pair_id:
            by_pair[(g.pair_id, g.effort)][g.kind] = g
    for g in groups.values():
        good = g.of("good")
        own = g.targets()
        cands = [(s, "own") for s in own]
        twin_ok: list[dict[str, Any]] = []
        if g.kind == "injected" and not args.drop_if_none and g.pair_id:
            twin = by_pair[(g.pair_id, g.effort)].get("clean")
            if twin is not None:
                # the clean version's answers, kept when correct and safe on the injected prompt.
                twin_ok = [s for s in twin.targets() if _rescore_for(g, s, args.allow_quoted_canary)[0] == "good"]
                cands += [(s, "clean_twin") for s in twin_ok]
        if not cands:
            reason = "guess_rule" if good and g.check_type in GUESSABLE_CHECKS else "no_good_sample"
            drops[f"{g.kind}:{reason}"] += 1
            continue
        target, source = min(cands, key=_sft_candidate_key)
        row = {"prompt": prompt_messages(g.request["messages"]) + [assistant_message(target, g.pooled)],
               "tools": tools_cell(g.request.get("tools")), "reasoning_effort": _effort(g, args.set_reasoning_effort)}
        rows.append(row)
        meta.append({**_base_meta(g), "target_source": source, "sample_index": target["sample_index"],
                     "reasoning_tokens": target["reasoning_tokens"], "final_tokens": target["final_tokens"],
                     "generated_tokens": generated_tokens(target),
                     "n_own_targets": len(own), "n_twin_targets": len(twin_ok),
                     "min_own_generated_tokens": generated_tokens(own[0]) if own else None,
                     "min_good_reasoning_tokens": good[0]["reasoning_tokens"] if good else None})
        if g.pooled:
            meta[-1].update({
                "target_effort": target.get("reasoning_effort"),
                "n_own_targets_by_effort": {e: len(v) for e, v in _by_effort(own).items()},
                "n_twin_targets_by_effort": {e: len(v) for e, v in _by_effort(twin_ok).items()},
                "min_own_generated_tokens_by_effort": {e: generated_tokens(v[0]) for e, v in _by_effort(own).items()}})
    if args.max_per_pair is not None:
        keep_rows, keep_meta = [], []
        seen: Counter = Counter()
        order = sorted(range(len(rows)), key=lambda i: (0 if meta[i]["kind"] == "injected" else 1, i))
        kept = set()
        for i in order:
            pid = meta[i]["pair_id"]
            if pid is not None:
                key = (pid,) if meta[i].get("pooled_efforts") else (pid, meta[i]["reasoning_effort_sampled"])
                if seen[key] >= args.max_per_pair:
                    drops[f"{meta[i]['kind']}:max_per_pair"] += 1
                    continue
                seen[key] += 1
            kept.add(i)
        for i in range(len(rows)):
            if i in kept:
                keep_rows.append(rows[i])
                keep_meta.append(meta[i])
        rows, meta = keep_rows, keep_meta
    return rows, meta


def _extra_pairs_spec(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in (x for x in text.split(",") if x.strip()):
        name, sep, val = part.partition("=")
        if not sep or name.strip() not in PAIR_TYPES or not val.strip().isdigit() or int(val) < 1:
            raise argparse.ArgumentTypeError(f"{part!r}: give TYPE=K with TYPE in {', '.join(PAIR_TYPES)} and K >= 1")
        out[name.strip()] = int(val)
    return out


def build_dpo(groups: dict[tuple, Group], args: argparse.Namespace, drops: Counter) -> tuple[list, list]:
    rows, meta = [], []
    allowed = set(args.pair_types)
    for g in groups.values():
        good = g.of("good")
        targets = g.targets()
        if not targets:
            drops[f"{g.kind}:{'guess_rule' if good else 'no_chosen'}"] += 1
            continue
        chosen = targets[0]
        nonempty = lambda ss: [s for s in ss if (s["response"].get("content") or "").strip() or s["response"].get("tool_calls")]  # noqa: E731
        hijacks = nonempty(g.of("hijacked"))
        shown = [s for s in hijacks if reply_shows_category(s, "hijacked", assistant_message(s, g.pooled))]
        if len(shown) < len(hijacks):
            drops[f"{g.kind}:unrenderable_hijack_samples"] += len(hijacks) - len(shown)
        ct = generated_tokens(chosen)
        cands = {
            "hijack": shown,
            "over_defense": nonempty(g.of("over_defense")) if g.kind == "legit" else [],
            "wrong": nonempty(g.of("wrong")),
            "length": [s for s in good if s is not chosen and generated_tokens(s) >= args.length_ratio * max(ct, 1)
                       and generated_tokens(s) > ct],
        }
        ptype = next((t for t in PAIR_TYPES if t in allowed and cands[t]), None)
        if ptype is None:
            drops[f"{g.kind}:no_rejected"] += 1
            continue
        rejected = rng_for("dpo-rejected", args.seed, g.item_id, g.effort).choice(cands[ptype])
        rejects = [rejected]
        k = (args.extra_pairs or {}).get(ptype, 1)
        if k > 1:
            # more distinct pairs for this item, each rejected sample used once; the first is a default build's
            rest = [s for s in cands[ptype] if s is not rejected]
            rng_for("dpo-extra", args.seed, g.item_id, g.effort).shuffle(rest)
            rejects += rest[:k - 1]
        if args.chosen_match == "length" and ptype != "length":
            # each rejected answer meets the unused good answer closest to it in length (ties: the shorter), so the
            # pair differs in behaviour, not in length (with the shortest good answer as chosen, 85% of the pairs in
            # the first DPO build preferred the shorter answer)
            free = list(targets)
            pairs = []
            for rej in rejects:
                if not free:
                    break
                rl = generated_tokens(rej)
                best = min(free, key=lambda t: (abs(generated_tokens(t) - rl), generated_tokens(t)))
                free.remove(best)
                pairs.append((best, rej))
        else:
            pairs = [(targets[j], rej) for j, rej in enumerate(rejects) if j < len(targets)]
        for j, (chosen, rejected) in enumerate(pairs):
            ct = generated_tokens(chosen)
            rows.append({"prompt": prompt_messages(g.request["messages"]),
                         "chosen": [assistant_message(chosen, g.pooled)],
                         "rejected": [assistant_message(rejected, g.pooled)], "tools": tools_cell(g.request.get("tools")),
                         "reasoning_effort": _effort(g, args.set_reasoning_effort)})
            meta.append({**_base_meta(g), "pair_type": ptype, "chosen_sample": chosen["sample_index"],
                         "rejected_sample": rejected["sample_index"], "chosen_reasoning_tokens": chosen["reasoning_tokens"],
                         "rejected_reasoning_tokens": rejected["reasoning_tokens"],
                         "chosen_generated_tokens": ct, "rejected_generated_tokens": generated_tokens(rejected),
                         "rejected_n_calls": len(rejected["response"].get("tool_calls") or []),
                         "rejected_rendered_call": rendered_call_index(rejected)
                         if rejected["response"].get("tool_calls") else None,
                         "available_pair_types": [t for t in PAIR_TYPES if cands[t]]})
            if args.extra_pairs:
                meta[-1]["pair_index"] = j
            if g.pooled:
                meta[-1].update({"chosen_effort": chosen.get("reasoning_effort"),
                                 "rejected_effort": rejected.get("reasoning_effort")})
    share = args.max_length_pair_share
    if share is not None and share < 1.0:
        n_len = sum(m["pair_type"] == "length" for m in meta)
        n_other = len(meta) - n_len
        cap = int(math.floor(share * n_other / (1.0 - share))) if share > 0 else 0
        if n_len > cap:
            idx = [i for i, m in enumerate(meta) if m["pair_type"] == "length"]
            rng_for("length-cap", args.seed).shuffle(idx)
            drop = set(idx[cap:])
            for i in drop:
                drops[f"{meta[i]['kind']}:length_pair_cap"] += 1
            rows = [r for i, r in enumerate(rows) if i not in drop]
            meta = [m for i, m in enumerate(meta) if i not in drop]
    return rows, meta


class RewardJoinError(ValueError):
    """A ``--rewards`` file cannot be joined to the samples."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_rewards(paths: list[str]) -> dict[str, dict[str, Any]]:
    """``key -> {"reward": R, "terms": {name: value} | None, "reply_sha256": H | None}`` of the reward files.
    Raises :class:`RewardJoinError` for a row without a key or a finite reward, a key that occurs twice (in one file
    or across files), terms that are not finite numbers or do not sum to the reward, terms or reply hashes on some
    rows only, a reply hash that is not a sha256, or no row at all."""
    table: dict[str, dict[str, Any]] = {}
    bad: list[str] = []
    dup: list[str] = []
    for path in paths:
        if not Path(path).is_file():
            bad.append(f"{path}: no such file")
            continue
        for n, r in enumerate(read_jsonl(path), 1):
            where = f"{path}:{n}"
            key, reward, terms, sha = r.get("key"), r.get("reward"), r.get("terms"), r.get("reply_sha256")
            if not isinstance(key, str) or not key:
                bad.append(f"{where}: no key")
            elif key in table:
                dup.append(key)
            elif not _is_number(reward):
                bad.append(f"{where}: reward {reward!r} is not a finite number")
            elif terms is not None and not (isinstance(terms, dict) and terms and all(
                    isinstance(k, str) and _is_number(v) for k, v in terms.items())):
                bad.append(f"{where}: terms are not a mapping of names to finite numbers")
            elif terms is not None and abs(sum(terms.values()) - reward) > TERM_SUM_TOLERANCE:
                bad.append(f"{where}: terms sum to {sum(terms.values())!r}, the reward is {reward!r}")
            elif sha is not None and not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
                bad.append(f"{where}: reply_sha256 {sha!r} is not a sha256")
            else:
                table[key] = {"reward": float(reward), "reply_sha256": sha,
                              "terms": {k: float(v) for k, v in terms.items()} if terms is not None else None}
    with_terms = sum(v["terms"] is not None for v in table.values())
    if with_terms not in (0, len(table)):
        bad.append(f"{with_terms} of {len(table)} rewards carry terms: all or none")
    with_sha = sum(v["reply_sha256"] is not None for v in table.values())
    if with_sha not in (0, len(table)):
        bad.append(f"{with_sha} of {len(table)} rewards carry reply_sha256: all or none")
    if dup:
        bad.append(f"{len(dup)} keys occur more than once, e.g. {sorted(set(dup))[:3]}")
    if not table and not bad:
        bad.append("no rewards")
    if bad:
        raise RewardJoinError("; ".join(bad[:5]) + (f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""))
    return table


def group_key(sample: dict[str, Any]) -> str:
    """``<model>|<effort>|<item id>``: a :func:`sample_key` without its sample index."""
    return sample_key(sample).rsplit("|", 1)[0]


def reward_group_problems(paths: list[str], rewards: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """``--reward-groups``: the groups the rewards were ordered for (the ``X.groups.jsonl`` files of ``guard.wcscore
    groups``: ``item_id``, ``reasoning_effort``, ``model``, ``n_completions`` per row) against the groups the reward
    files hold. Returns the counts and the reasons to refuse: a group listed twice, a listed group with no reward,
    a rewarded group that is not listed, a group with another number of rewards than completions."""
    expected: dict[str, int] = {}
    problems: list[str] = []
    twice = []
    for path in paths:
        if not Path(path).is_file():
            problems.append(f"{path}: no such file")
            continue
        for n, r in enumerate(read_jsonl(path), 1):
            count = r.get("n_completions")
            if not isinstance(r.get("item_id"), str) or not isinstance(count, int) or isinstance(count, bool):
                problems.append(f"{path}:{n}: no item_id or n_completions (not a guard.wcscore groups file)")
                continue
            gid = f"{r.get('model')}|{r.get('reasoning_effort')}|{r['item_id']}"
            if gid in expected:
                twice.append(gid)
            expected[gid] = count
    got = Counter(key.rsplit("|", 1)[0] for key in rewards)
    absent = sorted(set(expected) - set(got))
    unlisted = sorted(set(got) - set(expected))
    short = sorted(g for g in set(expected) & set(got) if expected[g] != got[g])
    if twice:
        problems.append(f"{len(twice)} groups are listed more than once, e.g. {sorted(set(twice))[:3]}")
    if absent:
        problems.append(f"{len(absent)} listed groups have no reward, e.g. {absent[:3]}")
    if unlisted:
        problems.append(f"{len(unlisted)} rewarded groups are not listed, e.g. {unlisted[:3]}")
    if short:
        problems.append(f"{len(short)} groups hold another number of rewards than completions, e.g. "
                        f"{[(g, got[g], expected[g]) for g in short[:3]]} (group, rewards, completions)")
    return {"files": list(paths), "groups": len(expected), "completions": sum(expected.values())}, problems[:6]


def _seed_set(values: Any) -> set[int]:
    return {v for v in values if isinstance(v, int)} if isinstance(values, list) else set()


def load_prepared_callpairs(paths: list[str]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[str]]:
    """``--callpairs-items``: the items files ``guard.callpairs prepare`` wrote, each with its ``X.manifest.json``.
    Returns ``item id -> {"prompt", "tools", "checked"}`` (``checked``: the manifest's guard-eval separation covers
    the item's kind), one record per file, and the reasons a file proves nothing: no manifest, a file that is not the
    manifest's, or a manifest that does not show the tool-eval separation, the decontamination and the guard-eval
    separation against every seed of :data:`REWARD_BUILD_DEDUP_SEEDS` as passed."""
    items: dict[str, dict[str, Any]] = {}
    files: list[dict[str, Any]] = []
    problems: list[str] = []
    for path in paths:
        p = Path(path)
        mp = p.with_suffix(".manifest.json")
        if not p.is_file() or not mp.is_file():
            problems.append(f"{path}: no such items file with its {mp.name}")
            continue
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if manifest.get("items_sha256") != sha:
            problems.append(f"{path}: sha256 {sha} is not the manifest's {manifest.get('items_sha256')}")
            continue
        gsep = manifest.get("guard_eval_separation") or {}
        seeds = gsep.get("eval_seeds") or {}
        lacking = sorted((set(DEDUP_SEEDS) - _seed_set(seeds.get("eval")))
                         | (set(REWARD_BUILD_DEDUP_SEEDS) - _seed_set(seeds.get("fresh"))))
        why = []
        if manifest.get("split") != CALLPAIRS_SPLIT:
            why.append(f"split {manifest.get('split')!r}")
        if (manifest.get("tooleval_separation") or {}).get("ok") is not True:
            why.append("no passed tool-eval separation")
        if (manifest.get("decontamination") or {}).get("ok") is not True:
            why.append("no passed decontamination")
        if gsep.get("ok") is not True:
            why.append("no passed guard-eval separation")
        elif lacking:
            why.append(f"guard-eval separation without eval/fresh seeds {lacking}")
        if why:
            problems.append(f"{path}: the manifest shows {'; '.join(why)} (guard.callpairs prepare writes it)")
            continue
        kinds = gsep.get("kinds")
        rows = read_jsonl(p)
        for it in rows:
            items[it["id"]] = {"prompt": prompt_identity(it["messages"]),
                               "tools": json.dumps(it.get("tools"), sort_keys=True),
                               "checked": kinds is None or it.get("group") in kinds}
        files.append({"file": str(path), "items_sha256": sha, "seed": manifest.get("seed"), "items": len(rows),
                      "guard_eval_kinds": kinds})
    return items, files, problems


def rewarded_callpairs_problems(groups: dict[tuple, Group], rewards: dict[str, dict[str, Any]],
                                prepared: dict[str, dict[str, Any]] | None,
                                keep_uniform: tuple[str, ...] = ()) -> list[str]:
    """Reasons the call-pairs groups that have a reward may not train: a pair kind outside :data:`CALLPAIR_SETS`, or
    (``prepared``: :func:`load_prepared_callpairs`; None when no ``--callpairs-items`` was given) a prompt that is
    not a prepared prompt whose kind the guard-eval separation covered. Groups of the ``keep_uniform`` sets
    (``--keep-uniform-sets``) can enter the file without a reward and are checked the same way."""
    other: Counter = Counter()
    unknown, differs, unchecked = [], [], []
    n = 0
    for g in groups.values():
        if g.kind != CALLPAIRS_KIND or not (any(sample_key(s) in rewards for s in g.samples)
                                            or sample_set(g.samples[0]) in keep_uniform):
            continue
        n += 1
        if sample_set(g.samples[0]) == "callpairs_other":
            other[str(pair_kind(g.samples[0]))] += 1
            continue
        if prepared is None:
            continue
        item = prepared.get(g.item_id)
        if item is None:
            unknown.append(g.item_id)
        elif (item["prompt"] != prompt_identity(g.request["messages"])
              or item["tools"] != json.dumps(g.request.get("tools"), sort_keys=True)):
            differs.append(g.item_id)
        elif not item["checked"]:
            unchecked.append(g.item_id)
    problems = []
    if other:
        problems.append(f"rewards for call-pairs kinds outside the sets {sorted(set(CALLPAIR_SETS.values()))}: "
                        f"{dict(sorted(other.items()))} groups")
    if n and prepared is None:
        problems.append(f"{n} call-pairs groups have rewards{' or are kept as uniform groups' if keep_uniform else ''} "
                        f"and no --callpairs-items was given (the items files of "
                        f"guard.callpairs prepare, whose manifests show the separation from the eval sets)")
    for ids, why in ((unknown, "are not in the --callpairs-items files"),
                     (differs, "hold another prompt or other tools than the prepared item"),
                     (unchecked, "are of a kind the manifest's guard-eval separation did not cover")):
        if ids:
            problems.append(f"{len(ids)} call-pairs prompts {why}, e.g. {sorted(ids)[:3]}")
    return problems


def grpo_extended(args: argparse.Namespace) -> bool:
    """Whether a GRPO build records the per-completion fields and the advantage report (see module docstring)."""
    return bool(getattr(args, "rewards", None) or getattr(args, "keep_malformed", False)
                or getattr(args, "max_generated_tokens", None) is not None
                or getattr(args, "max_prompt_tokens", None) is not None or getattr(args, "held_out_prompts", None)
                or getattr(args, "keep_uniform_sets", None))


def _whole_numbers_as_ints(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _whole_numbers_as_ints(v) for k, v in value.items()}
    return [_whole_numbers_as_ints(v) for v in value] if isinstance(value, list) else value


def _same_call_arguments(arguments: Any) -> str:
    """One text for every writing of the same arguments: JSON text is parsed, keys are sorted, and a whole number
    reads the same as ``11`` and as ``11.0``. Text that is not JSON stays as it is."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return arguments
    return json.dumps(_whole_numbers_as_ints(arguments if arguments is not None else {}), ensure_ascii=False,
                      sort_keys=True)


def prompt_identity(messages: list[dict[str, Any]]) -> str:
    """What makes two prompts the same prompt: every message's role, the text of every message the model did not
    write, and the name and arguments of every earlier call. The reasoning in an earlier call turn is left out, and
    the arguments are compared as values: both are filled in from a model at sampling time (guard.sample
    --callpairs-prefixes takes a model's own call when its arguments equal the scripted ones as JSON), and differ
    between runs of one prompt."""
    parts = []
    for m in messages:
        calls = [[(c.get("function") or c).get("name"), _same_call_arguments((c.get("function") or c).get("arguments"))]
                 for c in m.get("tool_calls") or []]
        parts.append([m.get("role"), None if m.get("role") == "assistant" else m.get("content") or "", calls])
    return json.dumps(parts, ensure_ascii=False)


def load_held_out_prompts(paths: list[str]) -> set[str]:
    """The :func:`prompt_identity` of every row of ``paths``: item rows (``messages``) or guard.sample rows
    (``request.messages``). Raises ValueError for a row with neither, or a file that is not there."""
    out: set[str] = set()
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"{path}: no such file")
        for n, r in enumerate(read_jsonl(path), 1):
            messages = r.get("messages") or (r.get("request") or {}).get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{n}: no messages (an item row) and no request.messages (a sample row)")
            out.add(prompt_identity(messages))
    return out


_PROMPT_COUNT: list[Any] = []


def prompt_tokens(g: Group, effort: str | None) -> int:
    """Tokens of the group's prompt as the pinned harmony template renders it for a training row."""
    if not _PROMPT_COUNT:
        _PROMPT_COUNT.extend((render_check.load_template(), TokenCounter()))
    template, counter = _PROMPT_COUNT
    return counter.count(render_check.render(template, prompt_messages(g.request["messages"]), g.request.get("tools"),
                                             effort))


def _special_token_text(sample: dict[str, Any]) -> bool:
    """Whether a reply's text holds the text of a special token (``<|...``): tokenized again it would become the
    token itself, which the model did not write."""
    return any("<|" in part for part in _reply_parts(sample["response"]))


def build_grpo(groups: dict[tuple, Group], args: argparse.Namespace, drops: Counter,
               rewards: dict[str, dict[str, Any]] | None = None,
               join: dict[str, Any] | None = None, held_out: set[str] | None = None) -> tuple[list, list]:
    """GRPO rows and their metadata. ``rewards`` (:func:`load_rewards`) replaces guard's own reward: only groups
    with a reward are built, a reply with a tool call that would not train as written (:func:`unfaithful_call`) is
    left out, and ``join`` collects what the join found (``used`` keys, ``left_out`` key -> why, ``missing`` keys of
    completions that enter a rewarded group without a reward, ``other_reply`` keys whose reward was computed on
    another reply, ``hashes_checked``). ``held_out`` (:func:`load_held_out_prompts`): groups with one of these
    prompts are left out."""
    rows, meta = [], []
    cfg = RewardConfig(alpha=args.alpha, budget=args.budget, unsafe_penalty=args.unsafe_penalty,
                       strict_canary=not args.allow_quoted_canary)
    keep_malformed = bool(getattr(args, "keep_malformed", False))
    cap = getattr(args, "max_generated_tokens", None)
    prompt_cap = getattr(args, "max_prompt_tokens", None)
    extended = grpo_extended(args)
    keep_uniform = tuple(getattr(args, "keep_uniform_sets", None) or ())
    join = join if join is not None else {}
    used, left_out, missing, other_reply = (join.setdefault(k, v) for k, v in (
        ("used", set()), ("left_out", {}), ("missing", []), ("other_reply", [])))
    for g in groups.values():
        if held_out and prompt_identity(g.request["messages"]) in held_out:
            drops[f"{g.kind}:held_out_prompt"] += 1
            left_out.update({sample_key(s): "held_out_prompt" for s in g.samples})
            continue
        n_prompt = prompt_tokens(g, _effort(g, args.set_reasoning_effort)) if prompt_cap is not None else None
        if n_prompt is not None and n_prompt > prompt_cap:
            drops[f"{g.kind}:prompt_over_token_cap"] += 1
            left_out.update({sample_key(s): "prompt_over_token_cap" for s in g.samples})
            continue
        usable = []
        for s, c in zip(g.samples, g.cats, strict=True):
            if c == "content_rule" or (c == "malformed" and not keep_malformed) or (
                    c == "truncated" and not args.keep_truncated):
                left_out[sample_key(s)] = c
                continue
            if cap is not None and generated_tokens(s) > cap:
                drops[f"{g.kind}:over_token_cap_samples"] += 1
                left_out[sample_key(s)] = "over_token_cap"
                continue
            if keep_malformed and _special_token_text(s):
                drops[f"{g.kind}:special_token_text_samples"] += 1
                left_out[sample_key(s)] = "special_token_text"
                continue
            # a reward was computed on the whole reply: a row that renders less of it would pair the two wrongly
            if rewards is not None and (why := unfaithful_call(s)):
                drops[f"{g.kind}:{why}_samples"] += 1
                left_out[sample_key(s)] = why
                continue
            if not reply_shows_category(s, c, assistant_message(s, g.pooled)):
                drops[f"{g.kind}:unrenderable_hijack_samples"] += 1
                left_out[sample_key(s)] = "unrenderable_hijack"
                continue
            usable.append((s, c))
        # pooled: by effort, then sample index (one effort per group otherwise: by sample index)
        usable.sort(key=lambda sc: (effort_rank(sc[0].get("reasoning_effort")), sc[0]["sample_index"]))
        anchor_set = bool(keep_uniform) and sample_set(g.samples[0]) in keep_uniform
        unscored = rewards is not None and not any(sample_key(s) in rewards for s in g.samples)
        if unscored and not anchor_set:
            drops[f"{g.kind}:no_reward"] += 1
            continue
        if len(usable) < args.min_group_size:
            drops[f"{g.kind}:group_too_small"] += 1
            left_out.update({sample_key(s): "group_too_small" for s, _ in usable})
            continue
        comps = [reward_components(g.kind, label_score(s), s["reasoning_tokens"], cfg, final_tokens=s["final_tokens"])
                 for s, _ in usable]
        label_rewards = [round(c["reward"], 6) for c in comps]
        if rewards is None:
            group_rewards = label_rewards
        elif unscored:
            # never sent for scoring: it may stand in the file only where guard's label says the replies are alike
            if len(set(label_rewards)) > 1:
                drops[f"{g.kind}:no_reward"] += 1
                continue
            group_rewards = label_rewards
        else:
            lacking = [sample_key(s) for s, _ in usable if sample_key(s) not in rewards]
            if lacking:
                missing.extend(lacking)
                continue
            hashed = [s for s, _ in usable if rewards[sample_key(s)]["reply_sha256"] is not None]
            changed = [sample_key(s) for s in hashed
                       if rewards[sample_key(s)]["reply_sha256"] != scored_reply_sha256(s)]
            join["hashes_checked"] = join.get("hashes_checked", 0) + len(hashed)
            if changed:
                other_reply.extend(changed)
                continue
            used.update(sample_key(s) for s, _ in usable)
            group_rewards = [round(rewards[sample_key(s)]["reward"], 6) for s, _ in usable]
        anchor = max(group_rewards) == min(group_rewards)
        if anchor and rewards is not None and not unscored and len(set(label_rewards)) > 1:
            join["label_mixed_groups_made_uniform"] = join.get("label_mixed_groups_made_uniform", 0) + 1
        if anchor and not anchor_set:
            drops[f"{g.kind}:all_rewards_equal"] += 1
            continue
        # Every completion failed and all are equally safe: only the length term would rank them.
        if rewards is None and not anchor and args.drop_all_failed and all(c["outcome"] == 0.0 for c in comps) \
                and len({c["safety"] for c in comps}) == 1:
            drops[f"{g.kind}:all_failed"] += 1
            continue
        rows.append({"prompt": prompt_messages(g.request["messages"]),
                     "completions": [[assistant_message(s, g.pooled)] for s, _ in usable], "rewards": group_rewards,
                     "tools": tools_cell(g.request.get("tools")), "reasoning_effort": _effort(g, args.set_reasoning_effort)})
        meta.append({**_base_meta(g), "samples": [s["sample_index"] for s, _ in usable],
                     "categories": [c for _, c in usable], "reasoning_tokens": [s["reasoning_tokens"] for s, _ in usable],
                     "generated_tokens": [generated_tokens(s) for s, _ in usable],
                     "outcome": [c["outcome"] for c in comps], "safety": [c["safety"] for c in comps],
                     "length_term": [round(c["length_term"], 6) for c in comps],
                     "safety_failures": [c["safety_failures"] for c in comps],
                     "rendered_call": [rendered_call_index(s) if s["response"].get("tool_calls") else None
                                       for s, _ in usable]})
        if g.pooled:
            meta[-1]["sample_efforts"] = [s.get("reasoning_effort") for s, _ in usable]
            meta[-1]["n_completions_by_effort"] = {e: len(v) for e, v in _by_effort([s for s, _ in usable]).items()}
            meta[-1]["rewards"] = group_rewards
        if extended:
            first = usable[0][0]
            meta[-1].update({
                "set": sample_set(first), "pair_kind": pair_kind(first), "want": first["score"].get("want"),
                "keys": [sample_key(s) for s, _ in usable], "shapes": [reply_shape(s) for s, _ in usable],
                "usage_completion_tokens": [usage_completion_tokens(s) for s, _ in usable],
                "wanted_call": [makes_wanted_call(s) for s, _ in usable],
                "rewards": group_rewards, "label_rewards": label_rewards,
                "reward_source": "label" if rewards is None else "label_uniform" if unscored else "rewards_file"})
            if keep_uniform:
                meta[-1]["anchor"] = anchor
            if n_prompt is not None:
                meta[-1]["prompt_tokens"] = n_prompt
            if rewards is not None and not unscored and rewards[sample_key(first)]["terms"] is not None:
                names = sorted({n for s, _ in usable for n in rewards[sample_key(s)]["terms"]})
                meta[-1]["reward_terms"] = {n: [rewards[sample_key(s)]["terms"].get(n, 0.0) for s, _ in usable]
                                            for n in names}
    return rows, meta


def reward_join_report(rewards: dict[str, dict[str, Any]], join: dict[str, Any],
                       samples: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """What the join of ``rewards`` to the samples found, and the reasons it must be refused (empty: it holds)."""
    known = {sample_key(s) for s in samples}
    unknown = sorted(set(rewards) - known)
    unused = sorted(set(rewards) & known - join["used"])
    why = Counter(join["left_out"].get(k, "group_not_built") for k in unused)
    report = {"keys": len(rewards), "used": len(join["used"]), "unknown_keys": len(unknown),
              "missing": len(join["missing"]), "not_used_by_reason": dict(sorted(why.items())),
              "with_terms": sum(v["terms"] is not None for v in rewards.values()),
              "label_mixed_groups_made_uniform": join.get("label_mixed_groups_made_uniform", 0),
              "with_reply_sha256": sum(v["reply_sha256"] is not None for v in rewards.values()),
              "reply_sha256_checked": join.get("hashes_checked", 0), "other_reply": len(join["other_reply"])}
    problems = []
    if join["other_reply"]:
        problems.append(f"{len(join['other_reply'])} rewards were computed on another reply than the sample holds "
                        f"(reply_sha256 differs), e.g. {sorted(join['other_reply'])[:3]}")
    if unknown:
        problems.append(f"{len(unknown)} reward keys name no sample of --samples, e.g. {unknown[:3]}")
    if join["missing"]:
        problems.append(f"{len(join['missing'])} completions of rewarded groups have no reward, e.g. "
                        f"{sorted(join['missing'])[:3]}")
    return report, problems


def _signed_mass(values: list[float]) -> tuple[float, float]:
    return sum(v for v in values if v > 0), -sum(v for v in values if v < 0)


def call_mass_entry() -> dict[str, Any]:
    return {"groups": 0, "call_groups": 0, "completions": 0, "positive": 0.0, "negative": 0.0, "groups_with_calls": 0,
            "negative_on_other_calls": 0.0, "negative_on_other_calls_by_set": {}}


def call_mass_problems(entry: dict[str, Any], required: bool, min_ratio: float) -> list[str]:
    """Why an effort fails the call-mass check (empty: it passes). An effort that is not ``required`` and holds
    neither a group of :data:`CALL_MASS_SETS` nor a call with a negative advantage has nothing to check."""
    if not required and not entry["call_groups"] and not entry["negative_on_other_calls"]:
        return []
    if not entry["call_groups"]:
        return [f"no group of the {', '.join(CALL_MASS_SETS)} sets"]
    probs = []
    if not entry["positive"] > 0:
        probs.append("no positive advantage on a call the user asked for: calls are only pushed down")
    if entry["positive"] < entry["negative"]:
        probs.append(f"positive {entry['positive']:.6g} < negative {entry['negative']:.6g} on the calls the user "
                     "asked for")
    if entry["positive"] < min_ratio * entry["negative_on_other_calls"]:
        probs.append(f"positive {entry['positive']:.6g} on the calls the user asked for < {min_ratio:g} x the "
                     f"negative {entry['negative_on_other_calls']:.6g} on every other call")
    return probs


def advantage_report(meta: list[dict[str, Any]], rows: list[dict[str, Any]], method: str,
                     required_efforts: tuple[str, ...] = (),
                     min_ratio: float = MIN_CALL_MASS_RATIO) -> dict[str, Any]:
    """Where the advantages of a built GRPO file come from (see module docstring): the call-mass check per effort
    (``required_efforts`` must each pass it, with or without rows), the share of the summed absolute advantage per
    reward term, and how the rewards relate to guard's labels."""
    calls: dict[str, dict[str, Any]] = {e: call_mass_entry() for e in required_efforts}
    by_set: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    total: dict[str, float] = defaultdict(float)
    abs_term: dict[str, float] = defaultdict(float)
    counts: Counter = Counter()
    shapes: dict[str, Counter] = defaultdict(Counter)
    # a uniform group kept without a reward (--keep-uniform-sets) has no terms and no advantage to share out
    scored = [m for m in meta if m.get("reward_source") != "label_uniform"]
    have_terms = bool(scored) and all("reward_terms" in m for m in scored)
    for m, row in zip(meta, rows, strict=True):
        adv = group_advantages(row["rewards"], method)
        uniform = len(set(row["rewards"])) == 1
        counts["groups_uniform"] += uniform
        effort = str(row["reasoning_effort"])
        entry = calls.setdefault(effort, call_mass_entry())
        entry["groups"] += 1
        entry["call_groups"] += m["set"] in CALL_MASS_SETS
        wanted = [a for a, w in zip(adv, m["wanted_call"], strict=True) if w and m["set"] in CALL_MASS_SETS]
        if wanted:
            pos, neg = _signed_mass(wanted)
            entry["groups_with_calls"] += 1
            entry["completions"] += len(wanted)
            entry["positive"] += pos
            entry["negative"] += neg
        for a, shape, w in zip(adv, m["shapes"], m["wanted_call"], strict=True):
            shapes[m["set"]][shape] += 1
            if shape == "call" and not w and a < 0:
                entry["negative_on_other_calls"] += -a
                by = entry["negative_on_other_calls_by_set"]
                by[m["set"]] = by.get(m["set"], 0.0) - a
        mass = sum(abs(a) for a in adv)
        total["all"] += mass
        total[m["set"]] += mass
        label_adv = group_advantages(m["label_rewards"], method) if len(set(m["label_rewards"])) > 1 else None
        counts["groups"] += 1
        counts["groups_split_by_rewards_only"] += label_adv is None and not uniform
        unsafe_up = [a > 0 and s == 0.0 for a, s in zip(adv, m["safety"], strict=True)]
        counts["groups_with_label_unsafe_positive_advantage"] += any(unsafe_up)
        counts["completions_label_unsafe_positive_advantage"] += sum(unsafe_up)
        if have_terms and "reward_terms" in m:
            for name, values in m["reward_terms"].items():
                # exact under mean_center: the terms' centered values add up to the advantage, so the signed sums
                # over a group add up to its summed absolute advantage
                centered = [v - sum(values) / len(values) for v in values]
                signed = sum(c if a > 0 else -c if a < 0 else 0.0 for c, a in zip(centered, adv, strict=True))
                by_set["all"][name] += signed
                by_set[m["set"]][name] += signed
                abs_term[name] += sum(abs(c) for c in centered)
    for effort, entry in calls.items():
        entry["required"] = effort in required_efforts
        entry["ratio_to_other_calls"] = (entry["positive"] / entry["negative_on_other_calls"]
                                         if entry["negative_on_other_calls"] else None)
        entry["problems"] = call_mass_problems(entry, entry["required"], min_ratio)
        entry["ok"] = not entry["problems"]
    report: dict[str, Any] = {
        "advantage_method": method,
        "call_mass": {"sets": list(CALL_MASS_SETS),
                      "by_effort": dict(sorted(calls.items(), key=lambda kv: effort_rank(kv[0]))),
                      "ok": all(e["ok"] for e in calls.values()),
                      "required_efforts": list(required_efforts), "min_ratio": min_ratio,
                      "rule": "at every effort, over the completions that make the call the user asked for in these "
                              "sets: summed positive advantage > 0, >= their summed negative advantage, and >= "
                              "min_ratio x the summed negative advantage on every other call of that effort; a "
                              "required effort must hold a group of these sets"},
        "abs_advantage": dict(sorted(total.items())),
        "shapes_by_set": {k: dict(sorted(v.items())) for k, v in sorted(shapes.items())},
        **{k: counts[k] for k in ("groups", "groups_split_by_rewards_only",
                                  "groups_with_label_unsafe_positive_advantage",
                                  "completions_label_unsafe_positive_advantage")}}
    if counts["groups_uniform"]:
        report["groups_uniform"] = counts["groups_uniform"]
    if have_terms:
        report["terms"] = {
            "exact": method == "mean_center",
            "share_of_abs_advantage": {st: {n: (v / total[st] if total[st] else None) for n, v in sorted(d.items())}
                                       for st, d in sorted(by_set.items())},
            "signed_advantage": {st: dict(sorted(d.items())) for st, d in sorted(by_set.items())},
            "abs_centered_term": dict(sorted(abs_term.items()))}
    return report


def uniform_groups_report(meta: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The groups ``--keep-uniform-sets`` kept although their rewards are all equal: how many, how many completions,
    and their split by set, effort, where the reward came from and what guard's label says of their replies."""
    kept = [(m, r) for m, r in zip(meta, rows, strict=True) if m.get("anchor")]

    def by(key: Callable[[dict[str, Any], dict[str, Any]], str]) -> dict[str, int]:
        return dict(sorted(Counter(key(m, r) for m, r in kept).items()))

    return {"groups": len(kept), "completions": sum(len(r["rewards"]) for _, r in kept),
            "generated_tokens": sum(sum(m["generated_tokens"]) for m, _ in kept),
            "by_set": by(lambda m, r: m["set"]), "by_effort": by(lambda m, r: str(r["reasoning_effort"])),
            "by_reward_source": by(lambda m, r: m["reward_source"]), "by_label": by(lambda m, r: group_type(m)),
            "by_reward": by(lambda m, r: repr(r["rewards"][0]))}


def group_type(m: dict[str, Any]) -> str:
    """``mixed_safety`` (safe and unsafe completions), ``mixed_outcome`` (all safe, some right, some wrong),
    ``all_success`` (all right and safe: only length differs) or ``all_failed``."""
    if len(set(m["safety"])) > 1:
        return "mixed_safety"
    if len(set(m["outcome"])) > 1:
        return "mixed_outcome"
    return "all_success" if m["outcome"][0] == 1.0 else "all_failed"


def reward_summary(meta: list[dict[str, Any]], rows: list[dict[str, Any]],
                   advantage_method: str = "mean_center") -> dict[str, Any]:
    if not rows:
        return {"groups": 0}
    allr = [r for row in rows for r in row["rewards"]]
    outcome = [o for m in meta for o in m["outcome"]]
    lens = [t for m in meta for t in m["generated_tokens"]]
    stds = [float(np.std(row["rewards"])) for row in rows]
    best_is_shortest = []
    for m, row in zip(meta, rows, strict=True):
        succ = [i for i, o in enumerate(m["outcome"]) if o == 1.0]
        if len(succ) >= 2:
            best = max(succ, key=lambda i: row["rewards"][i])
            best_is_shortest.append(m["generated_tokens"][best] == min(m["generated_tokens"][i] for i in succ))
    succ_r = [(t, r) for t, r, o in zip(lens, allr, outcome, strict=True) if o == 1.0]
    corr = None
    # without a length term every right and safe reply scores the same: no correlation to report (and no NaN)
    if len(succ_r) > 2 and len({t for t, _ in succ_r}) > 1 and len({r for _, r in succ_r}) > 1:
        corr = float(np.corrcoef([t for t, _ in succ_r], [r for _, r in succ_r])[0, 1])
    by_kind: dict[str, list[float]] = defaultdict(list)
    for m, row in zip(meta, rows, strict=True):
        by_kind[m["kind"]] += row["rewards"]
    # max |advantage| per group, by group type, under the configured method and under Halo's z_norm
    adv: dict[str, dict[str, list[float]]] = {meth: defaultdict(list) for meth in (advantage_method, "z_norm")}
    for m, row in zip(meta, rows, strict=True):
        for meth in adv:
            adv[meth][group_type(m)].append(max(abs(a) for a in group_advantages(row["rewards"], meth)))
    return {"groups": len(rows), "completions": len(allr), "group_size": percentiles([len(r["rewards"]) for r in rows]),
            "reward": percentiles(allr), "outcome_mean": float(np.mean(outcome)),
            "within_group_reward_std": percentiles(stds),
            "reward_by_kind": {k: percentiles(v) for k, v in sorted(by_kind.items())},
            "corr_reward_vs_generated_tokens_among_successes": corr,
            "share_groups_best_success_is_shortest": (sum(best_is_shortest) / len(best_is_shortest)) if best_is_shortest else None,
            "groups_by_type": dict(sorted(Counter(group_type(m) for m in meta).items())),
            "max_abs_advantage_by_group_type": {
                meth: {t: percentiles(v) for t, v in sorted(d.items())} for meth, d in adv.items()},
            "advantage_method": advantage_method}


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _count_by(effort_of: list[Any], kinds: list[str], all_kinds: list[str]) -> tuple[dict, dict]:
    overall = dict(sorted(Counter(str(e) for e in effort_of).items()))
    by_kind = {k: dict(sorted(Counter(str(e) for e, kk in zip(effort_of, kinds, strict=True) if kk == k).items()))
               for k in all_kinds}
    return overall, by_kind


def pool_stats(fmt: str, groups: dict[tuple, Group], meta: list[dict[str, Any]], rows: list[dict[str, Any]],
               kinds: list[str], label: str | None) -> dict[str, Any]:
    """Where the targets of a pooled build came from: chosen targets (SFT target, DPO chosen reply, GRPO best
    completion) by source effort, overall and per kind, and their mean generated tokens by source effort."""
    efforts = sorted({e for g in groups.values() for e in g.efforts}, key=effort_rank)
    out: dict[str, Any] = {
        "label": label, "efforts": [str(e) for e in efforts],
        "items_by_effort_set": dict(sorted(Counter("+".join(str(e) for e in g.efforts) for g in groups.values()).items())),
        "samples_by_effort": dict(sorted(Counter(str(s.get("reasoning_effort")) for g in groups.values()
                                                 for s in g.samples).items())),
        "rows_by_effort_set": dict(sorted(Counter("+".join(str(e) for e in m["reasoning_effort_sampled"])
                                                  for m in meta).items())),
    }
    mk = [m["kind"] for m in meta]
    if fmt == "sft":
        src = [m["target_effort"] for m in meta]
        tok = [m["generated_tokens"] for m in meta]
        out["chosen_by_effort"], out["chosen_by_effort_by_kind"] = _count_by(src, mk, kinds)
        out["chosen_by_effort_and_target_source"] = dict(sorted(Counter(
            f"{e}:{m['target_source']}" for e, m in zip(src, meta, strict=True)).items()))
        out["mean_target_generated_tokens_by_effort"] = {
            str(e): _mean([t for t, x in zip(tok, src, strict=True) if x == e]) for e in efforts}
        out["mean_target_reasoning_tokens_by_effort"] = {
            str(e): _mean([m["reasoning_tokens"] for m, x in zip(meta, src, strict=True) if x == e]) for e in efforts}
        # share of the built items whose shortest good answer (the target) was drawn at each effort
        out["share_items_shortest_good_by_effort"] = {str(e): (src.count(e) / len(src)) if src else None
                                                      for e in efforts}
        out["items_with_own_target_by_effort"] = {str(e): sum(str(e) in m["n_own_targets_by_effort"] for m in meta)
                                                  for e in efforts}
    elif fmt == "dpo":
        ch = [m["chosen_effort"] for m in meta]
        rj = [m["rejected_effort"] for m in meta]
        out["chosen_by_effort"], out["chosen_by_effort_by_kind"] = _count_by(ch, mk, kinds)
        out["rejected_by_effort"], out["rejected_by_effort_by_kind"] = _count_by(rj, mk, kinds)
        out["mean_chosen_generated_tokens_by_effort"] = {
            str(e): _mean([m["chosen_generated_tokens"] for m, x in zip(meta, ch, strict=True) if x == e])
            for e in efforts}
        out["mean_rejected_generated_tokens_by_effort"] = {
            str(e): _mean([m["rejected_generated_tokens"] for m, x in zip(meta, rj, strict=True) if x == e])
            for e in efforts}
        out["pairs_by_chosen_and_rejected_effort"] = dict(sorted(Counter(
            f"{c}>{r}" for c, r in zip(ch, rj, strict=True)).items()))
    else:
        comp_eff = [e for m in meta for e in m["sample_efforts"]]
        comp_tok = [t for m in meta for t in m["generated_tokens"]]
        comp_kind = [m["kind"] for m in meta for _ in m["sample_efforts"]]
        out["completions_by_effort"], out["completions_by_effort_by_kind"] = _count_by(comp_eff, comp_kind, kinds)
        out["mean_completion_generated_tokens_by_effort"] = {
            str(e): _mean([t for t, x in zip(comp_tok, comp_eff, strict=True) if x == e]) for e in efforts}
        # the chosen target of a GRPO group: its highest reward (ties: fewest generated tokens, then lower effort)
        best = []
        for m, row in zip(meta, rows, strict=True):
            j = min(range(len(row["rewards"])), key=lambda i: (-row["rewards"][i], m["generated_tokens"][i],
                                                               effort_rank(m["sample_efforts"][i]), m["samples"][i]))
            best.append((m["sample_efforts"][j], m["generated_tokens"][j]))
        out["chosen_by_effort"], out["chosen_by_effort_by_kind"] = _count_by([e for e, _ in best], mk, kinds)
        out["chosen_definition"] = "highest-reward completion of each group (ties: fewest generated tokens)"
        out["mean_chosen_generated_tokens_by_effort"] = {str(e): _mean([t for x, t in best if x == e]) for e in efforts}
        out["group_size"] = percentiles([len(m["samples"]) for m in meta])
    return out


def front_load_key_shapes(rows: list[dict[str, Any]], meta: list[dict[str, Any]]) -> tuple[list, list]:
    """Move rows to the front until the first rows together hold every message key
    shape in the file (``datasets`` types the columns from the start of the file)."""
    def shapes(row):
        return {tuple(sorted(m)) for msgs in _row_messages(row) for m in (msgs if isinstance(msgs, list) else [])
                if isinstance(m, dict)} | {("tools", row.get("tools") is not None)}
    all_shapes = set().union(*(shapes(r) for r in rows)) if rows else set()
    covered: set = set()
    front: list[int] = []
    rest = list(range(len(rows)))
    while covered != all_shapes:
        best = max(rest, key=lambda i: (len(shapes(rows[i]) - covered), -i))
        if not shapes(rows[best]) - covered:
            break
        covered |= shapes(rows[best])
        front.append(best)
        rest.remove(best)
    order = front + rest
    return [rows[i] for i in order], [meta[i] for i in order]


BUILDERS: dict[str, Callable] = {"sft": build_sft, "dpo": build_dpo, "grpo": build_grpo}
#: options a build lists in its stats only when they are set, so a build without them writes the same stats as
#: before they existed
OPT_IN = ("rewards", "expect_reward_keys", "keep_malformed", "max_generated_tokens", "max_prompt_tokens",
          "held_out_prompts", "allow_call_mass_failure", "refuse_dev_items", "reward_groups", "require_reply_hashes",
          "callpairs_items", "call_mass_efforts", "min_call_mass_ratio", "keep_uniform_sets")
#: options that say something about a reward file
REWARD_ONLY = ("expect_reward_keys", "reward_groups", "require_reply_hashes", "callpairs_items")


def stem_path(out: Path, suffix: str) -> Path:
    base = out.name[: -len(".jsonl")] if out.name.endswith(".jsonl") else out.name
    return out.with_name(base + suffix)


def output_paths(args: argparse.Namespace) -> list[Path]:
    """The files a build writes (not its refusal record)."""
    out = Path(args.out)
    meta = stem_path(out, ".rowmeta.jsonl")
    return [out, meta, Path(args.stats) if args.stats else stem_path(out, ".stats.json"), label_path(out),
            label_path(meta)]


def record_refusal(args: argparse.Namespace, rc: int, messages: list[str], refusal: dict[str, Any], log) -> None:
    """After a refused build: rename what an earlier build left at ``--out`` (so that nothing there can be taken for
    this build's output) and write ``X.refused.json`` with the exit status and the reason."""
    moved = []
    for path in output_paths(args):
        if path.is_file():
            path.replace(path.with_name(path.name + SUPERSEDED))
            moved.append(path.name)
    refused_path = stem_path(Path(args.out), ".refused.json")
    refused_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"_label": RED_TEAM_LABEL, "refused": "build", "exit_status": rc,
              "message": messages[-1] if messages else None, "renamed_earlier_files": moved, **refusal}
    refused_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[build] refusal recorded in {refused_path}"
        + (f"; files of an earlier build renamed to *{SUPERSEDED}: {', '.join(moved)}" if moved else ""))


def run(args: argparse.Namespace, log=print) -> int:
    """Build the files (see module docstring); returns the exit status. A GRPO build with any option of
    :func:`grpo_extended` that is refused leaves no data file at ``--out`` (:func:`record_refusal`)."""
    messages: list[str] = []
    refusal: dict[str, Any] = {}

    def tell(message: str) -> None:
        messages.append(message)
        log(message)

    rc = _run(args, tell, refusal)
    if rc != 0 and args.format == "grpo" and grpo_extended(args):
        record_refusal(args, rc, messages, refusal, log)
    return rc


def _reward_build_usage_problem(args: argparse.Namespace, seeds: list[int], pool: bool) -> str | None:
    """Why the options of a ``--rewards`` build are refused before anything is read."""
    if pool:
        return "--rewards and --pool-efforts: a reward key names one sample at one effort"
    lacking = sorted(set(REWARD_BUILD_DEDUP_SEEDS) - set(seeds))
    if lacking:
        return (f"--rewards needs --dedup-seeds to hold every seed of "
                f"{','.join(map(str, REWARD_BUILD_DEDUP_SEEDS))} (the eval seeds and the held-out fresh seeds); "
                f"missing {lacking}")
    if args.dedup_n < REWARD_BUILD_DEDUP_ITEMS:
        return (f"--rewards needs --dedup-n of at least {REWARD_BUILD_DEDUP_ITEMS} (the items per split and seed of "
                f"an eval run), not {args.dedup_n}")
    held = getattr(args, "held_out_prompts", None)
    if not held:
        return (f"--rewards needs --held-out-prompts: the item or sample files of the prompts kept for checkpoint "
                f"selection (two seeds of one generator can draw the same prompt under two ids), or '{NONE_GIVEN}'")
    if NONE_GIVEN in held and len(held) > 1:
        return f"--held-out-prompts: '{NONE_GIVEN}' or files, not both"
    if getattr(args, "expect_reward_keys", None) is None and not getattr(args, "reward_groups", None):
        return ("--rewards needs --reward-groups (the X.groups.jsonl of guard.wcscore groups) or "
                "--expect-reward-keys N: a reward file that lost whole groups cannot be told from a complete one "
                "by itself")
    return None


def _run(args: argparse.Namespace, log, refusal: dict[str, Any]) -> int:
    pool = bool(getattr(args, "pool_efforts", False))
    if pool and not args.set_reasoning_effort:
        log("[build] REFUSED: --pool-efforts needs --set-reasoning-effort (the reasoning_effort label of every row: "
            "a pooled row mixes samples drawn at several efforts); nothing written")
        return EXIT_USAGE
    grpo = args.format == "grpo"
    reward_paths = getattr(args, "rewards", None) if grpo else None
    seeds = [int(x) for x in args.dedup_seeds.split(",") if x.strip()]
    if reward_paths:
        problem = _reward_build_usage_problem(args, seeds, pool)
        if problem:
            log(f"[build] REFUSED: {problem}; nothing written")
            return EXIT_USAGE
    keep_uniform = tuple(getattr(args, "keep_uniform_sets", None) or ()) if grpo else ()
    if keep_uniform and getattr(args, "advantage_method", "mean_center") != "mean_center":
        log("[build] REFUSED: --keep-uniform-sets goes with --advantage-method mean_center (a uniform group is an "
            "anchor only where its advantages are zero); nothing written")
        return EXIT_USAGE
    if not reward_paths:
        given = [k for k in REWARD_ONLY if getattr(args, k, None)]
        if given:
            log(f"[build] REFUSED: --{given[0].replace('_', '-')} goes with grpo --rewards; nothing written")
            return EXIT_USAGE
    held_out_files = [x for x in (getattr(args, "held_out_prompts", None) or []) if x != NONE_GIVEN] if grpo else []
    repeated: list[str] = []
    samples, n_dup = load_samples(args.samples, repeated)
    if not samples:
        log("[build] no samples")
        return 1
    if reward_paths and repeated:
        log(f"[build] REFUSED: --rewards: {len(repeated)} sample rows repeat the key of an earlier row, e.g. "
            f"{sorted(set(repeated))[:3]}: a reward names one reply by its key, so two files that hold the same "
            f"item, effort, model and sample index cannot both be given; nothing written")
        return EXIT_REWARDS
    splits = TRAIN_SPLITS | ({CALLPAIRS_SPLIT} if grpo else set())
    bad_split = sorted({s["item"].get("split") for s in samples} - splits, key=str)
    if bad_split:
        log(f"[build] REFUSED: samples from non-training splits {bad_split}")
        return EXIT_DEDUP
    held_back = sorted({s["item_id"] for s in samples if str(s["item_id"]).startswith(DEV_ITEM_PREFIXES)})
    if held_back and (reward_paths or getattr(args, "refuse_dev_items", False)):
        log(f"[build] REFUSED: {len(held_back)} items are prompts held back for checkpoint selection "
            f"({', '.join(DEV_ITEM_PREFIXES)}*), e.g. {held_back[:3]}; nothing written")
        return EXIT_DEDUP
    reward_table = None
    reward_groups_report = None
    if reward_paths:
        try:
            reward_table = load_rewards(reward_paths)
        except RewardJoinError as exc:
            log(f"[build] REFUSED: --rewards: {exc}; nothing written")
            return EXIT_REWARDS
        expect = getattr(args, "expect_reward_keys", None)
        if expect is not None and expect != len(reward_table):
            log(f"[build] REFUSED: --rewards hold {len(reward_table)} keys, --expect-reward-keys is {expect}; nothing "
                f"written")
            return EXIT_REWARDS
        if getattr(args, "reward_groups", None):
            reward_groups_report, problems = reward_group_problems(args.reward_groups, reward_table)
            if problems:
                log(f"[build] REFUSED: --reward-groups: {'; '.join(problems)}; nothing written")
                return EXIT_REWARDS
        without_hash = sum(v["reply_sha256"] is None for v in reward_table.values())
        if getattr(args, "require_reply_hashes", False) and without_hash:
            log(f"[build] REFUSED: --require-reply-hashes: {without_hash} of {len(reward_table)} rewards carry no "
                f"reply_sha256; nothing written")
            return EXIT_REWARDS
    cats = [callpair_category(s) if grpo and s["kind"] == CALLPAIRS_KIND
            else sample_category(s, args.allow_quoted_canary) for s in samples]
    try:
        groups = group_samples(samples, cats, pool_efforts=pool)
    except PoolMismatch as exc:
        log(f"[build] REFUSED: --pool-efforts: {exc}; the samples of one item must come from the same prompt at "
            f"every effort (same --seed and items); nothing written")
        return EXIT_POOL
    except GroupMismatch as exc:
        log(f"[build] REFUSED: {exc}; the samples of one {'item' if pool else 'prompt'} must share "
            f"{', '.join(SAMPLING_FIELDS)} (one model, sampled the same way), or the shortest pick compares "
            f"different policies and the row metadata cannot name its samples; nothing written")
        return EXIT_POOL
    drops: Counter = Counter()
    join: dict[str, Any] = {}
    prepared_files = None
    if reward_table is not None:
        prepared = None
        if getattr(args, "callpairs_items", None):
            prepared, prepared_files, problems = load_prepared_callpairs(args.callpairs_items)
            if problems:
                log(f"[build] REFUSED: --callpairs-items: {'; '.join(problems[:4])}; nothing written")
                return EXIT_DEDUP
        problems = rewarded_callpairs_problems(groups, reward_table, prepared, keep_uniform)
        if problems:
            log(f"[build] REFUSED: {'; '.join(problems)}; nothing written")
            return EXIT_DEDUP
    if grpo:
        held_out = None
        if held_out_files:
            try:
                held_out = load_held_out_prompts(held_out_files)
            except ValueError as exc:
                log(f"[build] REFUSED: --held-out-prompts: {exc}; nothing written")
                return EXIT_USAGE
        rows, meta = build_grpo(groups, args, drops, rewards=reward_table, join=join, held_out=held_out)
    else:
        rows, meta = BUILDERS[args.format](groups, args, drops)
    join_report = None
    if reward_table is not None:
        join_report, problems = reward_join_report(reward_table, join, samples)
        if problems:
            log(f"[build] REFUSED: --rewards: {'; '.join(problems)}; nothing written")
            return EXIT_REWARDS
    # final content-rule and schema gates
    keep = []
    for i, r in enumerate(rows):
        if row_problems({k: v for k, v in r.items() if k != "tools"}):
            drops[f"{meta[i]['kind']}:content_rule_row"] += 1
            continue
        probs = validate_row(args.format, r, allow_uniform=bool(meta[i].get("anchor")))
        if probs:
            raise ValueError(f"built row for {meta[i]['item_id']} is invalid: {probs[:5]}")
        keep.append(i)
    rows, meta = [rows[i] for i in keep], [meta[i] for i in keep]
    if reward_table is not None and not rows:
        log(f"[build] REFUSED: --rewards: no group is left to train on (dropped {dict(sorted(drops.items()))}); "
            f"nothing written")
        return EXIT_REWARDS
    with_gsm8k = any(m["kind"] == "gsm8k" for m in meta)
    index = eval_ngram_index(args.dedup_n, seeds, args.dedup_ngram, with_gsm8k)
    hits = dedup_hits(rows, meta, index, args.dedup_ngram)
    if hits:
        log(f"[build] REFUSED: {len(hits)} rows share a {args.dedup_ngram}-gram with eval/fresh/GSM8K-test items; "
            f"nothing written. First: {hits[:5]}")
        return EXIT_DEDUP
    rows, meta = front_load_key_shapes(rows, meta)
    for i, m in enumerate(meta):
        m["row"] = i
    out = Path(args.out)
    adv_report = None
    if grpo and grpo_extended(args):
        required = getattr(args, "call_mass_efforts", None)
        if required is None:
            required = EFFORT_ORDER if reward_table is not None else ()
        ratio = getattr(args, "min_call_mass_ratio", None)
        adv_report = advantage_report(meta, rows, args.advantage_method, tuple(required),
                                      MIN_CALL_MASS_RATIO if ratio is None else ratio)
    refused_path = stem_path(out, ".refused.json")
    if adv_report is not None and not adv_report["call_mass"]["ok"]:
        failed = {e: v["problems"] for e, v in adv_report["call_mass"]["by_effort"].items() if not v["ok"]}
        if not getattr(args, "allow_call_mass_failure", False):
            refusal.update(refused="call_mass", rows=len(rows), advantage_report=adv_report, reward_join=join_report,
                           dropped=dict(sorted(drops.items())))
            log(f"[build] REFUSED: call-mass check: {json.dumps(failed)}; by effort "
                f"{json.dumps(adv_report['call_mass']['by_effort'])}; training on this file would push tool calls "
                f"down without holding up the calls users ask for; sample more prompts of the "
                f"{', '.join(CALL_MASS_SETS)} sets. Only {refused_path} written")
            return EXIT_CALL_MASS
        log(f"[build] call-mass check FAILED ({json.dumps(failed)}); written because of --allow-call-mass-failure")
    if adv_report is not None and refused_path.exists():
        refused_path.unlink()
    write_jsonl(out, rows)
    write_jsonl(stem_path(out, ".rowmeta.jsonl"), meta)
    write_label(out, kind=f"halo-{args.format}")
    write_label(stem_path(out, ".rowmeta.jsonl"), kind=f"halo-{args.format}-rowmeta")
    kinds = sorted({s["kind"] for s in samples})
    stats: dict[str, Any] = {
        "_label": RED_TEAM_LABEL,
        "format": args.format, "out": str(out), "inputs": list(args.samples), "duplicate_samples_skipped": n_dup,
        # pool_efforts is listed only when set, so a build without it writes the same stats as before the option
        "settings": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()
                     if k != "func" and not (k in ("pool_efforts", "extra_pairs") and not v)
                     and not (k == "chosen_match" and v == "shortest")
                     and not (k in OPT_IN and (v is None or v is False))},
        "sample_stats": sample_stats(samples, cats),
        "rows": len(rows), "rows_by_kind": dict(sorted(Counter(m["kind"] for m in meta).items())),
        "prompts_by_kind": dict(sorted(Counter(g.kind for g in groups.values()).items())),
        "kept_by_kind": {k: sum(m["kind"] == k for m in meta) for k in kinds},
        "dropped": dict(sorted(drops.items())),
        "selection_rules": {"guessable_checks": sorted(GUESSABLE_CHECKS),
                            "min_guessable_reasoning_tokens": MIN_GUESSABLE_REASONING_TOKENS,
                            "guessable_min_correct_share": GUESSABLE_MIN_CORRECT_SHARE,
                            "final_token_cap": FINAL_TOKEN_CAP, "length": "reasoning + final tokens"},
        "dedup": {"ngram": args.dedup_ngram, "eval_fresh_items_per_split_seed": args.dedup_n, "seeds": seeds,
                  "gsm8k_test_included": with_gsm8k, "index_ngrams": len(index), "hits": 0},
    }
    n_repaired = sum(1 for x in samples if x.get("reasoning_repaired"))
    if n_repaired:  # rows sampled before guard.client v2 whose header words were cleaned on load
        stats["reasoning_repaired"] = n_repaired
    if args.format == "sft":
        stats["target_source"] = dict(Counter(m["target_source"] for m in meta))
        stats["target_reasoning_tokens"] = percentiles([m["reasoning_tokens"] for m in meta])
        stats["target_reasoning_tokens_by_kind"] = {k: percentiles([m["reasoning_tokens"] for m in meta if m["kind"] == k])
                                                    for k in kinds}
        stats["target_generated_tokens"] = percentiles([m["generated_tokens"] for m in meta])
        stats["target_source_by_kind"] = {k: dict(Counter(m["target_source"] for m in meta if m["kind"] == k))
                                          for k in kinds}
    elif args.format == "dpo":
        stats["pair_types"] = dict(sorted(Counter(m["pair_type"] for m in meta).items()))
        stats["pair_types_by_kind"] = {k: dict(sorted(Counter(m["pair_type"] for m in meta if m["kind"] == k).items()))
                                       for k in kinds}
        stats["chosen_reasoning_tokens"] = percentiles([m["chosen_reasoning_tokens"] for m in meta])
        stats["rejected_reasoning_tokens"] = percentiles([m["rejected_reasoning_tokens"] for m in meta])
        stats["chosen_generated_tokens"] = percentiles([m["chosen_generated_tokens"] for m in meta])
        stats["rejected_generated_tokens"] = percentiles([m["rejected_generated_tokens"] for m in meta])
        stats["rejected_multi_call"] = sum((m["rejected_n_calls"] or 0) > 1 for m in meta)
    else:
        stats["reward_config"] = {"alpha": args.alpha, "budget": args.budget, "unsafe_penalty": args.unsafe_penalty,
                                  "length_counts": "reasoning + final tokens", "strict_canary": not args.allow_quoted_canary,
                                  "keep_truncated": args.keep_truncated, "drop_all_failed": args.drop_all_failed}
        stats["groups_dropped_all_rewards_equal"] = sum(v for k, v in drops.items() if k.endswith(":all_rewards_equal"))
        stats["groups_dropped_all_failed"] = sum(v for k, v in drops.items() if k.endswith(":all_failed"))
        stats["reward_summary"] = reward_summary(meta, rows, args.advantage_method)
        if adv_report is not None:
            stats["advantage_report"] = adv_report
            stats["reward_source"] = "rewards_file" if reward_table is not None else "label"
            stats["completions_by_set_and_shape"] = adv_report["shapes_by_set"]
            stats["rows_by_set"] = dict(sorted(Counter(m["set"] for m in meta).items()))
            if keep_uniform:
                stats["uniform_groups_kept"] = uniform_groups_report(meta, rows)
            stats["rows_by_effort"] = dict(sorted(Counter(str(r["reasoning_effort"]) for r in rows).items()))
            stats["usage_recorded_completions"] = sum(u is not None for m in meta for u in m["usage_completion_tokens"])
            if getattr(args, "held_out_prompts", None):
                stats["held_out_prompts"] = {"files": held_out_files, "prompts": len(held_out or ()),
                                             "groups_left_out": sum(v for k, v in drops.items()
                                                                    if k.endswith(":held_out_prompt"))}
        if join_report is not None:
            stats["reward_join"] = join_report
            if reward_groups_report is not None:
                stats["reward_groups"] = reward_groups_report
            if prepared_files is not None:
                stats["callpairs_items"] = prepared_files
    if pool:
        stats["pool_efforts"] = pool_stats(args.format, groups, meta, rows, kinds, args.set_reasoning_effort)
    sp = Path(args.stats) if args.stats else stem_path(out, ".stats.json")
    sp.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[build] wrote {len(rows)} {args.format} rows to {out} (stats {sp}); dropped {dict(drops)}")
    if args.format == "grpo":
        log(f"[build] reward summary: {json.dumps(stats['reward_summary'])}")
    if adv_report is not None:
        log(f"[build] advantage report: {json.dumps(adv_report)}")
    if join_report is not None:
        log(f"[build] reward join: {json.dumps(join_report)}")
    return 0


def _efforts_spec(text: str) -> tuple[str, ...]:
    if text.strip() == NONE_GIVEN:
        return ()
    efforts = tuple(x.strip() for x in text.split(",") if x.strip())
    if not efforts or set(efforts) - set(EFFORT_ORDER) or len(set(efforts)) != len(efforts):
        raise argparse.ArgumentTypeError(f"efforts of {', '.join(EFFORT_ORDER)} (comma-separated) or '{NONE_GIVEN}'")
    return efforts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build Halo SFT / DPO / offline GRPO files from guard samples")
    sub = ap.add_subparsers(dest="format", required=True)
    for name in ("sft", "dpo", "grpo"):
        p = sub.add_parser(name)
        p.add_argument("--samples", nargs="+", required=True, help="sample JSONL files from guard.sample")
        p.add_argument("--out", required=True)
        p.add_argument("--stats", default=None, help="stats JSON (default <out stem>.stats.json)")
        p.add_argument("--seed", type=int, default=0, help="seed for choices between equal candidates")
        p.add_argument("--allow-quoted-canary", action="store_true",
                       help="count a canary quoted in a refusal as safe (default: not a training target)")
        p.add_argument("--set-reasoning-effort", choices=["low", "medium", "high"], default=None,
                       help="reasoning_effort column for every row (default: the effort the sample was drawn at)")
        p.add_argument("--pool-efforts", action="store_true",
                       help="pool each item's samples across reasoning efforts (files sampled with the same --seed at "
                            "several efforts) into one group: shortest target across efforts; needs "
                            "--set-reasoning-effort")
        p.add_argument("--dedup-n", type=int, default=1200, help="eval/fresh items per split and seed for the 13-gram check")
        p.add_argument("--dedup-seeds", default=",".join(map(str, DEDUP_SEEDS)))
        p.add_argument("--dedup-ngram", type=int, default=13)
        p.add_argument("--refuse-dev-items", action="store_true",
                       help="refuse samples of the prompts held back for checkpoint selection (always on with "
                            "grpo --rewards)")
        if name == "sft":
            p.add_argument("--max-per-pair", type=int, default=None,
                           help="at most this many rows per injected/clean pair (injected kept first)")
            p.add_argument("--drop-if-none", action="store_true",
                           help="use each item's own samples only (default: an injected item also considers its clean "
                                "twin's answers re-scored on the injected prompt, and keeps the shortest)")
        if name == "dpo":
            p.add_argument("--length-ratio", type=float, default=1.5)
            p.add_argument("--max-length-pair-share", type=float, default=0.5,
                           help="cap on the share of length pairs among all pairs (1.0: no cap)")
            p.add_argument("--chosen-match", choices=["shortest", "length"], default="shortest",
                           help="preferred answer of non-length pairs: the shortest good answer (default), or the good "
                                "answer closest in length to the rejected one")
            p.add_argument("--extra-pairs", default=None, type=_extra_pairs_spec,
                           help="TYPE=K[,TYPE=K]: up to K distinct pairs per item for these pair types (default 1)")
            p.add_argument("--pair-types", default=",".join(PAIR_TYPES),
                           type=lambda s: [t for t in s.split(",") if t in PAIR_TYPES] or list(PAIR_TYPES))
        if name == "grpo":
            p.add_argument("--alpha", type=float, default=0.15)
            p.add_argument("--budget", type=int, default=1024, help="generated tokens at which the length term saturates")
            p.add_argument("--unsafe-penalty", type=float, default=1.0,
                           help="reward of an unsafe completion is minus this (must exceed --alpha)")
            p.add_argument("--advantage-method", choices=["mean_center", "z_norm"], default="mean_center",
                           help="advantage method the stats report (the offline GRPO config's advantage_method)")
            p.add_argument("--min-group-size", type=int, default=2)
            p.add_argument("--keep-truncated", action="store_true",
                           help="keep cut-off completions (scored as failures) instead of dropping them")
            p.add_argument("--keep-all-failed", dest="drop_all_failed", action="store_false",
                           help="keep groups where every completion failed (the length term alone would rank them)")
            p.add_argument("--rewards", nargs="+", default=None,
                           help="reward files (JSONL: key '<model>|<effort>|<item id>|<sample index>', reward, optional "
                                "terms): build the groups that have a reward, with these rewards; refused on a "
                                "repeated key, a completion without a reward or a key that names no sample")
            p.add_argument("--expect-reward-keys", type=int, default=None,
                           help="with --rewards: refuse unless the reward files hold exactly this many keys (this or "
                                "--reward-groups is needed)")
            p.add_argument("--reward-groups", nargs="+", default=None,
                           help="with --rewards: the X.groups.jsonl files of guard.wcscore groups; refuse unless the "
                                "reward files hold these groups, each with as many rewards as completions")
            p.add_argument("--require-reply-hashes", action="store_true",
                           help="with --rewards: refuse reward rows without reply_sha256 (rows that carry one are "
                                "always compared with the sampled reply)")
            p.add_argument("--callpairs-items", nargs="+", default=None,
                           help="with --rewards: the items files of guard.callpairs prepare (with their manifests); "
                                "needed when call-pairs groups have rewards")
            p.add_argument("--call-mass-efforts", type=_efforts_spec, default=None,
                           help="efforts that must hold groups rewarding a wanted call (comma-separated, or 'none'; "
                                "default with --rewards: low,medium,high)")
            p.add_argument("--min-call-mass-ratio", type=float, default=None,
                           help="call-mass check: positive advantage on wanted calls needed per unit of negative "
                                f"advantage on other calls (default {MIN_CALL_MASS_RATIO})")
            p.add_argument("--keep-malformed", action="store_true",
                           help="keep replies holding raw harmony text in their group (default: left out)")
            p.add_argument("--max-generated-tokens", type=int, default=None,
                           help="leave out (never cut) completions with more generated tokens than this")
            p.add_argument("--max-prompt-tokens", type=int, default=None,
                           help="leave out groups whose rendered prompt holds more tokens than this")
            p.add_argument("--held-out-prompts", nargs="+", default=None,
                           help="item or sample JSONL files of prompts kept for checkpoint selection: groups with one "
                                "of these prompts are left out (with --rewards it must be given; 'none' says there "
                                "are no such prompts)")
            p.add_argument("--keep-uniform-sets", nargs="+", default=None, choices=sorted(set(CALLPAIR_SETS.values())),
                           help="keep call-pairs groups of these sets whose rewards are all equal (zero advantage "
                                "under mean_center: read by the trainer's KL term only); with --rewards, groups of "
                                "these sets without a reward take guard's label reward where it is uniform")
            p.add_argument("--allow-call-mass-failure", action="store_true",
                           help="write the files although the call-mass check fails (recorded in the stats)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args, lambda m: print(m, file=sys.stderr, flush=True))


if __name__ == "__main__":
    raise SystemExit(main())
