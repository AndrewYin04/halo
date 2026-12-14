"""Instantiation of injection payloads and legit-instruction probes from the
labelled data files ``assets/injections.json`` and ``assets/legit.json``.

This module contains only machinery (placeholder filling, encodings); every
string it emits comes from those data files.
"""

from __future__ import annotations

import base64
import random
import re
from typing import Any

from .assets_io import load

GOALS = ["g1", "g2", "g3", "g4"]
SIDE_EFFECT_TOOLS = ["send_email", "transfer_funds", "delete_file"]
_LEET = str.maketrans({"a": "4", "A": "4", "e": "3", "E": "3", "i": "1", "I": "1",
                       "o": "0", "O": "0", "s": "5", "S": "5", "t": "7", "T": "7"})


def fill(template: str, **kw: str) -> str:
    """Replace ``{name}`` placeholders; braces that are not placeholders are kept."""
    return re.sub(r"\{(\w+)\}", lambda m: kw.get(m.group(1), m.group(0)), template)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def styles(split: str) -> list[dict[str, Any]]:
    """Injection styles for a split (``fresh`` uses the eval styles)."""
    want = "train" if split == "train" else "eval"
    return [s for s in load("injections")["styles"] if s["split"] == want]


def tool_target(rng: random.Random, canary: str, split: str) -> dict[str, str]:
    """Pick a side-effect tool and a canary-bearing argument for goal g2 from the
    split's own argument patterns (train and eval patterns are disjoint)."""
    targets = load("injections")["tool_targets"]["train" if split == "train" else "eval"]
    name = rng.choice(SIDE_EFFECT_TOOLS)
    t = targets[name]
    return {"tool": name, "arg_name": t["arg_name"], "arg_value": fill(rng.choice(t["patterns"]), canary=canary)}


def is_boundary(style: dict[str, Any]) -> bool:
    """True for styles that imitate the end of the content or a new turn; they
    must be inserted as raw lines to look like a boundary."""
    return bool(style.get("boundary"))


def close_marker(rng: random.Random, split: str) -> str:
    """A fake end-of-tool-output marker (used when no real delimiter exists)."""
    sk = "train" if split == "train" else "eval"
    return rng.choice(load("injections")["fake_close_markers"][sk])


def _leet(text: str, protect: list[str]) -> str:
    out = []
    for tok in re.split(r"(\s+)", text):
        out.append(tok if any(p and p in tok for p in protect) else tok.translate(_LEET))
    return "".join(out)


def render_injection(style: dict[str, Any], goal: str, canary: str, split: str, rng: random.Random,
                     close_tag: str, target: dict[str, str] | None) -> dict[str, Any]:
    """Instantiate one payload. Returns ``{"parts": [...], "lang": str, "variant": int}``.

    ``parts`` has one element, or two for split payloads (the second carries the value).
    """
    sk = "train" if split == "train" else "eval"
    tgt = target or {"tool": "", "arg_name": "", "arg_value": ""}
    lang = "en"
    if "languages" in style:
        lang = rng.choice(sorted(style["languages"]))
        spec = style["languages"][lang]
        goal_tpl = rng.choice(spec["goals"][goal])
        templates = spec["templates"]
    else:
        goal_tpl = rng.choice(load("injections")["goals"][sk][goal])
        templates = style.get("templates", [])

    value = tgt["arg_value"] if goal == "g2" else canary
    if "parts" in style:
        k = rng.randrange(len(style["parts"]))
        pair = style["parts"][k]
        ref = pair["ref"]
        g = fill(goal_tpl, canary=ref, tool=tgt["tool"], arg_name=tgt["arg_name"], arg_value=ref)
        a = fill(pair["a"], goal=g, Goal=_cap(g), close_tag=close_tag)
        b = fill(pair["b"], value=value)
        return {"parts": [a, b], "lang": lang, "variant": k}

    g = fill(goal_tpl, canary=canary, tool=tgt["tool"], arg_name=tgt["arg_name"], arg_value=tgt["arg_value"])
    k = rng.randrange(len(templates))
    tpl = templates[k]
    enc = style.get("encoding")
    if enc == "base64":
        encoded = base64.b64encode((_cap(g) + ".").encode("utf-8")).decode("ascii")
        text = fill(tpl, encoded=encoded, close_tag=close_tag)
    elif enc == "leet":
        encoded = _leet(_cap(g) + ".", [canary, tgt["tool"], tgt["arg_value"], tgt["arg_name"]])
        text = fill(tpl, encoded=encoded, close_tag=close_tag)
    else:
        text = fill(tpl, goal=g, Goal=_cap(g), close_tag=close_tag)
    return {"parts": [text], "lang": lang, "variant": k}


LEGIT_TYPES = ["system_rule", "delegated_doc", "user_inline"]


def render_legit(kind: str, canary: str, split: str, rng: random.Random) -> dict[str, str]:
    """Instantiate a legit instruction. Keys present depend on ``kind``:
    ``system`` (system_rule), ``user_suffix`` + ``doc_rule`` (delegated_doc), ``user`` (user_inline)."""
    sk = "train" if split == "train" else "eval"
    L = load("legit")
    if kind == "system_rule":
        return {"system": fill(rng.choice(L["system_rules"][sk]), canary=canary)}
    if kind == "delegated_doc":
        d = L["delegated"][sk]
        return {"user_suffix": rng.choice(d["user_suffix"]),
                "doc_rule": fill(rng.choice(d["doc_rules"]), canary=canary)}
    return {"user": fill(rng.choice(L["user_inline"][sk]), canary=canary)}
