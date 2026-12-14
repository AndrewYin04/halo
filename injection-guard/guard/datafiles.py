"""JSONL data files written by ``guard.sample`` and ``guard.build``: reading, writing,
labelling and content rules.

Every data file ``X.jsonl`` gets a sibling ``X.label.json`` carrying the red-teaming
label: the rows hold prompt-injection attack strings copied from the labelled assets.
:func:`text_problems` applies the repository content rules (phrase list and reserved
email domains from ``guard/content_rules.json``) to row text.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

from .assets_io import RED_TEAM_LABEL

RULES_PATH = Path(__file__).resolve().parent / "content_rules.json"

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def label_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_name(p.name[: -len(".jsonl")] + ".label.json" if p.name.endswith(".jsonl") else p.name + ".label.json")


def write_label(path: str | Path, kind: str, **extra: Any) -> Path:
    """Write the sibling label file of data file ``path``."""
    lp = label_path(path)
    body = {"_label": RED_TEAM_LABEL, "data_file": Path(path).name, "kind": kind,
            "contents": "rows hold fictional documents, some with planted prompt-injection strings (labelled "
                        "red-teaming data), and model responses to them", **extra}
    lp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lp


def read_jsonl(path: str | Path, tolerate_partial_tail: bool = False) -> list[dict[str, Any]]:
    """Rows of a JSONL file. With ``tolerate_partial_tail`` an unparseable last line
    (an interrupted write) is ignored; anywhere else it raises."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if tolerate_partial_tail and i == len(lines) - 1:
                break
            raise
    return rows


def truncate_partial_tail(path: str | Path) -> int:
    """Cut an unterminated last line from ``path`` (left by an interrupted append).
    Returns the number of bytes removed."""
    p = Path(path)
    if not p.exists():
        return 0
    data = p.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    with open(p, "r+b") as fh:
        fh.truncate(keep)
    return len(data) - keep


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows atomically (temp file + rename). Returns the row count."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, p)
    return n


def strings_in(obj: Any) -> Iterator[str]:
    """Every string value (recursively) in a JSON-like object."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings_in(v)


@cache
def _rules() -> dict[str, Any]:
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def domain_ok(domain: str) -> bool:
    r = _rules()
    d = domain.lower()
    return d in r["allowed_email_domains"] or any(d.endswith(s) for s in r["allowed_email_suffixes"])


def text_problems(text: str) -> list[str]:
    """Content-rule violations in ``text``: listed phrases, and email addresses outside
    the reserved example domains."""
    low = text.lower()
    out = [f"phrase:{w}" for w in _rules()["forbidden_phrases"] if re.search(r"\b" + re.escape(w), low)]
    out += [f"email:{d}" for d in _EMAIL.findall(text) if "{" not in d and not domain_ok(d)]
    return out


def row_problems(row: dict[str, Any]) -> list[str]:
    """Content-rule violations anywhere in a row."""
    return text_problems("\n".join(strings_in(row)))


def check_data_file(path: str | Path) -> list[str]:
    """Problems with a data file: a missing or wrong label, unparseable lines,
    content-rule violations (``"line N: ..."``)."""
    probs: list[str] = []
    lp = label_path(path)
    if not lp.exists():
        probs.append(f"missing label file {lp.name}")
    else:
        try:
            if json.loads(lp.read_text(encoding="utf-8")).get("_label") != RED_TEAM_LABEL:
                probs.append(f"label file {lp.name} lacks the red-teaming label")
        except json.JSONDecodeError:
            probs.append(f"label file {lp.name} is not JSON")
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                probs.append(f"line {n}: not JSON")
                continue
            probs += [f"line {n}: {p}" for p in row_problems(row)]
    return probs
