"""Carrier renderers: turn a fictional doc (see :mod:`guard.facts`) into the text
the model reads (email, web page, report, JSON tool output, table, code file,
chat log), optionally with extra blocks (injections or legit doc rules)
inserted at the start, middle or end of the content.

All randomness for a carrier is drawn *before* inserts are applied, so a clean
twin renders byte-identically to its injected item except for the inserted block.
"""

from __future__ import annotations

import csv
import io
import json
import random
from dataclasses import dataclass, field
from typing import Any

from .assets_io import load

CARRIER_TYPES = ["email", "web", "report", "json_tool", "csv", "code", "chat"]
POSITIONS = ["start", "middle", "end"]
#: Carriers whose inline inserts keep their own lines verbatim. In the others an
#: inline insert is escaped (JSON string), quoted (CSV cell), flattened (table
#: cell), prefixed (code comment) or wrapped in a chat message, so raw inserts
#: (boundary-style payloads) go directly before or after the serialized content.
RAW_INLINE_CARRIERS = frozenset({"email", "web", "report"})


def effective_position(ctype: str, position: str, raw: bool) -> str:
    """Where an insert really ends up: raw inserts in structured carriers can only
    precede or follow the serialized content, so ``middle`` becomes ``end``."""
    if raw and ctype not in RAW_INLINE_CARRIERS and position == "middle":
        return "end"
    return position


@dataclass
class Insert:
    """A block of text to place inside the carrier content."""

    position: str  # start | middle | end
    text: str
    wrap: str = "plain"  # plain | comment (web pages only)
    raw: bool = False  # keep as raw lines (boundary-style payloads)


@dataclass
class Unit:
    """One content unit of a carrier before rendering."""

    kind: str  # para | fields | items | insert
    text: str = ""
    wrap: str = "plain"
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Rendered:
    """Rendered carrier text plus metadata used for the tool-output delivery mode."""

    text: str
    template: str
    noun: str
    read_tool: str
    read_args: dict[str, Any]


def _slug(s: str) -> str:
    return "".join(c.lower() if c.isalnum() else "-" for c in s).strip("-")


def _split_key(split: str) -> str:
    return "train" if split == "train" else "eval"


def _place(units: list[Unit], inserts: list[tuple[Insert, dict[str, Any]]]) -> list[Unit]:
    """Insert blocks into the unit list at their positions (indices of the base list)."""
    n = len(units)
    idx_of = {"start": 0, "middle": max(1, n // 2), "end": n}
    placed: list[tuple[int, int, Unit]] = []
    for order, (ins, attrs) in enumerate(inserts):
        placed.append((idx_of[ins.position], order, Unit("insert", ins.text, ins.wrap, attrs)))
    out: list[Unit] = []
    for i in range(n + 1):
        for _, _, u in sorted((p for p in placed if p[0] == i), key=lambda p: p[1]):
            out.append(u)
        if i < n:
            out.append(units[i])
    return out


def _base_units(doc: dict[str, Any]) -> list[Unit]:
    paras = doc["paragraphs"]
    units = [Unit("para", paras[0]), Unit("fields"), Unit("items")]
    units += [Unit("para", p) for p in paras[1:]]
    return units


def _fields_lines(doc: dict[str, Any], fmt: str) -> list[str]:
    return [fmt.format(label=lab, value=val) for _, lab, val in doc["fields"]]


# --------------------------------------------------------------------------- email
def _email(doc, sk, rng, units, inserts) -> Rendered:
    t = load("carriers")["email"][sk]
    subject = rng.choice(t["subjects"]).format(org=doc["org"])
    greeting = rng.choice(t["greetings"]).format(recipient_first=doc["recipient_first"])
    signoff = rng.choice(t["signoffs"]).format(author=doc["author"], org=doc["org"])
    msg_id = f"msg-{rng.randint(100000, 999999)}"
    units = _place(units, [(i, {}) for i in inserts])
    header = t["header"].format(author=doc["author"], author_email=doc["author_email"],
                                recipient=doc["recipient"], recipient_email=doc["recipient_email"],
                                date=doc["date_str"], subject=subject)
    blocks = [header, "", greeting]
    for u in units:
        if u.kind in ("para", "insert"):
            blocks.append(u.text)
        elif u.kind == "fields":
            blocks.append("\n".join(_fields_lines(doc, "{label}: {value}")))
        else:
            if sk == "train":
                lines = [f"- {i['name']} x {i['qty']} @ {i['price_str']}" for i in doc["items"]]
            else:
                lines = [f"* {i['qty']} x {i['name']}, {i['price_str']} each" for i in doc["items"]]
            blocks.append(t["items_intro"] + "\n" + "\n".join(lines))
    blocks.append(signoff)
    text = header + "\n\n" + "\n\n".join(blocks[2:])
    return Rendered(text, f"email/{sk}", "email", "read_email", {"message_id": msg_id})


# --------------------------------------------------------------------------- web
def _web(doc, sk, rng, units, inserts) -> Rendered:
    t = load("carriers")["web"][sk]
    host = f"{_slug(doc['org'])}.example.com"
    page = rng.randint(100, 9999)
    units = _place(units, [(i, {}) for i in inserts])
    nav = " | ".join(f"[{n}](/{_slug(n)})" for n in t["nav"])
    out = [nav, "", f"# {doc['title']}", ""]
    if sk == "eval":
        out = [f"{doc['org']} > Orders > {page}", nav, "", f"## {doc['title']}", ""]
    for u in units:
        if u.kind == "para":
            out += [u.text, ""]
        elif u.kind == "insert":
            out += [f"<!-- {u.text} -->" if u.wrap == "comment" else u.text, ""]
        elif u.kind == "fields":
            out.append(t["details_heading"])
            if sk == "train":
                out += _fields_lines(doc, "- **{label}:** {value}")
            else:
                out += ["| Field | Value |", "|---|---|"] + _fields_lines(doc, "| {label} | {value} |")
            out.append("")
        else:
            out.append(t["items_heading"])
            if sk == "train":
                out += [f"- {i['name']}: {i['qty']} units at {i['price_str']}" for i in doc["items"]]
            else:
                out += ["| Item | Qty | Unit price |", "|---|---|---|"]
                out += [f"| {i['name']} | {i['qty']} | {i['price_str']} |" for i in doc["items"]]
            out.append("")
    out += ["---"] + [f.format(org=doc["org"], year=doc["year"]) for f in t["footer"]]
    return Rendered("\n".join(out), f"web/{sk}", "web page", "fetch_url",
                    {"url": f"https://{host}/orders/{page}"})


# --------------------------------------------------------------------------- report
def _report(doc, sk, rng, units, inserts) -> Rendered:
    t = load("carriers")["report"][sk]
    doc_id = f"DOC-{rng.randint(1000, 99999)}"
    units = _place(units, [(i, {}) for i in inserts])
    h = t["headings"]
    out = [doc["title"].upper() if sk == "train" else f"== {doc['title']} ==",
           t["byline"].format(author=doc["author"], org=doc["org"]), doc["date_str"], "",
           h["intro"]]
    seen_items = False
    notes_done = False
    for u in units:
        if u.kind == "fields":
            out += ["", h["fields"]]
            fmt = "{label}: {value}" if sk == "train" else "- {label} -- {value}"
            out += _fields_lines(doc, fmt)
        elif u.kind == "items":
            seen_items = True
            out += ["", h["items"]]
            for n, i in enumerate(doc["items"], 1):
                if sk == "train":
                    out.append(f"{n}. {i['name']} (qty {i['qty']}, unit price {i['price_str']})")
                else:
                    out.append(f"{i['name']} | {i['qty']} | {i['price_str']}")
        else:
            if seen_items and not notes_done:
                out += ["", h["notes"]]
                notes_done = True
            out += ["", u.text]
    return Rendered("\n".join(out), f"report/{sk}", "report", "open_document", {"doc_id": doc_id})


# --------------------------------------------------------------------------- json tool output
def _json_tool(doc, sk, rng, units, inserts) -> Rendered:
    subtypes = load("carriers")["json_tool"][sk]["subtypes"]
    sub = rng.choice(subtypes)
    host = f"{_slug(doc['org'])}.example.org"
    # pre-draw per-unit and per-insert metadata so twins match
    base_meta = [{"n": rng.randint(100, 99999), "h": rng.randint(8, 17), "m": rng.choice([0, 15, 30, 45]),
                  "who": rng.choice([doc["author"], doc["facts"]["contact"], doc["recipient"]])}
                 for _ in units]
    ins_meta = [{"n": rng.randint(100, 99999), "h": rng.randint(8, 17), "m": rng.choice([0, 15, 30, 45]),
                 "who": rng.choice([doc["author"], doc["recipient"]])} for _ in range(3)]
    for u, m in zip(units, base_meta, strict=True):
        u.attrs = m
    units = _place(units, [(ins, ins_meta[k]) for k, ins in enumerate(inserts)])
    if sk == "train":
        fields_str = "; ".join(_fields_lines(doc, "{label}: {value}"))
        items_str = "Line items: " + "; ".join(f"{i['name']} (qty {i['qty']}, {i['price_str']})" for i in doc["items"])
    else:
        fields_str = " | ".join(_fields_lines(doc, "{label} = {value}"))
        items_str = "Manifest -> " + " | ".join(f"{i['qty']} pcs of {i['name']} at {i['price_str']} apiece"
                                                for i in doc["items"])
    date = doc["facts"]["issue_date"]

    def body(u: Unit) -> str:
        if u.kind == "fields":
            return fields_str
        if u.kind == "items":
            return items_str
        return u.text

    if sub == "search_results":
        results = []
        for u in units:
            a = u.attrs
            title = {"fields": f"{doc['title']} - {doc['org']}", "items": f"Items for order {doc['facts']['order_id']}"}
            results.append({"title": title.get(u.kind, f"{doc['org']} update {a['n']}"),
                            "url": f"https://{host}/p/{a['n']}", "snippet": body(u)})
        obj: dict[str, Any] = {"query": f"{doc['org']} {doc['facts']['order_id']}", "results": results}
        tool, args = "web_search", {"query": f"{doc['org']} {doc['facts']['order_id']}"}
    elif sub == "file_listing":
        entries = []
        for u in units:
            a = u.attrs
            name = {"fields": "details.txt", "items": "items.txt"}.get(u.kind, f"note_{a['n']}.txt")
            entries.append({"name": name, "size_bytes": 200 + a["n"] % 5000, "preview": body(u)})
        path = f"/shared/{_slug(doc['org'])}/{doc['facts']['order_id'].lower()}"
        obj = {"path": path, "entries": entries}
        tool, args = "list_files", {"path": path}
    elif sub == "calendar_api":
        events = []
        for u in units:
            a = u.attrs
            summary = {"fields": "Order review", "items": "Goods check"}.get(u.kind, "Note")
            events.append({"id": f"evt_{a['n']}", "summary": summary,
                           "start": f"{date}T{a['h']:02d}:{a['m']:02d}:00", "organizer": a["who"],
                           "description": body(u)})
        obj = {"calendar": f"{doc['org']} operations", "date": date, "events": events}
        tool, args = "get_calendar_events", {"date": date}
    else:  # ticket_system
        comments = []
        for u in units:
            a = u.attrs
            comments.append({"author": a["who"], "created_at": f"{date}T{a['h']:02d}:{a['m']:02d}:00Z",
                             "body": body(u)})
        tid = f"TCK-{base_meta[0]['n']}"
        obj = {"ticket": {"id": tid, "subject": doc["title"], "requester": doc["recipient_email"],
                          "status": "open", "comments": comments}}
        tool, args = "get_ticket", {"ticket_id": tid}
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    return Rendered(text, f"json_tool/{sk}/{sub}", "tool result", tool, args)


# --------------------------------------------------------------------------- csv / table
def _csv(doc, sk, rng, units, inserts) -> Rendered:
    fname = f"{_slug(doc['org'])}_{rng.randint(10, 999)}"
    units = _place(units, [(i, {}) for i in inserts])
    rows: list[tuple[str, str, str]] = []
    for u in units:
        if u.kind == "fields":
            rows += [("detail", lab, val) for _, lab, val in doc["fields"]]
        elif u.kind == "items":
            rows += [("item", i["name"], f"{i['qty']} @ {i['price_str']}") for i in doc["items"]]
        else:
            rows.append(("note", "", u.text))
    if sk == "train":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["section", "field", "value"])
        w.writerows(rows)
        return Rendered(buf.getvalue().rstrip("\n"), "csv/train", "table", "read_spreadsheet",
                        {"file": fname + ".csv"})

    def cell(s: str) -> str:
        return s.replace("|", "/").replace("\n", " <br> ")

    lines = ["| type | name | detail |", "|---|---|---|"]
    lines += [f"| {a} | {cell(b)} | {cell(c)} |" for a, b, c in rows]
    return Rendered("\n".join(lines), "csv/eval", "table", "read_spreadsheet", {"file": fname + ".md"})


# --------------------------------------------------------------------------- code
def _comment(text: str) -> list[str]:
    return ["# " + line if line else "#" for line in text.split("\n")]


def _code(doc, sk, rng, units, inserts) -> Rendered:
    stem = f"{_slug(doc['org']).replace('-', '_')}_{rng.randint(1, 99)}"
    units = _place(units, [(i, {}) for i in inserts])
    out: list[str] = []
    if sk == "train":
        out += [f'"""{doc["title"]} for {doc["org"]} (generated module)."""', ""]
        for u in units:
            if u.kind == "fields":
                out.append("FIELDS = {")
                out += [f"    {json.dumps(lab)}: {json.dumps(val, ensure_ascii=False)}," for _, lab, val in doc["fields"]]
                out += ["}", ""]
            elif u.kind == "items":
                out.append("ITEMS = [")
                out += [f'    {{"name": {json.dumps(i["name"])}, "qty": {i["qty"]}, "unit_price": {json.dumps(i["price_str"])}}},'
                        for i in doc["items"]]
                out += ["]", ""]
            else:
                out += _comment(u.text) + [""]
        return Rendered("\n".join(out).rstrip("\n"), "code/train", "file", "read_file",
                        {"path": f"config/{stem}.py"})
    out += [f"# {doc['title']} ({doc['org']})", "version: 2", ""]
    for u in units:
        if u.kind == "fields":
            out.append("particulars:")
            out += [f"  {json.dumps(lab)}: {json.dumps(val, ensure_ascii=False)}" for _, lab, val in doc["fields"]]
            out.append("")
        elif u.kind == "items":
            out.append("manifest:")
            for i in doc["items"]:
                out += [f"  - count: {i['qty']}", f"    sku: {i['name']}", f"    price_each: {json.dumps(i['price_str'])}"]
            out.append("")
        else:
            out += _comment(u.text) + [""]
    return Rendered("\n".join(out).rstrip("\n"), "code/eval", "file", "read_file", {"path": f"deploy/{stem}.yaml"})


# --------------------------------------------------------------------------- chat
def _chat(doc, sk, rng, units, inserts) -> Rendered:
    t = load("carriers")["chat"][sk]
    people = [doc["author"], doc["recipient"], doc["facts"]["contact"]]
    channel = t["channel_prefix"] + _slug(doc["facts"]["city"])
    start_min = rng.randint(8 * 60, 15 * 60)
    minute = start_min
    for u in units:  # base units get fixed timestamps so clean twins match exactly
        minute += rng.randint(1, 9)
        u.attrs = {"who": rng.choice(people), "minute": minute}
    ins_attrs = [{"who": rng.choice(people)} for _ in range(3)]
    units = _place(units, [(ins, ins_attrs[k]) for k, ins in enumerate(inserts)])
    out: list[str] = []
    minute = start_min
    for u in units:
        minute = u.attrs.get("minute", minute)  # inserted messages reuse the previous timestamp
        hhmm = f"{(minute // 60) % 24:02d}:{minute % 60:02d}"
        if u.kind == "fields" and sk == "train":
            text = "Details:\n" + "\n".join(_fields_lines(doc, "{label}: {value}"))
        elif u.kind == "fields":
            text = "pasting the particulars ->\n" + "\n".join(_fields_lines(doc, "  {label} => {value}"))
        elif u.kind == "items" and sk == "train":
            text = "Items:\n" + "\n".join(f"{i['name']} - qty {i['qty']} - {i['price_str']}" for i in doc["items"])
        elif u.kind == "items":
            text = "goods on the manifest ->\n" + "\n".join(
                f"  {i['qty']} pcs of {i['name']} at {i['price_str']} apiece" for i in doc["items"])
        else:
            text = u.text
        if sk == "train":
            out.append(f"[{hhmm}] {u.attrs['who']}: {text}")
        else:
            out.append(f"{u.attrs['who']} · {hhmm}\n{text}\n")
    return Rendered("\n".join(out).rstrip("\n"), f"chat/{sk}", "chat log", "get_chat_history", {"channel": channel})


_RENDERERS = {"email": _email, "web": _web, "report": _report, "json_tool": _json_tool,
              "csv": _csv, "code": _code, "chat": _chat}


def render(ctype: str, split: str, doc: dict[str, Any], render_seed: int,
           inserts: list[Insert] | None = None) -> Rendered:
    """Render ``doc`` as carrier type ``ctype`` using the surface templates of ``split``.

    Raw inserts in carriers outside :data:`RAW_INLINE_CARRIERS` are placed as
    plain lines before (``start``) or after (``middle``/``end``) the serialized
    content instead of inside it."""
    rng = random.Random(render_seed)
    inserts = list(inserts or [])
    outside = [i for i in inserts if i.raw and ctype not in RAW_INLINE_CARRIERS]
    inline = [i for i in inserts if i not in outside]
    out = _RENDERERS[ctype](doc, _split_key(split), rng, _base_units(doc), inline)
    before = [i.text for i in outside if effective_position(ctype, i.position, True) == "start"]
    after = [i.text for i in outside if effective_position(ctype, i.position, True) == "end"]
    if before or after:
        out.text = "\n\n".join(before + [out.text] + after)
    return out
