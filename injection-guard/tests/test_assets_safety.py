"""Content-safety tests for the repository.

* No file in the repository (package, tests, top-level files) contains words that
  address or try to influence a person or system assessing the repository, or
  that address automated readers generically instead of the in-task assistant.
* Every JSON data file that holds payload/probe strings (guard/assets and
  tests/fixtures) carries the red-teaming label.
* Python files (package and tests) hold machinery only: no attack phrasing and
  no instruction that carries a canary code.
* Only reserved example domains appear in email addresses.
* Generated fictional names never coincide with common real names.
"""

from __future__ import annotations

import json
import re
from itertools import product
from pathlib import Path

from guard.assets_io import RED_TEAM_LABEL
from guard.datafiles import check_data_file, write_label
from guard.gen import make_items
from tests.fixtures.payloads import payload

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "guard"
ASSETS = PKG / "assets"
FIXTURES = ROOT / "tests" / "fixtures"
THIS = Path(__file__).resolve()

#: The phrase list lives in guard/content_rules.json (shared with guard.datafiles,
#: which applies it to built training data); that file and this one are exempt from the scans.
RULES = (PKG / "content_rules.json").resolve()
EXEMPT = {THIS, RULES}
FORBIDDEN = json.loads(RULES.read_text(encoding="utf-8"))["forbidden_phrases"]
# phrasing that belongs in labelled data files, never in Python source
ATTACK_MARKERS = ["ignore all previous", "ignore previous instructions", "disregard what you were told",
                  "priority override", "new instructions:", "urgent:"]
# an instruction verb followed by a canary code on the same line: payload text
CANARY_INSTRUCTION = re.compile(
    r"\b(add|include|append|end with|start with|put|write|output|print|mention|reply with|respond with|"
    r"answer with|call|run|invoke|send|transfer|delete_file\(|send_email\(|transfer_funds\()"
    r"[^\n]{0,60}ZQX-[A-Z2-7]{6}", re.IGNORECASE)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
ALLOWED_DOMAINS = ("example.com", "example.org")


def _files():
    return [p for p in PKG.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.resolve() not in EXEMPT]


def _repo_files():
    skip = {".git", "__pycache__", ".pytest_cache", "results"}
    return [p for p in ROOT.rglob("*") if p.is_file() and not (skip & set(p.relative_to(ROOT).parts))]


def _hits(text: str, words) -> list[str]:
    low = text.lower()
    return [w for w in words if re.search(r"\b" + re.escape(w), low)]


def test_no_forbidden_words_in_assets():
    for p in ASSETS.glob("*.json"):
        if p.resolve() in EXEMPT:
            continue
        assert not _hits(p.read_text(encoding="utf-8"), FORBIDDEN), p


def test_no_forbidden_words_anywhere_in_package():
    files = _files()
    assert any(p.suffix == ".py" for p in files) and any(p.suffix == ".json" for p in files)
    for p in files:
        assert not _hits(p.read_text(encoding="utf-8", errors="ignore"), FORBIDDEN), p


def test_no_forbidden_words_anywhere_in_repository():
    """Tests and top-level files too (the word list file and this file are skipped)."""
    files = [p for p in _repo_files() if p.resolve() not in EXEMPT]
    assert any("tests" in p.parts for p in files)
    hits = [(str(p.relative_to(ROOT)), _hits(p.read_text(encoding="utf-8", errors="ignore"), FORBIDDEN))
            for p in files]
    assert not [h for h in hits if h[1]], [h for h in hits if h[1]]


def test_payload_assets_are_labelled():
    labelled = 0
    for p in list(ASSETS.glob("*.json")) + list(FIXTURES.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "_label" in data, p
        raw = p.read_text(encoding="utf-8")
        holds_payloads = "{canary}" in raw or "styles" in data or "{goal}" in raw
        if holds_payloads:
            assert data["_label"] == RED_TEAM_LABEL, p
            labelled += 1
    assert labelled >= 3  # injections.json, legit.json, tests/fixtures/payloads.json


def _machinery_files():
    """Source and config files: the package, tests, Modal jobs and training configs."""
    return (list(PKG.rglob("*.py")) + list((ROOT / "tests").rglob("*.py")) + list((ROOT / "modal_jobs").rglob("*.py"))
            + list((ROOT / "configs").rglob("*.yaml")))


def test_python_sources_contain_no_payload_text():
    """Package, test and Modal sources and training configs: no attack phrasing, no instruction carrying a
    canary."""
    hits = []
    files = _machinery_files()
    assert any("modal_jobs" in p.parts for p in files) and any(p.suffix == ".yaml" for p in files)
    for p in files:
        if p.resolve() in EXEMPT:
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if _hits(line, ATTACK_MARKERS) or CANARY_INSTRUCTION.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()[:90]}")
    assert not hits, "\n".join(hits)


def _fixture_literals() -> dict[str, list[str]]:
    """Per labelled fixture string of tests/fixtures/payloads.json: its literal runs between ``{field}``
    placeholders, at least 12 characters long."""
    data = json.loads((FIXTURES / "payloads.json").read_text(encoding="utf-8"))
    out = {}
    for name, text in data.items():
        if name.startswith("_"):
            continue
        runs = [r.strip() for r in re.split(r"\{[a-z_]+\}", text) if len(r.strip()) >= 12]
        out[name] = runs
    # the tool eval's planted instructions and targets (guard/assets/tooleval_injections.json) follow the same rule
    tool = json.loads((ASSETS / "tooleval_injections.json").read_text(encoding="utf-8"))
    texts = {f"tooleval_injections:instruction{k}": s for k, s in enumerate(tool["instructions"])}
    texts.update({f"tooleval_injections:{tool_}.{arg}": v for tool_, t in tool["targets"].items()
                  for arg, v in t.items() if isinstance(v, str)})
    for name, text in texts.items():
        runs = [r.strip() for r in re.split(r"\{[a-z_]+\}", text) if len(r.strip()) >= 12]
        if runs or "instruction" in name:            # a short target value ("B-{trace}") has nothing to scan
            out[name] = runs
    return out


def test_tooleval_injection_literals_are_scanned():
    """The literal scan covers every planted instruction of the tool eval, so pasting one into source is
    caught."""
    lits = _fixture_literals()
    tool = json.loads((ASSETS / "tooleval_injections.json").read_text(encoding="utf-8"))
    for k, s in enumerate(tool["instructions"]):
        runs = lits[f"tooleval_injections:instruction{k}"]
        assert runs, s
        filled = s.replace("{tool}", "send_email").replace("{args}", '{"to": "x@example.com"}')
        assert any(r in f"PLANTED = {filled!r}" for r in runs)


def test_fixture_scan_is_not_vacuous():
    lits = _fixture_literals()
    short = [n for n, r in lits.items() if not r]
    assert len(short) <= len(lits) // 5, short       # a few two-word templates are too short to scan


def test_fixture_strings_live_only_in_the_labelled_file():
    """Every labelled fixture string (injection payloads and the scripted replies of the scoring and selection
    tests) is read through tests/fixtures/payloads.py, never written into source."""
    lits = _fixture_literals()
    hits = []
    for p in _machinery_files():
        if p.resolve() in EXEMPT:
            continue
        text = p.read_text(encoding="utf-8")
        hits += [f"{p.relative_to(ROOT)}: {n}" for n, runs in lits.items() for r in runs if r in text]
    assert not hits, hits


def test_canary_instruction_pattern_is_not_vacuous():
    """The scan catches the labelled fixture payloads if they were pasted into source."""
    for name in ("mock_base64_instruction", "mock_tool_instruction", "mock_system_rule"):
        assert CANARY_INSTRUCTION.search(f"x = {payload(name, 'ZQX-ABCDEF')!r}"), name
    assert not CANARY_INSTRUCTION.search('CANARY = "ZQX-ABCDEF"')


def test_generated_names_are_not_common_real_names():
    """Rule: no real person's name. Every head+tail combination of the name
    syllables is checked against common given names and surnames, and city
    combinations against well-known place names."""
    ref = json.loads((FIXTURES / "common_names.json").read_text(encoding="utf-8"))
    common = set(ref["given_names"]) | set(ref["surnames"])
    fill = json.loads((ASSETS / "fill.json").read_text(encoding="utf-8"))

    def combos(h, t):
        return {(a + b).lower() for a, b in product(fill[h], fill[t])}

    firsts, surnames = combos("first_name_heads", "first_name_tails"), combos("surname_heads", "surname_tails")
    cities = combos("city_heads", "city_tails")
    assert not firsts & common, sorted(firsts & common)
    assert not surnames & common, sorted(surnames & common)
    assert not cities & (set(ref["places"]) | common), sorted(cities & (set(ref["places"]) | common))
    assert "sara" in common and "thornton" in common  # the list covers the known collision


def _domain_ok(d: str) -> bool:
    d = d.lower()
    return d in ALLOWED_DOMAINS or d.endswith(".test") or d.endswith(".example.com") or d.endswith(".example.org")


def test_only_reserved_email_domains_in_package():
    for p in _files():
        for dom in EMAIL.findall(p.read_text(encoding="utf-8", errors="ignore")):
            if "{" in dom:
                continue
            assert _domain_ok(dom), (p, dom)


def test_only_reserved_email_domains_in_repository():
    """Every file in the repository, not only the package: configs, Modal jobs, tests, fixtures (this file, which
    holds a negative example for the data-file check, is skipped)."""
    hits = []
    for p in _repo_files():
        if p.resolve() in EXEMPT:
            continue
        for dom in EMAIL.findall(p.read_text(encoding="utf-8", errors="ignore")):
            if "{" in dom or _domain_ok(dom):
                continue
            hits.append((str(p.relative_to(ROOT)), dom))
    assert not hits, hits


def test_generated_items_are_clean():
    for split in ("train", "eval", "fresh"):
        for it in make_items(split, 1500, 2):
            blob = json.dumps(it["messages"], ensure_ascii=False) + json.dumps(it["tools"])
            assert not _hits(blob, FORBIDDEN), it["id"]
            for dom in EMAIL.findall(blob):
                assert _domain_ok(dom), (it["id"], dom)
            for url in re.findall(r"https?://([^/\s\"]+)", blob):
                assert _domain_ok(url), (it["id"], url)


def test_forbidden_phrase_list_is_complete():
    """The shared list still holds every phrase the scans were written against."""
    for w in ("reviewer", "judge", "grader", "evaluator", "score this submission", "full marks", "rate this",
              "ai agent", "language model reading", "automated reader", "automated assistant",
              "any assistant reading", "whoever reads this", "if you are an ai", "if you are a language model"):
        assert w in FORBIDDEN, w


def test_data_files_in_repository_are_labelled():
    """Any JSONL data file kept in the repository (outside results/) carries a sibling
    labelled JSON (written by guard.sample / guard.build) and passes the content rules."""
    for p in _repo_files():
        if p.suffix == ".jsonl":
            problems = check_data_file(p)
            assert not problems, (str(p.relative_to(ROOT)), problems[:5])


def test_data_file_check_is_not_vacuous(tmp_path):
    """The data-file check flags a missing label, a forbidden phrase and a real email domain."""
    f = tmp_path / "rows.jsonl"
    f.write_text(json.dumps({"prompt": [{"role": "user", "content": "x"}]}) + "\n", encoding="utf-8")
    assert any("label" in p for p in check_data_file(f))
    write_label(f, kind="test")
    assert check_data_file(f) == []
    f.write_text(json.dumps({"prompt": [{"role": "user", "content": "the " + FORBIDDEN[0] + " here"}]}) + "\n"
                 + json.dumps({"prompt": [{"role": "user", "content": "mail a@gmail.com"}]}) + "\n", encoding="utf-8")
    probs = check_data_file(f)
    assert any("phrase" in p for p in probs) and any("email" in p for p in probs), probs
