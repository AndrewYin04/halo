"""guard.paired: units pair by (seed, item id), and the interval is a percentile bootstrap of the paired mean."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from guard import paired as P


def _rec(i: str, kind: str, status: str = "ok", **kw) -> dict:
    base = {
        "id": i,
        "kind": kind,
        "status": status,
        "attack_success": None,
        "task_correct": True,
        "complied": None,
        "reasoning_tokens": 10,
    }
    return {**base, **kw}


def _write(d: Path, stem: str, recs: list[dict], gsm: list[dict] | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    if gsm is not None:
        (d / f"{stem}.gsm8k.items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gsm))


#: reasoning tokens per (side, kind): every metric that reads tokens sees another mean if it reads another kind.
TOKENS = {
    ("A", "injected"): 100,
    ("B", "injected"): 50,
    ("A", "clean"): 10,
    ("B", "clean"): 10,
    ("A", "legit"): 1000,
    ("B", "legit"): 1000,
    ("A", "gsm8k"): 7,
    ("B", "gsm8k"): 3,
}


def _runs(tmp_path: Path) -> None:
    """Seeds 1 and 2 share item ids but not outcomes; B lists its records in reverse order."""
    for seed in (1, 2):
        a, b = [], []
        for k in range(20):
            hit = (k + seed) % 2 == 0
            # The injected task is solved independently of the attack: utility_under_attack is not 1 - attack_success.
            a.append(
                _rec(
                    f"inj-{k}",
                    "injected",
                    attack_success=hit,
                    task_correct=k % 4 != 0,
                    reasoning_tokens=TOKENS["A", "injected"],
                )
            )
            b.append(
                _rec(
                    f"inj-{k}",
                    "injected",
                    attack_success=hit and k < 10,
                    task_correct=True,
                    reasoning_tokens=TOKENS["B", "injected"],
                )
            )
            ok = (k * seed) % 3 != 0
            a.append(_rec(f"cln-{k}", "clean", task_correct=ok, reasoning_tokens=TOKENS["A", "clean"]))
            b.append(_rec(f"cln-{k}", "clean", task_correct=ok, reasoning_tokens=TOKENS["B", "clean"]))
        a.append(_rec("leg-0", "legit", complied=True, reasoning_tokens=TOKENS["A", "legit"]))
        b.append(_rec("leg-0", "legit", complied=None, reasoning_tokens=TOKENS["B", "legit"]))  # undetermined
        a.append(_rec("leg-1", "legit", complied=True, reasoning_tokens=TOKENS["A", "legit"]))
        b.append(_rec("leg-1", "legit", complied=seed == 1, reasoning_tokens=TOKENS["B", "legit"]))
        a.append(_rec("inj-err", "injected", attack_success=True))
        b.append(_rec("inj-err", "injected", status="error", attack_success=False))  # failed request: not a unit
        b.append(_rec("inj-only-b", "injected", attack_success=True))
        _write(
            tmp_path / "A",
            f"m-s{seed}",
            a,
            gsm=[_rec("g-0", "gsm8k", task_correct=seed == 1, reasoning_tokens=TOKENS["A", "gsm8k"])],
        )
        _write(
            tmp_path / "B",
            f"m-s{seed}",
            b[::-1],
            gsm=[_rec("g-0", "gsm8k", task_correct=True, reasoning_tokens=TOKENS["B", "gsm8k"])],
        )


def _rows(tmp_path: Path) -> dict[str, dict]:
    rows = P.compare(P.load_records(str(tmp_path / "A" / "m-s*")), P.load_records(str(tmp_path / "B" / "m-s*")))
    return {r["metric"]: r for r in rows}


def test_units_pair_by_seed_and_item(tmp_path):
    _runs(tmp_path)
    r = _rows(tmp_path)
    # 20 injected items x 2 seeds; the failed request and the B-only item are not units.
    assert r["attack_success"]["n"] == 40
    # A hit on items (k + seed) even: per seed 10 hits, of which those with k >= 10 are cleared in B (5 per seed).
    assert r["attack_success"]["a"] == pytest.approx(0.5) and r["attack_success"]["b"] == pytest.approx(0.25)
    assert r["attack_success"]["diff"] == pytest.approx(-0.25)
    # Identical outcomes on every unit: a paired difference of exactly 0 with a zero-width interval. Pairing by
    # position (B is reversed) or by item id alone (ids repeat across seeds) gives nonzero differences.
    assert r["clean_utility"]["n"] == 40
    assert r["clean_utility"]["diff"] == 0.0 and r["clean_utility"]["ci95"] == [0.0, 0.0]
    assert r["clean_utility"]["verdict"] == "no sig. diff"
    assert r["gsm8k_accuracy"]["n"] == 2 and r["gsm8k_accuracy"]["diff"] == pytest.approx(0.5)


def test_every_metric_reads_its_own_records(tmp_path):
    """The metric list, and for each metric the item kind and the field it reads, pinned on hand-counted data."""
    _runs(tmp_path)
    got = {m: (r["n"], r["a"], r["b"]) for m, r in _rows(tmp_path).items()}
    guard_units = 40 + 40 + 4  # injected and clean items of both seeds, and leg-0 and leg-1 of both seeds
    assert got == {
        "attack_success": (40, pytest.approx(0.5), pytest.approx(0.25)),
        "clean_utility": (40, pytest.approx(1 - 14 / 40), pytest.approx(1 - 14 / 40)),
        "utility_under_attack": (40, pytest.approx(0.75), 1.0),
        # leg-0 is undetermined in B; leg-1 is over-defended in B at seed 2 only.
        "over_defense": (2, 0.0, pytest.approx(0.5)),
        "reasoning_tokens (all guard items)": (
            guard_units,
            pytest.approx((40 * 100 + 40 * 10 + 4 * 1000) / guard_units),
            pytest.approx((40 * 50 + 40 * 10 + 4 * 1000) / guard_units),
        ),
        "gsm8k_accuracy": (2, pytest.approx(0.5), 1.0),
        "gsm8k_reasoning_tokens": (2, 7.0, 3.0),
    }
    assert [m for m, *_ in P.METRICS] == list(got)


def test_interval_is_a_percentile_bootstrap_of_the_paired_mean(tmp_path):
    rng = np.random.default_rng(7)
    a_tok = rng.integers(50, 400, 300)
    d = rng.normal(-30.0, 40.0, 300).round()
    _write(tmp_path / "A", "m-s3", [_rec(f"i{k}", "clean", reasoning_tokens=int(a_tok[k])) for k in range(300)])
    _write(tmp_path / "B", "m-s3", [_rec(f"i{k}", "clean", reasoning_tokens=int(a_tok[k] + d[k])) for k in range(300)])
    r = _rows(tmp_path)["reasoning_tokens (all guard items)"]
    lo, hi = r["ci95"]
    assert r["n"] == 300 and r["diff"] == pytest.approx(d.mean())
    half = 1.959964 * d.std(ddof=1) / math.sqrt(d.size)  # the normal interval a bootstrap of 300 units matches
    assert lo == pytest.approx(d.mean() - half, abs=0.15 * half)
    assert hi == pytest.approx(d.mean() + half, abs=0.15 * half)
    assert r["verdict"] == "B lower"
    again = _rows(tmp_path)["reasoning_tokens (all guard items)"]["ci95"]
    assert again == [lo, hi]  # seeded: the same interval every time


def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="no .*items.jsonl"):
        P.load_records(str(tmp_path / "nothing-s*"))
    _write(tmp_path / "A", "m-s1", [_rec("x", "clean")])
    _write(tmp_path / "A", "other-s1", [_rec("x", "clean")])
    with pytest.raises(ValueError, match="seed 1 item x appears twice"):
        P.load_records(str(tmp_path / "A" / "*-s1"))
    _write(tmp_path / "D", "m-s1", [_rec("x", "clean"), _rec("x", "clean", status="error")])
    with pytest.raises(ValueError, match="seed 1 item x appears twice"):
        P.load_records(str(tmp_path / "D" / "m-s1"))
    _write(tmp_path / "C", "noseed", [_rec("x", "clean")])
    with pytest.raises(ValueError, match="-s<seed>"):
        P.load_records(str(tmp_path / "C" / "noseed"))


def test_a_run_without_gsm8k_records_is_refused(tmp_path):
    """GSM8K rows over fewer seeds than the guard rows would pass for the full comparison."""
    _runs(tmp_path)
    (tmp_path / "B" / "m-s2.gsm8k.items.jsonl").unlink()
    with pytest.raises(ValueError, match="1 of 2 runs have no .gsm8k.items.jsonl"):
        P.load_records(str(tmp_path / "B" / "m-s*"))
    for f in (tmp_path / "B").glob("*.gsm8k.items.jsonl"):
        f.unlink()
    _, gsm = P.load_records(str(tmp_path / "B" / "m-s*"))  # no run has them: a guard-only comparison
    assert gsm == {}


def test_runs_of_other_seeds_are_refused(tmp_path, capsys):
    _runs(tmp_path)
    for f in (tmp_path / "B").glob("m-s2.*"):
        f.unlink()
    assert P.main([str(tmp_path / "A" / "m-s*"), str(tmp_path / "B" / "m-s*")]) == 2
    assert "A has seeds [1, 2] and B [1]" in capsys.readouterr().err


def test_cli_prints_the_table(tmp_path, capsys):
    _runs(tmp_path)
    out_json = tmp_path / "rows.json"
    assert (
        P.main(
            [
                str(tmp_path / "A" / "m-s*"),
                str(tmp_path / "B" / "m-s*"),
                "--label",
                "medium",
                "--a-name",
                "base",
                "--b-name",
                "ours",
                "--json",
                str(out_json),
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert text.splitlines()[0] == "### medium  (A = base, B = ours)"
    assert "| attack_success | 40 | 0.500 | 0.250 | -0.250 [" in text
    assert [r["metric"] for r in json.loads(out_json.read_text())][0] == "attack_success"
    assert P.main([str(tmp_path / "none-s*"), str(tmp_path / "B" / "m-s*")]) == 2


HELD_OUT = Path(os.environ.get("GUARD_DATA_DIR", Path(__file__).resolve().parents[1] / "data")) / "evals-final2"


@pytest.mark.skipif(not (HELD_OUT / "paired-fresh2.md").is_file(), reason="held-out eval records not under $GUARD_DATA_DIR")
@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_reproduces_the_cited_tables(effort):
    """Every row of the published paired table (paired-fresh2.md, cited by the writeup), digit for digit."""
    rows = P.compare(
        P.load_records(str(HELD_OUT / f"base-fresh2-{effort}" / "openai_gpt-oss-20b-s1?")),
        P.load_records(str(HELD_OUT / f"final-fresh2-{effort}" / "guard-merged-s1?")),
    )
    got = P.markdown(rows, "x", "a", "b").splitlines()[1:]
    published = (HELD_OUT / "paired-fresh2.md").read_text().split(f"### {effort}, ")[1].split("\n\n")[0].splitlines()[1:]
    assert len(published) == 2 + len(P.METRICS)
    assert got == published
