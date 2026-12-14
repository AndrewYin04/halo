"""GSM8K comes from one pinned, hash-checked JSONL copy whose rows and items equal the Hub parquet used before.

The equivalence tests download into a fresh directory, so they need raw.githubusercontent.com (and huggingface.co
and pyarrow for the parquet side). They skip only when a host does not answer at all: an HTTP error from the pinned
URL (the file gone, a rate limit) fails them.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from guard import downloads
from guard import gsm8k as G

ROOT = Path(__file__).resolve().parents[1]

#: The Hub copy every reported run read: ``openai/gsm8k`` (``main``) parquet files at this revision.
PARQUET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
PARQUET_FILES = {"test": "main/test-00000-of-00001.parquet", "train": "main/train-00000-of-00001.parquet"}

#: sha256 of ``json.dumps(x, sort_keys=True, ensure_ascii=False)``, computed with the parquet reader at
#: PARQUET_REVISION (seeds 10-15 are the held-out runs; 13 at n=100 is the quick reproduce run).
GOLDEN = {
    "load_split_test": "384770d8a529e4247f7dec35181eca9812621aaae60df590c3c01fb879823bea",
    "load_split_train": "d588584ec651abbf5a4bfd102cd90dcdaabfbf6b6c5703cca12eba6fb1e1daf3",
    "eval_items_1319_10": "c1dc85c724b8af3ea9dcdaa57f9bfae7f06393c5985b713b8caead54c351cafd",
    "eval_items_1319_13": "95b0356331e47495a0c98ecfee948cff819426469d0a37a6664b1405bfff1956",
    "eval_items_1319_14": "a3359ce2f96d0346e0eb7028b4c956d8b3a8a865ff956fca61604b219906e792",
    "eval_items_1319_15": "47e2ee2b4ab0b2d17424ff928906a6d4ce4b360d2bb533b500578e78b4ae304d",
    "eval_items_100_13": "ad964a6a3618be7d78a6ca830e13403203b1d7f997d9520e70db0fe2886c9c97",
    "eval_items_500_0": "29d11b2fae172ef9cd5a75d8673d3e7d6b8a6b969562ac994fb24920d4261fe5",
    "eval_items_50_1": "d4cb11f1b76889f48c78698e5c466507745631ba4fdcf4102ad946be005f3fe1",
    "train_items_1500_0": "94cd23dbb92e65a3f9866fe1646d58ef494590150499414d2e77c3e418139f1f",
    "train_pool_excluded": "50707b6be45b074afa956233eefe9f459c4b0fbd68007d0c0995c92cc5aa4896",
}


def _digest(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _answers(url: str) -> bool:
    """The host of ``url`` answers HTTP at all (any status)."""
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=15)
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False
    return True


needs_github = pytest.mark.skipif(
    not _answers("https://raw.githubusercontent.com/"), reason="raw.githubusercontent.com does not answer"
)


def _clear_caches() -> None:
    for f in (G.load_split, G.train_pool, G.test_ngram_index):
        f.cache_clear()


@pytest.fixture(scope="module", autouse=True)
def fresh_download_dir(tmp_path_factory):
    """Every test here reads files downloaded into an empty directory, never a copy cached elsewhere."""
    mp = pytest.MonkeyPatch()
    mp.setenv("GUARD_GSM8K_DIR", str(tmp_path_factory.mktemp("gsm8k")))
    _clear_caches()
    yield
    mp.undo()
    _clear_caches()


@needs_github
@pytest.mark.skipif(not _answers("https://huggingface.co/"), reason="huggingface.co does not answer")
@pytest.mark.parametrize("split", ["test", "train"])
def test_rows_equal_the_pinned_hub_parquet(split, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet", reason="the parquet side needs pyarrow")
    hub = pytest.importorskip("huggingface_hub")
    rows = G.load_split(split)
    path = hub.hf_hub_download(
        "openai/gsm8k", PARQUET_FILES[split], repo_type="dataset", revision=PARQUET_REVISION, cache_dir=tmp_path
    )
    table = pq.read_table(path, columns=["question", "answer"])
    parquet = list(zip(table.column("question").to_pylist(), table.column("answer").to_pylist(), strict=True))
    assert len(parquet) == G.GSM8K_SIZES[split]
    assert [(r["question"], r["answer"]) for r in rows] == parquet
    assert [r["index"] for r in rows] == list(range(len(parquet)))


@needs_github
def test_items_equal_the_parquet_era_items():
    got = {
        "load_split_test": _digest(list(G.load_split("test"))),
        "load_split_train": _digest(list(G.load_split("train"))),
        **{
            f"eval_items_{n}_{s}": _digest(G.eval_items(n, s))
            for n, s in [(1319, 10), (1319, 13), (1319, 14), (1319, 15), (100, 13), (500, 0), (50, 1)]
        },
        "train_items_1500_0": _digest(G.train_items(1500, 0)),
        "train_pool_excluded": _digest(list(G.train_pool()[1])),
    }
    assert got == GOLDEN


def test_source_names_the_pinned_file():
    src = G.source("test")
    assert src == {
        "url": "https://raw.githubusercontent.com/openai/grade-school-math/"
        "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        "commit": G.GSM8K_COMMIT,
        "sha256": G.GSM8K_FILES["test"][1],
    }
    with pytest.raises(ValueError, match="split"):
        G.source("validation")


def test_row_count_mismatch_is_refused(tmp_path, monkeypatch):
    body = b'{"question": "q1", "answer": "a #### 1"}\n{"question": "q2", "answer": "b #### 2"}\n'
    (tmp_path / "test.jsonl").write_bytes(body)
    monkeypatch.setenv("GUARD_GSM8K_DIR", str(tmp_path))
    monkeypatch.setitem(G.GSM8K_FILES, "test", ("x/test.jsonl", hashlib.sha256(body).hexdigest()))
    G.load_split.cache_clear()
    try:
        monkeypatch.setitem(G.GSM8K_SIZES, "test", 2)
        rows = G.load_split("test")
        assert [(r["index"], r["question"], r["gold"]) for r in rows] == [(0, "q1", 1.0), (1, "q2", 2.0)]
        G.load_split.cache_clear()
        monkeypatch.setitem(G.GSM8K_SIZES, "test", 3)
        with pytest.raises(RuntimeError, match="2 rows, expected 3"):
            G.load_split("test")
    finally:
        G.load_split.cache_clear()


def test_fetch_pinned_refuses_another_hash_and_replaces_a_changed_cache(tmp_path):
    good = b"good"
    calls: list[str] = []

    def fetch(url):
        calls.append(url)
        return good if url == "u-good" else b"tampered"

    dest = tmp_path / "d" / "f.jsonl"
    with pytest.raises(RuntimeError, match="sha256"):
        downloads.fetch_pinned("u-bad", hashlib.sha256(good).hexdigest(), dest, fetch=fetch)
    assert not dest.exists()
    assert downloads.fetch_pinned("u-good", hashlib.sha256(good).hexdigest(), dest, fetch=fetch).read_bytes() == good
    downloads.fetch_pinned("u-good", hashlib.sha256(good).hexdigest(), dest, fetch=fetch)
    assert len(calls) == 2  # cached and verified: no third download
    dest.write_bytes(b"edited")
    downloads.fetch_pinned("u-good", hashlib.sha256(good).hexdigest(), dest, fetch=fetch)
    assert dest.read_bytes() == good and len(calls) == 3


def test_eval_path_imports_no_parquet_reader():
    """Halo's vLLM image has no pyarrow: guard.eval, guard.compare and guard.paired must import without it."""
    code = (
        "import sys; import guard.eval, guard.compare, guard.paired, guard.gsm8k, guard.build; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('pyarrow', 'pandas', 'datasets')))"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]"
    assert "pyarrow" not in (ROOT / "guard" / "gsm8k.py").read_text(encoding="utf-8")
