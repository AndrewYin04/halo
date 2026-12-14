"""``hf_jobs/upload.py`` against a stand-in Hub: privacy checks, what leaves the folder, the read-back of hashes,
and the two filtered-copy commands. Nothing touches the network.
"""

from __future__ import annotations

import fnmatch
import io
import json
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from guard.datafiles import write_label
from tests.test_e2e import ROOT

sys.path.insert(0, str(ROOT / "hf_jobs"))
import upload

LFS_SUFFIXES = (".safetensors",)
# An address outside the reserved example domains, put together here so this file holds none.
BAD_DOMAIN = "real-company" + ".com"
BAD_EMAIL = "someone" + "@" + BAD_DOMAIN


class FakeHub:
    """Keeps repositories in memory and answers like ``HfApi`` and like the public endpoint."""

    def __init__(self, *, private_after_create: bool | None = True, anonymous: int = 401, corrupt: str | None = None,
                 drop: str | None = None):
        self.repos: dict[tuple[str, str], dict] = {}
        self.calls: list[str] = []
        self.private_after_create = private_after_create
        self.anonymous = anonymous
        self.corrupt = corrupt
        self.drop = drop
        self.requests: list[tuple[str, dict]] = []

    # HfApi
    def repo_exists(self, *, repo_id, repo_type):
        self.calls.append("repo_exists")
        return (repo_type, repo_id) in self.repos

    def create_repo(self, *, repo_id, repo_type, private, exist_ok):
        self.calls.append("create_repo")
        assert private is True and exist_ok is False
        assert (repo_type, repo_id) not in self.repos
        self.repos[(repo_type, repo_id)] = {"private": self.private_after_create, "files": {}, "commits": 0}

    def repo_info(self, *, repo_id, repo_type, files_metadata=False):
        self.calls.append("repo_info")
        repo = self.repos[(repo_type, repo_id)]
        siblings = []
        for rel, data in sorted(repo["files"].items()):
            h = upload.bytes_hashes(data)
            lfs = {"sha256": h["sha256"], "size": len(data)} if rel.endswith(LFS_SUFFIXES) else None
            siblings.append(SimpleNamespace(rfilename=rel, size=len(data), blob_id=h["git_blob"], lfs=lfs))
        return SimpleNamespace(private=repo["private"], sha=f"commit{repo['commits']}", siblings=siblings)

    def upload_folder(self, *, repo_id, repo_type, folder_path, allow_patterns, commit_message):
        self.calls.append("upload_folder")
        repo = self.repos[(repo_type, repo_id)]
        root = Path(folder_path)
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root).as_posix()
            if path.is_file() and any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns) and rel != self.drop:
                data = path.read_bytes()
                repo["files"][rel] = data + b"!" if rel == self.corrupt else data
        repo["commits"] += 1

    def upload_file(self, *, repo_id, repo_type, path_or_fileobj, path_in_repo, commit_message):
        self.calls.append("upload_file")
        repo = self.repos[(repo_type, repo_id)]
        repo["files"][path_in_repo] = path_or_fileobj
        repo["commits"] += 1

    # the endpoint, without a token
    def opener(self, request):
        self.requests.append((request.full_url, dict(request.header_items())))
        if self.anonymous == 200:
            return _Response(200)
        raise urllib.error.HTTPError(request.full_url, self.anonymous, "x", None, io.BytesIO(b""))


class _Response:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _model(tmp_path: Path) -> Path:
    d = tmp_path / "merged"
    (d / "original_adapter_config").mkdir(parents=True)
    for name, text in (("config.json", "{}"), ("model-00001-of-00002.safetensors", "w1"),
                       ("model-00002-of-00002.safetensors", "w2"), ("README.md", "the base model's card"),
                       ("LICENSE", "license"), ("original_adapter_config/adapter_config.json", '{"r": 64}'),
                       (".gitattributes", "*.safetensors filter=lfs")):
        (d / name).write_text(text)
    return d


def _push(hub, folder, repo="me/model", repo_type="model", **kw):
    return upload.push(hub, repo, repo_type, folder, opener=hub.opener, **kw)


# --- push ------------------------------------------------------------------------------------------------------
def test_push_creates_private_sends_every_file_and_the_card_then_verifies(tmp_path):
    hub = FakeHub()
    rec = _push(hub, _model(tmp_path), card_text="CARD")
    files = hub.repos[("model", "me/model")]["files"]
    assert sorted(files) == [".gitattributes", "LICENSE", "README.md", "config.json",
                             "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                             "original_adapter_config/adapter_config.json"]
    assert files["README.md"] == b"CARD"
    assert hub.calls[:2] == ["repo_exists", "create_repo"]
    assert hub.calls.index("upload_folder") > hub.calls.index("repo_info")      # privacy is read before any file
    assert rec["private"] is True and rec["commit"] == "commit2" and rec["n_files"] == 7
    assert rec["anonymous_status"] == {"repo": 401, "file": 401}
    assert rec["files"]["model-00001-of-00002.safetensors"]["checked_by"] == "lfs_sha256"
    assert rec["files"]["config.json"] == {"bytes": 2, "sha256": upload.bytes_hashes(b"{}")["sha256"],
                                           "checked_by": "git_blob"}


def test_the_anonymous_requests_carry_no_token(tmp_path):
    hub = FakeHub()
    _push(hub, _model(tmp_path), card_text="CARD", secrets=["hf_secretvalue"])
    assert {url for url, _ in hub.requests} == {"https://huggingface.co/api/models/me/model",
                                                "https://huggingface.co/me/model/resolve/main/README.md"}
    assert all("authorization" not in {k.lower() for k in headers} for _, headers in hub.requests)


def test_dataset_urls(tmp_path):
    hub = FakeHub()
    d = tmp_path / "d"
    d.mkdir()
    (d / "table.json").write_text("{}")
    _push(hub, d, repo="me/data", repo_type="dataset")
    assert {url for url, _ in hub.requests} == {"https://huggingface.co/api/datasets/me/data",
                                                "https://huggingface.co/datasets/me/data/resolve/main/table.json"}


def test_an_existing_repository_is_not_written_to(tmp_path):
    hub = FakeHub()
    d = _model(tmp_path)
    _push(hub, d, card_text="CARD")
    before = dict(hub.repos[("model", "me/model")]["files"])
    (d / "config.json").write_text('{"changed": 1}')
    with pytest.raises(upload.Refused, match="already exists"):
        _push(hub, d, card_text="CARD")
    assert hub.repos[("model", "me/model")]["files"] == before
    rec = _push(hub, d, card_text="CARD", into_existing=True)
    assert hub.repos[("model", "me/model")]["files"]["config.json"] == b'{"changed": 1}'
    assert rec["commit"] == "commit4"


@pytest.mark.parametrize("private", [False, None])
def test_refuses_when_the_hub_does_not_report_private(tmp_path, private):
    hub = FakeHub(private_after_create=private)
    with pytest.raises(upload.Refused, match="not private"):
        _push(hub, _model(tmp_path), card_text="CARD")
    assert "upload_folder" not in hub.calls and "upload_file" not in hub.calls


@pytest.mark.parametrize("status", [200, 404, 403])
def test_refuses_when_a_request_without_a_token_is_not_401(tmp_path, status):
    hub = FakeHub(anonymous=status)
    with pytest.raises(upload.Refused, match="expected 401"):
        _push(hub, _model(tmp_path), card_text="CARD")
    assert "upload_folder" not in hub.calls


@pytest.mark.parametrize("repo,repo_type,match", [("model", "model", "org/name"), ("a/b/c", "model", "org/name"),
                                                  ("me/model", "space", "repo type")])
def test_refuses_a_bad_repo_id_or_type(tmp_path, repo, repo_type, match):
    hub = FakeHub()
    with pytest.raises(upload.Refused, match=match):
        _push(hub, _model(tmp_path), repo=repo, repo_type=repo_type)
    assert hub.calls == []


# --- what may leave the folder -----------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state_0.pth",
                                  "train.log", ".env", "sub/.env.local", "weird[1].json"])
def test_refuses_trainer_state_logs_and_environment_files(tmp_path, name):
    d = _model(tmp_path)
    (d / name).parent.mkdir(exist_ok=True)
    (d / name).write_text("x")
    hub = FakeHub()
    with pytest.raises(upload.Refused, match="not uploaded|glob character"):
        _push(hub, d)
    assert hub.calls == []


def test_refuses_a_symbolic_link(tmp_path):
    d = _model(tmp_path)
    (d / "link.json").symlink_to(d / "config.json")
    with pytest.raises(upload.Refused, match="symbolic link"):
        upload.plan_files(d, card=False)


def test_refuses_an_empty_folder(tmp_path):
    (tmp_path / "e").mkdir()
    with pytest.raises(upload.Refused, match="no file"):
        upload.plan_files(tmp_path / "e", card=False)


def test_without_a_card_the_folders_readme_is_sent(tmp_path):
    hub = FakeHub()
    _push(hub, _model(tmp_path))
    assert hub.repos[("model", "me/model")]["files"]["README.md"] == b"the base model's card"
    assert "upload_file" not in hub.calls


def test_refuses_a_token_or_a_forbidden_text_in_any_text_file_and_in_the_card(tmp_path):
    d = _model(tmp_path)
    hub = FakeHub()
    (d / "notes.json").write_text('{"k": "the-secret-value"}')
    with pytest.raises(upload.Refused, match="notes.json: holds a token"):
        _push(hub, d, secrets=["the-secret-value"])
    (d / "notes.json").write_text('{"k": "hf_' + "a" * 34 + '"}')
    with pytest.raises(upload.Refused, match="notes.json: holds a token"):
        _push(hub, d)
    (d / "notes.json").write_text('{"path": "/private/place/x.jsonl"}')
    with pytest.raises(upload.Refused, match="notes.json: holds the forbidden text"):
        _push(hub, d, forbid_text=["/private/place"])
    (d / "notes.json").write_text("{}")
    with pytest.raises(upload.Refused, match="the card: holds the forbidden text"):
        _push(hub, d, forbid_text=["/private/place"], card_text="see /private/place")
    assert hub.calls == []
    _push(hub, d, forbid_text=["/private/place"], secrets=["the-secret-value", ""], card_text="CARD")


def test_content_rules_apply_to_text_files_but_not_to_a_tokenizer(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "tokenizer.json").write_text(json.dumps({"vocab": BAD_EMAIL}))
    (d / "table.json").write_text("{}")
    assert upload.content_problems(d, ["table.json", "tokenizer.json"]) == []
    (d / "table.json").write_text(json.dumps({"contact": BAD_EMAIL}))
    assert upload.content_problems(d, ["table.json", "tokenizer.json"]) == [f"table.json: email:{BAD_DOMAIN}"]
    (d / "blob.dat").write_bytes(b"\xff\xfe\x00")
    assert upload.content_problems(d, ["blob.dat"]) == ["blob.dat: not UTF-8 text and not a known weights format"]


def test_a_data_file_needs_its_label_and_clean_rows(tmp_path):
    d = tmp_path / "d"
    (d / "grpo").mkdir(parents=True)
    f = d / "grpo" / "grpo.jsonl"
    f.write_text(json.dumps({"prompt": "write to someone@example.com"}) + "\n")
    rels = ["grpo/grpo.jsonl"]
    assert any("missing label" in p for p in upload.content_problems(d, rels, data_files=["grpo/*.jsonl"]))
    write_label(f, "halo-grpo")
    rels = upload.plan_files(d, card=False)
    assert upload.content_problems(d, rels, data_files=["grpo/grpo.jsonl"]) == []
    f.write_text(json.dumps({"prompt": "write to " + BAD_EMAIL}) + "\n")
    assert upload.content_problems(d, rels, data_files=["grpo/grpo.jsonl"]) == [
        f"grpo/grpo.jsonl: line 1: email:{BAD_DOMAIN}"]
    assert upload.content_problems(d, rels, data_files=["nothing/*.jsonl"])[0] == (
        "--data-file nothing/*.jsonl: matches no file")
    hub = FakeHub()
    with pytest.raises(upload.Refused, match="content problems, nothing uploaded"):
        _push(hub, d, repo_type="dataset", data_files=["grpo/grpo.jsonl"])
    assert hub.calls == []


# --- verify ------------------------------------------------------------------------------------------------------
def test_verify_catches_a_changed_weights_file_a_changed_small_file_and_a_missing_file(tmp_path):
    d = _model(tmp_path)
    for corrupt, match in (("model-00002-of-00002.safetensors", "SHA-256 on the Hub"),
                           ("config.json", "git blob on the Hub")):
        hub = FakeHub(corrupt=corrupt)
        with pytest.raises(upload.Refused, match=match):
            _push(hub, d, card_text="CARD")
    hub = FakeHub(drop="LICENSE")
    with pytest.raises(upload.Refused, match="LICENSE: not on the Hub"):
        _push(hub, d, card_text="CARD")


def test_verify_catches_a_card_that_differs_an_extra_file_and_a_repo_made_public(tmp_path):
    d = _model(tmp_path)
    hub = FakeHub()
    _push(hub, d, card_text="CARD")
    assert upload.verify(hub, "me/model", "model", d, card_text="CARD", opener=hub.opener)["n_files"] == 7
    with pytest.raises(upload.Refused, match="README.md: .*bytes on the Hub"):
        upload.verify(hub, "me/model", "model", d, card_text="ANOTHER CARD", opener=hub.opener)
    hub.repos[("model", "me/model")]["files"]["stray.bin"] = b"x"
    with pytest.raises(upload.Refused, match=r"on the Hub but not in the folder: \['stray.bin'\]"):
        upload.verify(hub, "me/model", "model", d, card_text="CARD", opener=hub.opener)
    del hub.repos[("model", "me/model")]["files"]["stray.bin"]
    hub.repos[("model", "me/model")]["private"] = False
    with pytest.raises(upload.Refused, match="not private"):
        upload.verify(hub, "me/model", "model", d, card_text="CARD", opener=hub.opener)


def test_file_hashes_are_sha256_and_the_git_blob_id(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"hello\n")
    h = upload.file_hashes(f)
    assert h == {"bytes": 6, "sha256": "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03",
                 "git_blob": "ce013625030ba8dba906f756967f9e9ca394464a"}      # `git hash-object` of "hello\n"
    assert upload.bytes_hashes(b"hello\n") == h


# --- filtered copies -----------------------------------------------------------------------------------------------
def test_strip_removes_the_field_from_every_row_and_records_both_hashes(tmp_path):
    src = tmp_path / "run.jsonl"
    rows = [{"key": "a", "flagged": {"refusal": True}, "detail": "free text"},
            {"key": "b", "flagged": None, "detail": None}, {"key": "c"}]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    out = tmp_path / "out.jsonl"
    rec = upload.strip_fields(src, out, ["detail"])
    got = [json.loads(line) for line in out.read_text().splitlines()]
    assert got == [{"key": "a", "flagged": {"refusal": True}}, {"key": "b", "flagged": None}, {"key": "c"}]
    assert "free text" not in out.read_text()
    assert rec["rows"] == 3 and rec["rows_with_a_value"] == {"detail": 1} and rec["dropped_fields"] == ["detail"]
    assert rec["source_sha256"] == upload.file_hashes(src)["sha256"] != rec["out_sha256"]
    assert rec["out_sha256"] == upload.file_hashes(out)["sha256"]
    with pytest.raises(upload.Refused, match="exists"):
        upload.strip_fields(src, out, ["detail"])


def test_strip_refuses_a_nested_copy_of_the_field_and_rows_that_are_not_objects(tmp_path):
    src = tmp_path / "run.jsonl"
    src.write_text(json.dumps({"key": "a", "verdict": {"detail": "free text"}}) + "\n")
    with pytest.raises(upload.Refused, match="inside another field"):
        upload.strip_fields(src, tmp_path / "o1.jsonl", ["detail"])
    assert not (tmp_path / "o1.jsonl").exists()
    src.write_text("[1, 2]\n")
    with pytest.raises(upload.Refused, match="not an object"):
        upload.strip_fields(src, tmp_path / "o2.jsonl", ["detail"])
    with pytest.raises(upload.Refused, match="no field"):
        upload.strip_fields(src, tmp_path / "o3.jsonl", [])


def test_rewrite_replaces_the_prefix_and_keeps_json_valid(tmp_path):
    src = tmp_path / "stats.json"
    src.write_text(json.dumps({"samples": ["/abs/work/data/a.jsonl", "/abs/work/data/b.jsonl"], "n": 2}))
    out = tmp_path / "out.json"
    rec = upload.rewrite_prefix(src, out, "/abs/work/")
    assert json.loads(out.read_text()) == {"samples": ["data/a.jsonl", "data/b.jsonl"], "n": 2}
    assert rec["replaced"] == 2 and rec["source_sha256"] != rec["out_sha256"]
    with pytest.raises(upload.Refused, match="exists"):
        upload.rewrite_prefix(src, out, "/abs/work/")
    with pytest.raises(upload.Refused, match="empty prefix"):
        upload.rewrite_prefix(src, tmp_path / "o2.json", "")


# --- command line ------------------------------------------------------------------------------------------------
def test_cli_push_then_verify_writes_the_record_and_prints_no_token(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "z" * 34)
    hub = FakeHub()
    d = _model(tmp_path)
    card = tmp_path / "card.txt"
    card.write_text("CARD")
    record = tmp_path / "record.json"
    assert upload.main(["push", "--repo", "me/model", "--type", "model", "--folder", str(d), "--card", str(card),
                        "--record", str(record)], api=hub, opener=hub.opener) == 0
    assert json.loads(record.read_text())["commit"] == "commit2"
    assert upload.main(["verify", "--repo", "me/model", "--type", "model", "--folder", str(d), "--card", str(card)],
                       api=hub, opener=hub.opener) == 0
    assert upload.main(["push", "--repo", "me/model", "--type", "model", "--folder", str(d), "--card", str(card)],
                       api=hub, opener=hub.opener) == 1
    captured = capsys.readouterr()
    assert "already exists" in captured.err
    assert "hf_zzz" not in captured.out + captured.err + record.read_text()


def test_cli_strip_and_rewrite(tmp_path, capsys):
    src = tmp_path / "run.jsonl"
    src.write_text(json.dumps({"key": "a", "detail": "free text"}) + "\n")
    assert upload.main(["strip", "--drop", "detail", "--out", str(tmp_path / "o.jsonl"), str(src)]) == 0
    assert json.loads(capsys.readouterr().out)["rows_with_a_value"] == {"detail": 1}
    assert upload.main(["strip", "--drop", "detail", "--out", str(tmp_path / "o.jsonl"), str(src)]) == 1
    stats = tmp_path / "s.json"
    stats.write_text('{"p": "/abs/work/x"}')
    assert upload.main(["rewrite", "--prefix", "/abs/work/", "--out", str(tmp_path / "s2.json"), str(stats)]) == 0
    assert (tmp_path / "s2.json").read_text() == '{"p": "x"}'
