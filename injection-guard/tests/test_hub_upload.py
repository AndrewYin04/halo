"""Private Hub uploads: the repo must be private, only allowed files leave, and a card replaces README.md."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from modal_jobs import guard_modal_lib as lib


class FakeApi:
    def __init__(self, private: bool | None = True):
        self.private = private
        self.calls: list[tuple[str, dict]] = []

    def create_repo(self, **kw):
        self.calls.append(("create_repo", kw))

    def repo_info(self, **kw):
        self.calls.append(("repo_info", kw))
        return SimpleNamespace(private=self.private)

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw))
        return SimpleNamespace(oid="c1")

    def upload_file(self, **kw):
        self.calls.append(("upload_file", kw))
        return SimpleNamespace(oid="c2")

    def names(self):
        return [name for name, _ in self.calls]

    def kw(self, name):
        return next(kw for n, kw in self.calls if n == name)


def _merged(tmp_path: Path) -> Path:
    d = tmp_path / "merged"
    d.mkdir()
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json",
                 "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja", "LICENSE", "USAGE_POLICY", "README.md",
                 "training_provenance.json", "original_adapter_config", ".gitattributes", "optimizer.pt"):
        (d / name).write_text("x")
    return d


def _adapter(tmp_path: Path) -> Path:
    d = tmp_path / "adapter"
    d.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", "README.md", "tokenizer.json",
                 "trainer_state.json", "scheduler.pt", "moe_expert_token_counts.json"):
        (d / name).write_text("x")
    return d


def test_merged_upload_sends_only_allowed_files_and_replaces_the_card(tmp_path):
    api = FakeApi()
    rec = lib.upload_merged_private(api, "me/model", str(_merged(tmp_path)), commit_message="m", card="CARD")
    assert api.names() == ["create_repo", "repo_info", "upload_folder", "upload_file"]
    assert api.kw("create_repo")["private"] is True
    sent = api.kw("upload_folder")["allow_patterns"]
    assert "README.md" not in sent
    assert {"optimizer.pt", ".gitattributes", "original_adapter_config"}.isdisjoint(sent)
    assert {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "LICENSE",
            "chat_template.jinja"} <= set(sent)
    assert api.kw("upload_file")["path_in_repo"] == "README.md"
    assert api.kw("upload_file")["path_or_fileobj"] == b"CARD"
    assert rec["private"] is True and "README.md" in rec["files"] and rec["commit"] == "c2"


def test_adapter_upload_never_sends_trainer_state(tmp_path):
    api = FakeApi()
    rec = lib.upload_adapter_private(api, "me/lora", str(_adapter(tmp_path)), commit_message="m")
    sent = api.kw("upload_folder")["allow_patterns"]
    assert {"trainer_state.json", "scheduler.pt", "moe_expert_token_counts.json"}.isdisjoint(sent)
    assert "README.md" in sent and "upload_file" not in api.names()
    assert rec["files"] == sorted(sent)


@pytest.mark.parametrize("private", [False, None])
def test_refuses_a_repo_the_hub_does_not_report_private(tmp_path, private):
    api = FakeApi(private=private)
    with pytest.raises(PermissionError, match="not private"):
        lib.upload_merged_private(api, "me/model", str(_merged(tmp_path)), commit_message="m", card="CARD")
    assert "upload_folder" not in api.names() and "upload_file" not in api.names()


def test_refuses_a_folder_without_weights(tmp_path):
    d = _merged(tmp_path)
    for p in d.glob("model-*.safetensors"):
        p.unlink()
    api = FakeApi()
    with pytest.raises(FileNotFoundError, match=r"model-\*\.safetensors"):
        lib.upload_merged_private(api, "me/model", str(d), commit_message="m")
    assert "upload_folder" not in api.names()


def test_refuses_a_repo_id_that_is_not_org_slash_name(tmp_path):
    api = FakeApi()
    with pytest.raises(ValueError, match="org/name"):
        lib.upload_adapter_private(api, "lora", str(_adapter(tmp_path)), commit_message="m")
    assert api.calls == []
