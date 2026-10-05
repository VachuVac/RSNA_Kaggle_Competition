import hashlib
import json
from pathlib import Path

import pytest

from rsna.preprocess.llm import fetch_llm, final_json, llm_dir, read_llm_record, verify_llm

REPO = "org/model-7b"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
FILES = {"config.json": b'{"model_type": "qwen3"}', "model-00001.safetensors": b"\x00\x01\x02"}


class FakeHub:
    def __init__(self, files: dict[str, bytes] = FILES) -> None:
        self.files = files
        self.downloads: list[tuple[str, str, Path]] = []

    def resolve(self, repo_id: str, revision: str) -> str:
        return COMMIT

    def download(self, repo_id: str, commit: str, dest: Path) -> None:
        self.downloads.append((repo_id, commit, dest))
        dest.mkdir(parents=True, exist_ok=True)
        for name, data in self.files.items():
            (dest / name).write_bytes(data)
        # huggingface_hub's local_dir bookkeeping, not part of the weights
        (dest / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
        (dest / ".cache" / "huggingface" / "x.metadata").write_text("meta")


def fetch(weights: Path, hub: FakeHub, revision: str = "main") -> dict:
    return fetch_llm(REPO, weights, revision=revision, resolve=hub.resolve, download=hub.download)


def test_fetch_records_repo_commit_and_file_hashes(tmp_path: Path):
    record = fetch(tmp_path, FakeHub())

    assert record["repo_id"] == REPO
    assert (record["requested_revision"], record["revision"]) == ("main", COMMIT)
    assert record["files"] == {
        "config.json": hashlib.sha256(b'{"model_type": "qwen3"}').hexdigest(),
        "model-00001.safetensors": hashlib.sha256(b"\x00\x01\x02").hexdigest(),
    }
    assert record["bytes"] == 23 + 3


def test_fetch_puts_weights_under_the_weights_directory(tmp_path: Path):
    fetch(tmp_path, FakeHub())

    assert llm_dir(tmp_path, REPO) == tmp_path / "llm" / "org__model-7b"
    assert (llm_dir(tmp_path, REPO) / "config.json").is_file()


def test_fetch_downloads_the_resolved_commit(tmp_path: Path):
    hub = FakeHub()
    fetch(tmp_path, hub, revision="v1.0")

    assert hub.downloads == [(REPO, COMMIT, llm_dir(tmp_path, REPO))]


def test_second_fetch_keeps_the_recorded_weights(tmp_path: Path):
    first = fetch(tmp_path, FakeHub())
    hub = FakeHub()

    assert fetch(tmp_path, hub) == first
    assert hub.downloads == []


def test_interrupted_fetch_downloads_again(tmp_path: Path):
    (llm_dir(tmp_path, REPO)).mkdir(parents=True)
    (llm_dir(tmp_path, REPO) / "config.json").write_bytes(b"half")
    hub = FakeHub()

    record = fetch(tmp_path, hub)

    assert len(hub.downloads) == 1
    assert record["files"]["config.json"] == hashlib.sha256(b'{"model_type": "qwen3"}').hexdigest()


def test_record_is_read_back_from_its_file(tmp_path: Path):
    record = fetch(tmp_path, FakeHub())

    assert read_llm_record(tmp_path, REPO) == record
    assert json.loads((tmp_path / "llm" / "org__model-7b.json").read_text(encoding="utf8")) == record


def test_record_hash_depends_on_file_contents(tmp_path: Path):
    a = fetch(tmp_path / "a", FakeHub())
    b = fetch(tmp_path / "b", FakeHub({**FILES, "config.json": b"{}"}))

    assert a["hash"] != b["hash"]
    assert len(a["hash"]) == 64


def test_missing_record_names_the_fetch_script(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="fetch_llm.py"):
        read_llm_record(tmp_path, REPO)


def test_verify_accepts_untouched_weights(tmp_path: Path):
    record = fetch(tmp_path, FakeHub())

    assert verify_llm(tmp_path, REPO) == record


def test_verify_names_a_changed_file(tmp_path: Path):
    fetch(tmp_path, FakeHub())
    (llm_dir(tmp_path, REPO) / "model-00001.safetensors").write_bytes(b"\x09")

    with pytest.raises(ValueError, match="model-00001.safetensors"):
        verify_llm(tmp_path, REPO)


def test_verify_names_a_missing_file(tmp_path: Path):
    fetch(tmp_path, FakeHub())
    (llm_dir(tmp_path, REPO) / "config.json").unlink()

    with pytest.raises(ValueError, match="config.json"):
        verify_llm(tmp_path, REPO)


def test_final_json_is_the_answer_after_any_reasoning():
    raw = 'analysis The {ACL} looks intact.assistantfinal{"ACL": {"status": "absent"}}'

    assert final_json(raw) == '{"ACL": {"status": "absent"}}'


def test_final_json_of_a_bare_answer_is_the_answer():
    assert final_json(' {"a": [1, {"b": 2}]}\n') == '{"a": [1, {"b": 2}]}'


def test_final_json_of_text_without_a_closing_object_is_empty():
    assert final_json('{"a": 1} and then the model ran out of tokens {"b"') == ""
