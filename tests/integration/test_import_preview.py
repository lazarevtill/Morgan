"""Preview a synthetic exporter fixture through the public CLI without touching memory."""

from __future__ import annotations

import hashlib
import json
import stat
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from morgan_brain.app import chatgpt_import
from morgan_brain.app.chatgpt_import import (
    ARCHIVE_PROJECT,
    HOLDOUT_PROJECT,
    MAX_EMBED_CHARS,
    is_held_out,
)
from tests.integration.test_cli import _hash_env, _run


def _conversation(identity: str, turns: list[tuple[str, str]]) -> dict:
    return {
        "conversation_id": identity,
        "mapping": {
            str(i): {
                "message": {
                    "id": f"{identity}-{i}",
                    "author": {"role": role},
                    "channel": "final",
                    "create_time": 1700000000 + i,
                    "content": {"content_type": "text", "parts": [text]},
                }
            }
            for i, (role, text) in enumerate(turns)
        },
    }


def _fixture(path: Path) -> None:
    ids = [f"fixture-{i}" for i in range(50)]
    kept = next(identity for identity in ids if not is_held_out(identity))
    held = next(identity for identity in ids if is_held_out(identity))
    path.write_text(
        json.dumps(
            [
                _conversation(kept, [("user", "private example text"), ("tool", "ignored")]),
                _conversation(held, [("assistant", "x" * (MAX_EMBED_CHARS + 1))]),
            ]
        ),
        encoding="utf-8",
    )


def test_preview_counts_match_fresh_import_and_leave_existing_database_untouched(tmp_path: Path):
    archive = tmp_path / "synthetic.json"
    _fixture(archive)
    data = tmp_path / "data"
    env = _hash_env(data)
    args = ["import", str(archive), "--preview", "--json"]
    # Deliberately unusable settings: the preview must not need configuration or a model.
    offline = {**env, "MORGAN_EMBEDDING_BACKEND": "invalid"}
    result = _run(args, offline, tmp_path)
    assert result.returncode == 0, result.stderr
    assert not data.exists()
    assert "private example text" not in result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["schema_version"] == "morgan.import-preview.v1"
    assert report["preview_only"] is True
    archive_count, holdout_count = (
        report["projects"][project] for project in (ARCHIVE_PROJECT, HOLDOUT_PROJECT)
    )
    assert archive_count == {
        "conversations": 1,
        "eligible_turns": 1,
        "filtered_turns": 1,
        "candidate_chunks": 1,
        "credential_refused_turns": 0,
        "unresolved_user_turns": 1,
    }
    assert holdout_count["conversations"] == 1
    assert holdout_count["candidate_chunks"] == 2
    imported = _run(["import", str(archive), "--json"], env, tmp_path)
    assert imported.returncode == 0, imported.stderr
    assert json.loads(imported.stdout)["memories"] == (
        archive_count["candidate_chunks"] + holdout_count["candidate_chunks"]
    )
    before = {
        path: hashlib.sha256(path.read_bytes()).digest()
        for path in data.rglob("*")
        if path.is_file()
    }
    assert before
    later = _run(args, offline, tmp_path)
    assert later.returncode == 0 and json.loads(later.stdout) == report
    after = {
        path: hashlib.sha256(path.read_bytes()).digest()
        for path in data.rglob("*")
        if path.is_file()
    }
    assert before == after


def test_preview_filters_credential_like_turn_without_echoing_it(tmp_path: Path):
    archive = tmp_path / "fixture.json"
    marker = "sk-" + "proj-" + "f" * 36
    archive.write_text(json.dumps([_conversation("test", [("user", marker)])]), encoding="utf-8")
    data = tmp_path / "data"
    result = _run(["import", str(archive), "--preview", "--json"], _hash_env(data), tmp_path)
    assert result.returncode == 0
    assert marker not in result.stdout + result.stderr
    counts = json.loads(result.stdout)["projects"]
    assert sum(c["credential_refused_turns"] for c in counts.values()) == 1
    assert sum(c["candidate_chunks"] for c in counts.values()) == 0
    assert not data.exists()


def test_invalid_export_preview_is_sanitized_and_does_not_open_database(tmp_path: Path):
    archive = tmp_path / "fixture.json"
    archive.write_text("invalid private example", encoding="utf-8")
    data = tmp_path / "data"
    result = _run(["import", str(archive), "--preview", "--json"], _hash_env(data), tmp_path)
    assert result.returncode == 1
    assert "error" in json.loads(result.stdout)
    assert "private example" not in result.stdout + result.stderr
    assert not data.exists()


def test_preview_bounds_each_request_and_continues_after_short_reads():
    class ShortReads(BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 64 * 1024
            return super().read(min(size, 127))

    archive = Mock(spec=Path)
    archive.open.return_value = ShortReads(b"[" + b" " * 1022 + b"]")
    assert chatgpt_import.preview_chatgpt(archive)["preview_only"]
    archive.open.assert_called_once_with("rb")


@pytest.mark.parametrize(
    ("mode", "hint", "first"),
    [
        (stat.S_IFREG, 70_000, 70_000),  # Grew after the size check.
        (stat.S_IFREG, 80_000, 80_000),  # Truncated after the size check.
        (stat.S_IFREG, 8 * 1024 * 1024, 8 * 1024 * 1024),
        (stat.S_IFREG, 8 * 1024 * 1024 + 1, 64 * 1024),
        (stat.S_IFIFO, 70_000, 64 * 1024),
    ],
)
def test_preview_size_hint_only_changes_the_first_request(mode, hint, first):
    archive = Mock(spec=Path)
    source = BytesIO(b"[" + b" " * 74_998 + b"]")
    archive.open.return_value = source
    with (
        patch.object(source, "fileno", return_value=42),
        patch("os.fstat", return_value=Mock(st_mode=mode, st_size=hint)) as inspect,
        patch.object(source, "read", wraps=source.read) as read,
    ):
        assert chatgpt_import.preview_chatgpt(archive)["preview_only"]
    sizes = [call.args[0] for call in read.call_args_list]
    assert sizes == [first] + [64 * 1024] * (2 if first < 75_000 else 1)
    inspect.assert_called_once_with(42)


def test_preview_checks_for_growth_at_the_hinted_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(chatgpt_import, "MAX_PREVIEW_BYTES", 70_000)
    archive = tmp_path / "fixture.json"
    archive.write_bytes(b"[]" + b" " * 69_998 + b"\xff")
    with (
        patch("os.fstat", return_value=Mock(st_mode=stat.S_IFREG, st_size=70_000)),
        pytest.raises(ValueError, match="preview size limit"),
    ):
        chatgpt_import.preview_chatgpt(archive)


def test_preview_enforces_file_bound_without_large_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(chatgpt_import, "MAX_PREVIEW_BYTES", 4)
    archive = tmp_path / "fixture.json"
    archive.write_bytes(b"[  ]")
    assert chatgpt_import.preview_chatgpt(archive)["preview_only"]
    archive.write_bytes(b"[  ]\xff")  # Excess size must be refused before UTF-8 decoding.
    with pytest.raises(ValueError, match="preview size limit"):
        chatgpt_import.preview_chatgpt(archive)
