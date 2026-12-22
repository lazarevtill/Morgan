"""Forget takes a snapshot before it erases, on both surfaces.

Forget is project-grain erasure with no undo. The snapshot is the undo.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from morgan_brain.composition import build_memory_context, sqlite_path
from morgan_brain.config import Settings, settings_for
from morgan_brain.memory import migrations, snapshot
from morgan_brain.memory.gate import ChangedSinceSnapshot
from morgan_brain.memory.migrations import DatabaseNeedsMigration
from morgan_brain.memory.module import MemoryModule
from morgan_brain.models import Memory
from morgan_brain.surfaces.cli.__main__ import main
from morgan_brain.surfaces.cli.commands import cmd_forget


def test_cli_forget_writes_a_snapshot_before_erasing(tmp_path, monkeypatch, capsys):
    _a_database_with_one_memory(tmp_path, monkeypatch)

    assert main(["forget", "--project", "p", "--json"]) == 0

    payload = _json(capsys)
    snapshot = Path(payload["snapshot"])
    assert snapshot.is_file()
    assert _memories_in(snapshot) == 1 and payload["memories"] == 1


async def test_the_mcp_tool_does_the_same(tmp_path, monkeypatch):
    settings = _a_database_with_one_memory(tmp_path, monkeypatch)

    result = await cmd_forget(argparse.Namespace(all_projects=False), settings, "p")

    assert _is_file(Path(result["snapshot"]))


async def test_a_read_only_database_refuses_before_any_snapshot_is_written(tmp_path, monkeypatch):
    """A read-only context refuses *before* the snapshot is taken, so a forget that cannot
    run leaves no undo file behind either."""
    settings = _a_read_only_database(tmp_path, monkeypatch)

    with pytest.raises(DatabaseNeedsMigration):
        await cmd_forget(argparse.Namespace(all_projects=False), settings, "p")

    assert _snapshot_files(Path(settings.snapshot_dir)) == []


@pytest.mark.parametrize("all_projects", [False, True])
async def test_a_memory_stored_after_the_snapshot_is_not_erased(
    tmp_path, monkeypatch, all_projects
):
    """The snapshot is the only undo, so a memory missing from it must not be erased."""
    settings = _a_database_with_one_memory(tmp_path, monkeypatch)
    take = snapshot.take

    def another_process_writes_after_it(*args: Any, **kwargs: Any) -> Any:
        taken = take(*args, **kwargs)
        with sqlite3.connect(sqlite_path(settings.temporal_db_url)) as other:
            other.execute("UPDATE memories SET content = 'changed since' WHERE project = 'p'")
        other.close()
        return taken

    monkeypatch.setattr(snapshot, "take", another_process_writes_after_it)
    with pytest.raises(ChangedSinceSnapshot, match="nothing was erased"):
        await cmd_forget(argparse.Namespace(all_projects=all_projects), settings, "p")
    assert _memories_in(Path(sqlite_path(settings.temporal_db_url))) == 1


async def test_all_projects_are_erased_together_or_not_at_all(tmp_path, monkeypatch):
    settings = _a_database_with_one_memory(tmp_path, monkeypatch)
    ctx = build_memory_context(settings)
    await ctx.gate.store(
        Memory(user_id=settings.owner_user_id, project="q", content="a second project")
    )
    ctx.conn.close()
    erase = MemoryModule._erase

    def fails_on_the_second(self: MemoryModule, *args: Any, project: str, **kwargs: Any) -> None:
        if project == "q":
            raise RuntimeError("the disk is full")
        erase(self, *args, project=project, **kwargs)

    monkeypatch.setattr(MemoryModule, "_erase", fails_on_the_second)
    with pytest.raises(RuntimeError, match="disk is full"):
        await cmd_forget(argparse.Namespace(all_projects=True), settings, "p")
    assert _memories_in(Path(sqlite_path(settings.temporal_db_url))) == 2

    monkeypatch.setattr(MemoryModule, "_erase", erase)
    result = await cmd_forget(argparse.Namespace(all_projects=True), settings, "p")
    assert (result["projects"], result["memories"]) == (["p", "q"], 2)


def _a_database_with_one_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("MORGAN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MORGAN_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.setenv("MORGAN_EMBEDDING_BACKEND", "hash")
    settings = settings_for("cli")

    async def seed() -> None:
        ctx = build_memory_context(settings)
        try:
            await ctx.gate.store(
                Memory(
                    user_id=settings.owner_user_id,
                    project="p",
                    content="a harbor mirror note",
                )
            )
        finally:
            ctx.conn.close()

    _run_isolated(seed())
    return settings


def _a_read_only_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """One memory in project ``p`` at ``user_version`` 2, under code whose step 3 is heavy --
    the same fixture shape as ``test_read_only_refuses_before_work.py``."""
    monkeypatch.setenv("MORGAN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MORGAN_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.setenv("MORGAN_EMBEDDING_BACKEND", "hash")

    version_two = migrations._STEPS[:2]
    monkeypatch.setattr(migrations, "_STEPS", version_two)
    settings = settings_for("cli")

    async def seed() -> None:
        ctx = build_memory_context(settings)
        try:
            await ctx.gate.store(
                Memory(
                    user_id=settings.owner_user_id,
                    project="p",
                    content="a harbor mirror note",
                )
            )
        finally:
            ctx.conn.close()

    _run_isolated(seed())

    heavy = migrations.Step(3, "a heavy step", True, lambda c, s: None)
    monkeypatch.setattr(migrations, "_STEPS", (*version_two, heavy))
    return settings_for("cli")


def _run_isolated(coro: Any) -> Any:
    """Run *coro* to completion whether or not an event loop is already running here.

    A sync test has none; an ``async def`` test under ``asyncio_mode = auto`` already has
    one, and ``asyncio.run`` refuses to nest inside it.
    """
    result: list[Any] = []
    error: list[BaseException] = []

    def _runner() -> None:
        try:
            result.append(asyncio.run(coro))
        except BaseException as exc:  # noqa: BLE001 -- re-raised on the calling thread below
            error.append(exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result[0]


def _is_file(path: Path) -> bool:
    """A plain function, not an inline ``Path.is_file()``: ruff's ASYNC240 flags a blocking
    pathlib call written directly in an ``async def`` test body."""
    return path.is_file()


def _snapshot_files(directory: Path) -> list[Path]:
    """Same reason as ``_is_file`` -- a plain function keeps the blocking glob out of the
    ``async def`` test body."""
    return list(directory.glob("*.db"))


def _memories_in(db_path: Path) -> int:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        return int(conn.execute("SELECT count(*) FROM memories").fetchone()[0])
    finally:
        conn.close()


def _json(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out)
