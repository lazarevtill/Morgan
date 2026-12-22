"""The scale fixture must never write to an ambient database."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples import core_scale
from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.models import OriginKind


@pytest.mark.asyncio
async def test_scale_seed_is_bound_to_its_disposable_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other" / "morgan.db"
    scratch = tmp_path / "scratch"
    other_url = f"sqlite:///{other.as_posix()}"
    ctx = build_memory_context(
        Settings(temporal_db_url=other_url, embedding_backend="hash", embedding_dim=64)
    )
    ctx.conn.close()
    before = other.read_bytes()
    monkeypatch.setenv("MORGAN_TEMPORAL_DB_URL", other_url)
    monkeypatch.setenv("MORGAN_SNAPSHOT_DIR", str(tmp_path / "other-snapshots"))
    monkeypatch.setattr(core_scale, "TOTAL", 2)
    monkeypatch.setattr(core_scale, "ALPHA", 1)

    await core_scale.seed(scratch)

    assert other.read_bytes() == before
    assert core_scale.environment(scratch)["MORGAN_TEMPORAL_DB_URL"] == core_scale.scratch_db_url(
        scratch
    )
    ctx = build_memory_context(
        Settings(
            temporal_db_url=core_scale.scratch_db_url(scratch),
            embedding_backend="hash",
            embedding_dim=64,
        )
    )
    try:
        rows = ctx.conn.execute("SELECT project, origin_kind FROM memories ORDER BY id").fetchall()
        assert [tuple(row) for row in rows] == [
            ("alpha", OriginKind.IMPORT.value),
            ("beta", OriginKind.IMPORT.value),
        ]
    finally:
        ctx.conn.close()
