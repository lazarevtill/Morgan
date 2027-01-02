"""The confidence replay must only open its disposable fixture."""

import runpy
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from morgan_brain.composition import build_memory_context

CHECKER = (
    Path(__file__).resolve().parents[2] / "docs/measurements/2027-01-01-recall-confidence/check.py"
)


async def test_lowercase_override_cannot_redirect_replay(tmp_path, monkeypatch):
    run = runpy.run_path(str(CHECKER))["run"]
    sentinel = tmp_path / "sentinel.db"
    sentinel.write_bytes(b"untouched")
    monkeypatch.setenv("morgan_temporal_db_url", f"sqlite:///{sentinel.as_posix()}")

    async def check_database(settings, *_):
        with closing(build_memory_context(settings).conn) as conn:
            return Path(conn.execute("PRAGMA database_list").fetchone()[2])

    with patch.dict(run.__globals__, replay=check_database):
        opened = await run(str(tmp_path), "cedar", None)
    assert opened == tmp_path / "morgan.db"
    assert sentinel.read_bytes() == b"untouched"
