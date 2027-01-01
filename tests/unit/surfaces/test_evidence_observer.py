"""The archived observer must never use a caller-configured database."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "docs/measurements/2026-12-31-evidence-display"


@pytest.mark.parametrize("existing", [False, True])
def test_observer_ignores_ambient_settings(tmp_path, existing):
    sentinel = tmp_path / "external.db"
    if existing:
        with closing(sqlite3.connect(sentinel)) as conn:
            conn.execute("CREATE TABLE sentinel (value TEXT)")
            conn.execute("INSERT INTO sentinel VALUES ('unchanged')")
            conn.commit()
        before = sentinel.read_bytes()
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("MORGAN_")}
    env.update(
        PYTHONPATH=str(ROOT),
        MORGAN_TEMPORAL_DB_URL=f"sqlite:///{sentinel.as_posix()}",
        MORGAN_EMBEDDING_DIM="invalid",
        MORGAN_DB_BUSY_TIMEOUT_MS="invalid",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(REPORT / "observe.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines() == (REPORT / "candidate.json").read_bytes().splitlines()
    if existing:
        assert sentinel.read_bytes() == before
    else:
        assert not sentinel.exists()
    assert not list(tmp_path.glob("external.db-*"))
