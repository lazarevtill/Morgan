"""Exercise the real local entry point without a scheduler, network or shared database."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemorySource


async def test_sleep_cli_scope_apply_and_read_only_preview(tmp_path):
    database = tmp_path / "test.db"
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("MORGAN_") and not name.lower().endswith("_proxy")
    }
    env.update(
        {
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "MORGAN_TEMPORAL_DB_URL": f"sqlite:///{database}",
            "MORGAN_EMBEDDING_BACKEND": "hash",
            "MORGAN_EMBEDDING_DIM": "16",
            "MORGAN_LLM_ENDPOINT": "http://127.0.0.1:1/v1",
            "PYTHONPATH": os.getcwd(),
        }
    )

    def call(*args):
        return subprocess.run(
            [sys.executable, "-m", "morgan_brain.sleep_cli", *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )

    scope = ("--user", "demo", "--project", "pilot")
    assert call("run", *scope, "--run-id", "one").returncode == 2
    assert not database.exists()
    assert call("preview", "--user", "demo", "--run-id", "one").returncode == 2
    conn = open_db(str(database))
    try:
        gate = MemoryGate(build_memory_module(conn, embedder=FakeEmbedder(dim=16), dim=16))
        await gate.store(
            Memory(
                id="sample",
                user_id="demo",
                project="separate",
                source=MemorySource.USER_STATED,
                author_id="person:demo",
                content="Synthetic receipt fixture.",
                created_at=datetime.now(UTC),
            )
        )
    finally:
        conn.close()
    before = database.read_bytes()
    preview = call("preview", *scope, "--run-id", "one")
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout)["receipt"] is None
    assert database.read_bytes() == before

    wrong_scope = call("enqueue", *scope, "--event-id", "sample")
    assert wrong_scope.returncode == 0, wrong_scope.stderr
    assert json.loads(wrong_scope.stdout)["enqueued"] == 0

    own_scope = call("enqueue", "--user", "demo", "--project", "separate", "--event-id", "sample")
    assert own_scope.returncode == 0, own_scope.stderr
    assert json.loads(own_scope.stdout)["enqueued"] == 1

    empty = call("run", *scope, "--run-id", "one", "--apply")
    assert empty.returncode == 0, empty.stderr
    assert json.loads(empty.stdout)["receipt"]["shown"] == 0
    before = database.read_bytes()
    committed = call("preview", *scope, "--run-id", "one")
    assert committed.returncode == 0, committed.stderr
    assert json.loads(committed.stdout) == json.loads(empty.stdout)
    assert database.read_bytes() == before
