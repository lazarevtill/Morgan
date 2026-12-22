"""Exercise SDK, MCP stdio and CLI against a new 10,000-note scratch database."""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.models import Memory, MemorySource, OriginKind

OWNER = "morgan-scale-owner"
TOTAL = 10_000
ALPHA = 8_000
ALPHA_IDS = ("scale-note-00000", "scale-note-01700", "scale-note-04000", "scale-note-07999")
BETA_IDS = ("scale-note-08000", "scale-note-09999")
HANDOFF = "stdio-handoff"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def scratch_db_url(root: Path) -> str:
    return f"sqlite:///{(root / 'db' / 'morgan.db').resolve().as_posix()}"


def environment(root: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "PYTHONPATH") if k in os.environ}
    env.update(
        MORGAN_DATA_DIR=str(root / "db"),
        MORGAN_TEMPORAL_DB_URL=scratch_db_url(root),
        MORGAN_SNAPSHOT_DIR=str(root / "snapshots"),
        MORGAN_OWNER_USER_ID=OWNER,
        MORGAN_EMBEDDING_BACKEND="hash",
        MORGAN_EMBEDDING_DIM="64",
        HOME=str(root),
    )
    return env


async def cli(root: Path, env: dict[str, str], *args: str) -> dict[str, Any]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "morgan_brain.surfaces.cli",
        *args,
        "--json",
        cwd=root,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(), 90)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    require(process.returncode == 0, "A scratch CLI command failed")
    value = json.loads(out)
    if not isinstance(value, dict):
        raise TypeError("Expected CLI JSON object")
    return value


async def seed(root: Path) -> float:
    context = build_memory_context(
        Settings(
            data_dir=str(root / "db"),
            temporal_db_url=scratch_db_url(root),
            snapshot_dir=str(root / "snapshots"),
            owner_user_id=OWNER,
            embedding_backend="hash",
            embedding_dim=64,
        )
    )
    start = time.monotonic()
    try:
        for i in range(TOTAL):
            await context.gate.store(
                Memory(
                    id=f"scale-note-{i:05}",
                    user_id=OWNER,
                    project="alpha" if i < ALPHA else "beta",
                    content=f"Synthetic archive entry {i:05} assigned to station-{i % 113:03}.",
                    author_id="scale-fixture",
                    source=MemorySource.USER_STATED,
                    origin_kind=OriginKind.IMPORT,
                )
            )
    finally:
        context.conn.close()
    return time.monotonic() - start


async def stdio(root: Path, env: dict[str, str]) -> list[float]:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "morgan_brain.surfaces.mcp_server", "--transport", "stdio"],
        env=env,
        cwd=str(root),
    )
    times = []
    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(parameters))
        client = await stack.enter_async_context(
            ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30))
        )
        await client.initialize()
        for _ in range(30):
            start = time.monotonic()
            response = await client.call_tool(
                "evidence", {"ids": [*ALPHA_IDS, *BETA_IDS], "project": "alpha"}
            )
            require(not response.isError, "Stdio evidence request failed")
            payload = json.loads("".join(c.text for c in response.content if c.type == "text"))
            require(
                set(payload["missing_ids"]) == set(BETA_IDS)
                and len(payload["results"]) == len(ALPHA_IDS),
                "Stdio evidence did not keep projects separate",
            )
            times.append(1000 * (time.monotonic() - start))
        saved = await client.call_tool(
            "remember",
            {"text": "Scale run MCP durable handoff.", "project": "alpha", "event_id": HANDOFF},
        )
        require(not saved.isError, "Stdio write failed")
    return times


async def verify_recovery(root: Path, env: dict[str, str]) -> int:
    handoff = await cli(root, env, "evidence", HANDOFF, "--project", "alpha")
    require(not handoff["missing_ids"], "A fresh CLI did not see the MCP note")
    forgotten = await cli(root, env, "forget", "--project", "alpha")
    require(forgotten["memories"] == ALPHA + 1, "Unexpected forget count")
    after = await cli(root, env, "evidence", *ALPHA_IDS, "--project", "alpha")
    require(set(after["missing_ids"]) == set(ALPHA_IDS), "Removed notes remained visible")
    retained = await cli(root, env, "evidence", *BETA_IDS, "--project", "beta")
    require(not retained["missing_ids"], "Forget removed unrelated notes")
    restored = await cli(root, env, "restore", forgotten["snapshot"], "--yes")
    require(restored["after"]["memories"] == TOTAL + 1, "Snapshot restored wrong count")
    last = await cli(root, env, "evidence", *ALPHA_IDS, HANDOFF, "--project", "alpha")
    require(not last["missing_ids"], "Snapshot did not restore evidence")
    return int(restored["after"]["memories"])


async def exercise(root: Path) -> dict[str, object]:
    env = environment(root)
    seed_seconds = await seed(root)
    other = await cli(
        root,
        {**env, "MORGAN_OWNER_USER_ID": "other-owner"},
        "evidence",
        *ALPHA_IDS,
        "--project",
        "alpha",
    )
    require(set(other["missing_ids"]) == set(ALPHA_IDS), "Notes visible to another owner")
    times = await stdio(root, env)
    restored = await verify_recovery(root, env)
    return {
        "sdk_seeded": TOTAL,
        "stdio_written": 1,
        "stdio_evidence_repetitions": len(times),
        "stdio_p50_ms": round(statistics.median(times), 2),
        "seed_seconds": round(seed_seconds, 2),
        "forgotten": ALPHA + 1,
        "retained": TOTAL - ALPHA,
        "restored": restored,
        "other_project_and_owner_filtered": True,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="morgan-core-scale-") as scratch:
        print(json.dumps(asyncio.run(exercise(Path(scratch).resolve())), indent=2))
