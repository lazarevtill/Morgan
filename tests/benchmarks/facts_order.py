"""Run --dev first from each clean checkout. Compare CLI hashes and ordered MCP ID pairs."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import subprocess
import sys
from contextlib import chdir, closing
from datetime import UTC, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from sqlite3 import sqlite_version
from tempfile import TemporaryDirectory

from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.models import TemporalFact
from morgan_brain.surfaces import mcp_server
from morgan_brain.surfaces.cli.commands import cmd_facts

SCOPES = {
    "default": {},
    "p": {"project": "p"},
    "filtered": {"project": "p", "subject": "dock"},
    "all": {"all_projects": True},
    "empty": {"project": "empty"},
}
HOUR = 3_600_000_000


async def populate(settings, seed, mixed):
    if seed == 6203:
        anchor, offsets = datetime(2025, 8, 21, 10, tzinfo=UTC), (0, 540, 345, -210, 330, -720)
    else:
        anchor = datetime(2024, 2, 29, 0, 30, tzinfo=UTC)
        offsets = (-480, 330, -270, 345, -180, 840)
    start = anchor - timedelta(days=2)
    ranks, rows = {}, {}
    order = list(range(64))
    random.Random(seed).shuffle(order)  # noqa: S311 - deterministic synthetic writes
    ctx = build_memory_context(settings)
    with closing(ctx.conn):
        for key in order:
            block, i = divmod(key, 16)
            project = ("p", "personal", "q", "p")[block]
            user = "owner" if block < 3 else "other"
            identity = f"{seed}-{key}"
            # One microsecond apart at 1/2. Equal instants with different offsets at 3/4.
            ranks[identity] = block - {2: HOUR + 1, 4: 3 * HOUR}.get(i, i * HOUR)
            offset = offsets[i % len(offsets)] if mixed else 0
            instant = anchor + timedelta(microseconds=ranks[identity])
            recorded = instant.astimezone(timezone(timedelta(minutes=offset)))
            fact = TemporalFact(
                id=identity,
                user_id=user,
                project=project,
                subject="dock" if i < 8 else "route",
                predicate=f"key{i}",
                object=f"entry {key}",
                source=("user_stated", "tool_observed")[i % 2],
                author_id=user,
                valid_from=start,
            )
            await ctx.gate.upsert_fact(fact, now=recorded)
            if user == "owner":
                row = fact.model_dump(mode="json", exclude={"user_id", "created_at"})
                row["recorded_at"] = row["last_confirmed"] = recorded.isoformat()
                row.update(valid_from=start.isoformat(), support_state="intrinsic")
                rows[identity] = row
    return ranks, rows


async def check(settings, seed, mixed):
    ranks, rows = await populate(settings, seed, mixed)
    server = mcp_server.build_server(settings)
    cases, cli = {}, {}
    for name, params in SCOPES.items():
        project = params.get("project", "personal")
        args = argparse.Namespace(subject=params.get("subject"), all_projects=name == "all")
        full = cli[name] = await cmd_facts(args, settings, project)
        assert full["project"] == project and full["all_projects"] == args.all_projects
        truth = {
            k: r
            for k, r in rows.items()
            if (name == "all" or r["project"] == project)
            and (not args.subject or r["subject"] == args.subject)
        }
        incoming = [f["id"] for f in full["facts"]]
        assert len(incoming) == len(truth) and {f["id"]: f for f in full["facts"]} == truth
        ordered = sorted(incoming, key=ranks.__getitem__, reverse=True)
        for limit in (1, 2, 7, None, 200):
            expected = ordered[: limit or 50]
            query = params if limit is None else {**params, "limit": limit}
            actual = await server.call_tool("facts", query)
            ids = [row["id"] for row in actual["facts"]]
            assert len(set(ids)) == len(ids) == len(expected)
            kept = [{k: v for k, v in truth[key].items() if v not in (None, [])} for key in ids]
            assert actual == {**full, "facts": kept, "remaining": len(truth) - len(ids)}
            cases[f"{name}/{limit or 'default'}"] = [expected, ids]
    cli_hash = hashlib.sha256(json.dumps(cli, sort_keys=True).encode()).hexdigest()
    return {"cli": cli_hash, "passed": sum(a == b for a, b in cases.values()), "cases": cases}


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["--dev"], ["--holdout"]):
        raise SystemExit("Run with assertions enabled and --dev or --holdout")
    seed = 6203 if sys.argv[1] == "--dev" else 9151
    assert Path(mcp_server.__file__).resolve() == Path.cwd() / "morgan_brain/surfaces/mcp_server.py"
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    versions = [python_version(), sqlite_version, version("mcp"), version("sqlite-vec")]
    assert versions == ["3.12.3", "3.45.1", "1.30.0", "0.1.9"]
    (cpu,) = os.sched_getaffinity(0)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {"head": head, "seed": seed, "runner": runner, "versions": versions, "cpu": cpu}
    for name in ("utc", "mixed"):
        with TemporaryDirectory() as tmp, chdir(tmp):
            settings = Settings(
                data_dir=tmp, temporal_db_url="", embedding_backend="none", owner_user_id="owner"
            )
            result[name] = asyncio.run(check(settings, seed, name == "mixed"))
    assert result["utc"]["passed"] == 25
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
