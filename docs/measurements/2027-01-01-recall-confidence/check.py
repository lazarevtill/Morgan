"""Compare the ordered digest between clean checkouts. Only missing zeros are restored."""

# ruff: noqa: S101,S607 -- assertions are mandatory and Git uses fixed read-only arguments.

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
from contextlib import chdir, closing
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp.shared.memory import create_connected_server_and_client_session
from pydantic_core import to_json

import morgan_brain
from morgan_brain.composition import build_memory_module
from morgan_brain.config import Settings
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.history import SessionHistoryStore
from morgan_brain.models import Memory, TemporalFact
from morgan_brain.surfaces.cli.commands import cmd_recall
from morgan_brain.surfaces.mcp_server import build_server

START = datetime(2025, 1, 2, tzinfo=UTC)
EDGE = START + timedelta(days=1)


async def seed(gate, owner):
    cases = []
    terms = ("lagoon", "beacon") if owner == "cedar" else ("tundra", "summit")
    for project in ("personal", "team"):
        for backed, term in enumerate(terms):
            scope = {"user_id": owner, "project": project, "author_id": owner}
            key = f"{owner}-{project}-{term}"
            event = Memory(**scope, id=key, content=term, source="user_stated", created_at=START)
            await gate.store(event)
            await gate.store(event.model_copy(update={"user_id": "other", "id": key + "-foreign"}))
            expected = {}
            for i, conf in enumerate((0.0, 0.125, 0.5, 1.0)):
                fact = TemporalFact(
                    **scope,
                    id=f"{key}-{i}",
                    subject=term,
                    predicate=f"level{i}",
                    object="report",
                    confidence=conf,
                    valid_from=START,
                    source="agent_inferred" if backed else "user_stated",
                    support_event_ids=[key] if backed else [],
                )
                await gate.upsert_fact(fact, now=START)
                expected[fact.id] = conf
            cases.append((project, term, EDGE, expected | {key: None}))
    if owner == "birch":
        for i, (at, conf) in enumerate(((START, 0.0), (EDGE, 0.75))):
            fact = TemporalFact(
                user_id=owner,
                project="team",
                id=f"birch-history-{i}",
                author_id=owner,
                source="user_stated",
                subject="glacier",
                predicate="status",
                object="x" * (800 + i - len("glacier status ")),
                confidence=conf,
                valid_from=at,
            )
            await gate.upsert_fact(fact, now=at)
            cases.append(("team", "glacier", EDGE - timedelta(microseconds=1 - i), {fact.id: conf}))
    return cases


def verify(rows, expected, project, *, compact=False):
    assert len(rows) == len(expected) and {r["id"] for r in rows} == expected.keys()
    missing = 0
    for row in rows:
        assert row["project"] == project
        value = expected[row["id"]]
        if value is None:
            assert ("confidence" not in row) if compact else row["confidence"] is None
        elif compact and value == 0 and "confidence" not in row:
            missing += 1
            row["confidence"] = 0.0
        else:
            assert isinstance(row["confidence"], float) and row["confidence"] == value
    return missing


async def replay(settings, gate, cases, indent):
    server = build_server(settings)
    missing = size = 0
    async with create_connected_server_and_client_session(server.mcp) as session:
        discovery = (await session.list_tools()).model_dump_json(by_alias=True).encode()
        digest = hashlib.sha256(discovery)
        for project, term, at, expected in cases:
            facts = {k: v for k, v in expected.items() if v is not None}
            scope = {"project": project, "user_id": settings.owner_user_id, "effective_at": at}
            current = await gate.current_facts(**scope, subject=term)
            evidence = await gate.evidence(**scope, evidence_ids=list(expected))
            verify([f.model_dump() for f in current], facts, project)
            verify([m.model_dump() for m in evidence.records], expected, project)
            assert not evidence.missing_ids
            digest.update(to_json([current, evidence.records]))
            args = argparse.Namespace(
                query=term, top_k=8, all_projects=False, effective_at=at.isoformat()
            )
            cli = await cmd_recall(args, settings, project)
            verify(cli["results"], expected, project)
            if term == "glacier":
                assert len(cli["results"][0]["content"]) == 800 + int(at == EDGE)
            digest.update(to_json(cli))
            for tool, params in (
                ("facts", {"subject": term}),
                ("evidence", {"ids": list(expected)}),
                ("recall", {"query": term, "top_k": 8}),
            ):
                params.update(project=project, effective_at=at.isoformat())
                direct = await server.call_tool(tool, params)
                sdk = await session.call_tool(tool, params)
                assert not sdk.isError and len(sdk.content) == 1
                assert to_json(direct) == to_json(sdk.structuredContent)
                assert sdk.content[0].text.encode() == to_json(direct, indent=indent)
                if tool == "recall":
                    size += len(sdk.model_dump_json(by_alias=True, exclude_none=True).encode())
                    for row, full in zip(direct["results"], cli["results"], strict=True):
                        assert row["id"] == full["id"] and row["content"] == full["content"][:800]
                        assert row.get("truncated", False) == (len(full["content"]) > 800)
                    missing += verify(direct["results"], expected, project, compact=True)
                    sdk.structuredContent = direct
                    sdk.content[0].text = to_json(direct, indent=indent).decode()
                elif tool == "facts":
                    verify(direct["facts"], facts, project)
                else:
                    verify(direct["results"], expected, project)
                digest.update(sdk.model_dump_json(by_alias=True).encode())
    values = [v for *_, ids in cases for v in ids.values()]
    return {
        "queries": len(cases),
        "zeros": values.count(0),
        "positives": sum(bool(v) for v in values),
        "episodic": values.count(None),
        "omissions": missing,
        "recall_bytes": size,
        "normalized_sha256": digest.hexdigest(),
        "discovery_sha256": hashlib.sha256(discovery).hexdigest(),
    }


async def run(tmp, owner, indent):
    settings = Settings(
        _env_file=None,
        data_dir=tmp,
        embedding_backend="none",
        owner_user_id=owner,
        embedding_dim=16,
    )
    db = Path(tmp) / "morgan.db"

    def gate(conn):
        return MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: START))

    with closing(open_db(str(db))) as conn:
        cases = await seed(gate(conn), owner)
        SessionHistoryStore(conn, clock=lambda: START)
    before = db.read_bytes()
    with closing(open_db(str(db))) as conn:
        report = await replay(settings, gate(conn), cases, indent)
    assert before == db.read_bytes()
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "held"))
    parser.add_argument("--compact", action="store_true", help="Require the #198 text layout")
    args = parser.parse_args()
    configure_logging(logging.CRITICAL)
    assert Path(morgan_brain.__file__).resolve().parent == Path.cwd() / "morgan_brain"
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for key in list(os.environ):
        if key.startswith(("MORGAN_", "FASTMCP_")):
            del os.environ[key]
    with TemporaryDirectory() as tmp, chdir(tmp):
        for key in ("HOME", "XDG_CONFIG_HOME", "USERPROFILE"):
            os.environ[key] = tmp
        owner = "cedar" if args.split == "dev" else "birch"
        out = asyncio.run(run(tmp, owner, None if args.compact else 2))
    print(json.dumps(dict(head=head, **vars(args), sdk=version("mcp"), **out)))
