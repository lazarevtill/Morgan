"""Compare the ordered digest between clean checkouts. Only missing zeros are restored."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
from contextlib import chdir, closing
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp.shared.memory import create_connected_server_and_client_session
from pydantic_core import to_json

import morgan_brain
from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.history import SessionHistoryStore
from morgan_brain.models import Memory, TemporalFact
from morgan_brain.surfaces.cli.commands import cmd_recall
from morgan_brain.surfaces.mcp_server import build_server
from morgan_brain.surfaces.team_models import StoreSettings

START = datetime(2025, 1, 2, tzinfo=UTC)
EDGE = START + timedelta(days=1)


def require(condition, field):
    if not condition:
        raise ValueError(f"Confidence replay mismatch in {field}")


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
    require(
        len(rows) == len(expected) and {r["id"] for r in rows} == expected.keys(), "expected IDs"
    )
    missing = 0
    for row in rows:
        require(row["project"] == project, "project")
        value = expected[row["id"]]
        if value is None:
            require(
                ("confidence" not in row) if compact else row["confidence"] is None,
                "unset confidence",
            )
        elif compact and value == 0 and "confidence" not in row:
            missing += 1
            row["confidence"] = 0.0
        else:
            require(
                isinstance(row["confidence"], float) and row["confidence"] == value,
                "numeric confidence",
            )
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
            require(not evidence.missing_ids, "evidence availability")
            digest.update(to_json([current, evidence.records]))
            args = argparse.Namespace(
                query=term, top_k=8, all_projects=False, effective_at=at.isoformat()
            )
            cli = await cmd_recall(args, settings, project)
            verify(cli["results"], expected, project)
            if term == "glacier":
                require(
                    len(cli["results"][0]["content"]) == 800 + int(at == EDGE), "full text length"
                )
            digest.update(to_json(cli))
            for tool, params in (
                ("facts", {"subject": term}),
                ("evidence", {"ids": list(expected)}),
                ("recall", {"query": term, "top_k": 8}),
            ):
                params.update(project=project, effective_at=at.isoformat())
                direct = await server.call_tool(tool, params)
                sdk = await session.call_tool(tool, params)
                require(not sdk.isError and len(sdk.content) == 1, "SDK result")
                require(to_json(direct) == to_json(sdk.structuredContent), "structured content")
                require(
                    sdk.content[0].text.encode() == to_json(direct, indent=indent), "text layout"
                )
                if tool == "recall":
                    size += len(sdk.model_dump_json(by_alias=True, exclude_none=True).encode())
                    for row, full in zip(direct["results"], cli["results"], strict=True):
                        require(
                            row["id"] == full["id"] and row["content"] == full["content"][:800],
                            "ordered records",
                        )
                        require(
                            row.get("truncated", False) == (len(full["content"]) > 800),
                            "truncation flag",
                        )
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
    # Use only explicit inputs so the CLI and MCP share the fixture's database.
    settings = StoreSettings(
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
    require(before == db.read_bytes(), "database after reads")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "held"))
    parser.add_argument("--revision", required=True, help="Clean Git head from the replay recipe")
    parser.add_argument("--compact", action="store_true", help="Require the #198 text layout")
    args = parser.parse_args()
    configure_logging(logging.CRITICAL)
    require(
        Path(morgan_brain.__file__).resolve().parent == Path.cwd() / "morgan_brain", "package path"
    )
    head = args.revision
    require(len(head) == 40 and set(head) <= set("0123456789abcdef"), "revision")
    for key in list(os.environ):
        if key.upper().startswith(("MORGAN_", "FASTMCP_")):
            del os.environ[key]
    with TemporaryDirectory() as tmp, chdir(tmp):
        for key in ("HOME", "XDG_CONFIG_HOME", "USERPROFILE"):
            os.environ[key] = tmp
        owner = "cedar" if args.split == "dev" else "birch"
        out = asyncio.run(run(tmp, owner, None if args.compact else 2))
    print(
        json.dumps(
            dict(head=head, split=args.split, compact=args.compact, sdk=version("mcp"), **out)
        )
    )
