"""Check bounded facts in both insertion orders. Pass --ordered to require exact pages."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
from contextlib import chdir, closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import structlog
from mcp.shared.memory import create_connected_server_and_client_session

from morgan_brain import composition
from morgan_brain.config import Settings
from morgan_brain.memory.store.db import write_transaction
from morgan_brain.models import TemporalFact
from morgan_brain.surfaces.cli.commands import cmd_facts
from morgan_brain.surfaces.cli.payloads import compact_facts
from morgan_brain.surfaces.mcp_server import build_server

US = timedelta(microseconds=1)
T = datetime(2024, 4, 2, tzinfo=UTC)
FIRST = datetime.min.replace(tzinfo=UTC)
LAST = datetime.max.replace(tzinfo=UTC)
EXTREME = timedelta(days=1) - US
PANEL = {
    "rollover": [
        (T + timedelta(days=1), timedelta(hours=14)),
        (T + timedelta(hours=23), timedelta(hours=-8)),
    ],
    "equal": [
        (T, None),
        (T + timedelta(minutes=345), timedelta(minutes=345)),
        (T - timedelta(minutes=210), timedelta(minutes=-210)),
        (T, timedelta()),
    ],
    "seconds": [
        (T, timedelta(seconds=1, microseconds=1)),
        (T - timedelta(seconds=1), timedelta()),
        (T - 2 * US, -timedelta(seconds=1, microseconds=2)),
    ],
    "extreme": [
        (FIRST, EXTREME),
        (FIRST, timedelta()),
        (LAST - US, -EXTREME),
        (LAST, timedelta()),
    ],
    "missing": [None, (T, None), None],
    "bulk": [(T + i * US, timedelta(hours=4 if i % 2 else -4)) for i in range(201)],
    "other": [(LAST, -EXTREME)],
    "foreign": [(LAST, -EXTREME)],
}


def stamp(pair):
    if pair is None:
        return -(10**30)
    dt, offset = pair
    seconds = ((dt.toordinal() * 24 + dt.hour) * 60 + dt.minute) * 60 + dt.second
    return seconds * 1000000 + dt.microsecond - (offset or timedelta()) // US


def iso(pair):
    if pair is not None:
        dt, offset = pair
        return dt.replace(tzinfo=timezone(offset) if offset is not None else None).isoformat()
    return None


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


async def exercise(reverse):
    settings = Settings(
        data_dir=str(Path.cwd() / str(reverse)),
        temporal_db_url="",
        embedding_backend="none",
        owner_user_id="u",
    )
    ctx = composition.build_memory_context(settings)
    values = {
        f"{group}-{i}": item for group, pairs in PANEL.items() for i, item in enumerate(pairs)
    }
    assert len(values) == 219
    with closing(ctx.conn):
        for key in reversed(values) if reverse else values:
            group = key.split("-")[0]
            fact = TemporalFact(
                id=key,
                user_id="v" if group == "foreign" else "u",
                project="q" if group == "other" else "p",
                subject=group,
                predicate=key,
                object="\u6771" * 801 if key in ("rollover-1", "bulk-200") else key,
                source="user_stated",
                author_id="witness",
                confidence=0.75,
            )
            await ctx.gate.upsert_fact(fact, now=T)
        # Exercise historical metadata independently of live interval construction.
        with write_transaction(ctx.conn):
            ctx.conn.executemany(
                "UPDATE facts SET recorded_at=? WHERE id=?",
                [(iso(pair), key) for key, pair in values.items()],
            )
        before = ctx.conn.serialize()
        generation = ctx.gate.data_version()
        failures, expected, actual = [], [], []
        async with create_connected_server_and_client_session(build_server(settings).mcp) as client:
            for group in [g for g in PANEL if g not in ("foreign", "other")] + [
                "absent",
                "scoped",
                "all",
            ]:
                subject = None if group in ("scoped", "all") else group
                args = argparse.Namespace(subject=subject, all_projects=group == "all")
                raw = await cmd_facts(args, settings, "p")
                saved = digest(raw)
                rows = raw["facts"]
                allowed = {
                    k
                    for k in values
                    if not k.startswith("foreign-")
                    and (args.all_projects or not k.startswith("other-"))
                    and (subject is None or k.startswith(subject + "-"))
                }
                assert {f["id"] for f in rows} == allowed and len(rows) == len(allowed)
                assert all(f["recorded_at"] == iso(values[f["id"]]) for f in rows)
                ordered = sorted(rows, key=lambda f: -stamp(values[f["id"]]))
                for limit in (1, 2, None, 200):
                    size = limit or 50
                    opts = dict(project="p", **vars(args))
                    if limit is not None:
                        opts["limit"] = limit
                    response = await client.call_tool("facts", opts)
                    assert not response.isError
                    data = response.structuredContent
                    assert data == compact_facts(raw, limit=size) and digest(raw) == saved
                    assert data["remaining"] == max(0, len(rows) - size)
                    assert data["project"] == "p" and data["all_projects"] == args.all_projects
                    got = []
                    original = {f["id"]: f for f in rows}
                    for item in data["facts"]:
                        got.append(item["id"])
                        want = {
                            k: v for k, v in original[item["id"]].items() if v not in (None, [])
                        }
                        if len(want["object"]) > 800:
                            want.update(truncated=True, object=want["object"][:800])
                        assert item == want
                    goal = [f["id"] for f in ordered[:size]]
                    expected.append(goal)
                    actual.append(got)
                    if got != goal:
                        failures.append(
                            [
                                group,
                                limit,
                                next(
                                    i
                                    for i, (a, b) in enumerate(zip(got, goal, strict=True))
                                    if a != b
                                ),
                            ]
                        )
            for n in (0, 201):
                error = await client.call_tool("facts", {"project": "p", "limit": n})
                assert error.isError and "between 1 and 200" in error.content[0].text
        assert generation == ctx.gate.data_version() and before == ctx.conn.serialize()
        return {
            "reverse": reverse,
            "requests": len(expected),
            "failures": failures,
            "top_one_misses": sum(1 for _, n, _ in failures if n == 1),
            "expected": digest(expected),
            "actual": digest(actual),
            "invalid_limits": 2,
        }


async def main():
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    logging.disable(logging.INFO)
    results = [await exercise(reverse) for reverse in (False, True)]
    off = iso((T, US))
    diagnostic = datetime.fromisoformat(off).utcoffset() == US
    print(
        json.dumps(
            {"runs": results, "parser_preserves_subsecond_only_offset": diagnostic}, sort_keys=True
        )
    )
    if "--ordered" in sys.argv:
        assert not any(r["failures"] for r in results)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--ordered"]):
        raise SystemExit("Use assertions. Pass --ordered to enforce chronological order.")
    assert Path(composition.__file__).resolve().is_relative_to(Path.cwd())
    for key in list(os.environ):
        if key.startswith(("MORGAN_", "FASTMCP_")):
            del os.environ[key]
    with TemporaryDirectory(prefix="e2-guard-") as tmp, chdir(tmp):
        os.environ.update(HOME=tmp, USERPROFILE=tmp, XDG_CONFIG_HOME=tmp)
        asyncio.run(main())
