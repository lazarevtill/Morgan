"""Offline subject-index checks. Run PYTHONPATH=. python -B tests/benchmarks/subject_safety.py."""

import asyncio
import hashlib
import json
import logging
import shutil
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import structlog

from morgan_brain.composition import build_memory_module
from morgan_brain.memory import migrations, snapshot
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.revisions import RevisionError
from morgan_brain.memory.store.db import open_db, write_transaction
from morgan_brain.models import Memory, MemoryQuery, TemporalFact
from morgan_brain.surfaces.team_memory import _limit_database, _SpaceCapacity
from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_withdrawal_inventory import inspect_declared_dependencies
from morgan_brain.team_withdrawal_types import WithdrawalScope

INDEX = "CREATE INDEX idx_facts_subject_history ON facts(subject)"
SCOPE = {"user_id": "owner", "project": "work"}
NAME = "R\u00e9seau"
MARKER = "subject-only-erasure-witness"
START = datetime(2025, 1, 1, tzinfo=UTC)
CHANGE = START + timedelta(days=1, microseconds=123456)
WITHDRAW = CHANGE + timedelta(days=1)
US = timedelta(microseconds=1)
LIMIT = 2048


def clock():
    return WITHDRAW


def gate_for(db):
    return MemoryGate(build_memory_module(db, embedder=None, dim=4, clock=clock))


def check_schema(db, indexed):
    assert db.execute("PRAGMA user_version").fetchone()[0] == migrations.code_version()
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    indexes = {row["name"]: row for row in db.execute("PRAGMA index_list(facts)")}
    assert ("idx_facts_subject_history" in indexes) == indexed
    current = indexes["idx_facts_one_current"]
    assert current["unique"] and current["partial"]


def fact(key, *, owner="owner", project="work", subject=NAME, predicate="release", **kwargs):
    return TemporalFact(
        id=key,
        user_id=owner,
        project=project,
        subject=subject,
        predicate=predicate,
        object="launchphase",
        author_id="writer",
        source="agent_inferred",
        **kwargs,
    )


async def seed(gate):
    source = {**SCOPE, "author_id": "observer", "source": "tool_observed"}
    for key, at in [("first", START), ("second", CHANGE)]:
        await gate.store(Memory(**source, id=key, content="observation " + key, created_at=at))
    for row in [
        fact("z", predicate="z"),
        fact("neighbor", project="other"),
        fact("foreign", owner="visitor"),
        fact("a", predicate="a"),
        fact("old", support_event_ids=["first"]),
        fact("sentinel", subject=MARKER),
    ]:
        await gate.upsert_fact(row, now=START)
    # A Python-readable offset with seconds falls outside SQLite's date parser.
    shifted = CHANGE.astimezone(timezone(timedelta(hours=2, seconds=15)))
    await gate.upsert_fact(
        fact("new", support_event_ids=["second"], valid_from=shifted), now=CHANGE
    )
    await gate.store(
        Memory(
            **source,
            id="correction",
            content="withdraw observation",
            created_at=WITHDRAW,
            revises_event_ids=["second"],
        )
    )


async def observations(gate):
    records = []
    for at, head in [
        (CHANGE - US, ["old"]),
        (CHANGE, ["new"]),
        (CHANGE + US, ["new"]),
        (WITHDRAW - US, ["new"]),
        (WITHDRAW, []),
    ]:
        for all_projects in (False, True):
            rows = await gate.current_facts(
                **SCOPE, subject=NAME, effective_at=at, all_projects=all_projects
            )
            expected = ["z", "neighbor", "a"] if all_projects else ["z", "a"]
            assert [f.id for f in rows] == expected + head
            records.append([f.model_dump(mode="json") for f in rows])
        requested = ["second", "new", "neighbor", "absent", "foreign", "old"]
        proof = await gate.evidence(**SCOPE, evidence_ids=requested, effective_at=at)
        assert proof.requested_ids == requested and proof.missing_ids == requested[2:5]
        assert [item.id for item in proof.records] == ["second", "new", "old"]
        event, new, old = proof.records
        assert event.author_id == "observer" and event.source == "tool_observed"
        assert event.created_at == CHANGE and event.recorded_at == WITHDRAW
        assert new.author_id == "writer" and new.source == "agent_inferred"
        assert new.support_event_ids == ["second"] and old.support_event_ids == ["first"]
        assert old.valid_to == new.valid_from == new.recorded_at == CHANGE
        assert old.superseded_by == new.id
        active = CHANGE <= at < WITHDRAW
        assert new.support_state == ("current" if active else "inactive_support")
        assert event.revision_state == ("active" if active else "inactive")
        records.append([item.model_dump(mode="json") for item in proof.records])
    broad = await gate.current_facts(**SCOPE)
    assert [f.id for f in broad] == ["z", "a", "sentinel"]
    assert not await gate.current_facts(**SCOPE, subject="absent")
    for k in (1, 8):
        outcome = await gate.recall(
            MemoryQuery(**SCOPE, text="launchphase", top_k=k, keyword_only=True)
        )
        assert outcome.memories[0].id == "z"
        records.append([m.model_dump(mode="json") for m in outcome.memories])
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


async def steps(db, gate):
    count = 0

    def tick():
        nonlocal count
        count += 1
        return 0

    db.set_progress_handler(tick, 1)
    try:
        rows = await gate.current_facts(**SCOPE, subject=NAME, effective_at=CHANGE)
    finally:
        db.set_progress_handler(None, 0)
    assert [row.id for row in rows] == ["z", "a", "new"]
    return count


async def lifecycle(root, indexed):
    path = root / ("indexed.db" if indexed else "original.db")
    shutil.copyfile(root / "seed.db", path)
    with closing(open_db(str(path))) as db:
        if indexed:
            db.execute(INDEX)
        gate = gate_for(db)
        check_schema(db, indexed)
        expected = await observations(gate)
        # The duplicate ID fails after closing the previous release. Both changes must roll back.
        try:
            await gate.upsert_fact(fact("z"), now=CHANGE + US)
        except sqlite3.IntegrityError as exc:
            assert exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY
        else:
            raise AssertionError("duplicate accepted")
        try:
            await gate.upsert_fact(fact("stale", support_event_ids=["second"]))
        except RevisionError as exc:
            assert exc.reason == "stale_revision_basis"
        else:
            raise AssertionError("stale support accepted")
        assert not db.in_transaction and await observations(gate) == expected
    size = path.stat().st_size
    with closing(open_db(str(path))) as db:
        gate = gate_for(db)
        small = await steps(db, gate)
        assert await observations(gate) == expected
        version = gate.data_version()
        saved = snapshot.take(str(path), into=root, reason="forget", clock=clock)
        assert MARKER.encode() in saved.path.read_bytes()
        await gate.forget(**SCOPE, unchanged_since=version)
        assert not await gate.current_facts(**SCOPE)
        assert [f.id for f in await gate.current_facts(**SCOPE, all_projects=True)] == ["neighbor"]
        for file in (path, Path(str(path) + "-wal")):
            assert not file.exists() or MARKER.encode() not in file.read_bytes()
    restored = snapshot.restore(str(path), source=saved.path, into=root, clock=clock)
    assert restored.safety.path.exists() and restored.after == saved.counts
    with closing(open_db(str(path))) as db:
        gate = gate_for(db)
        check_schema(db, indexed)
        assert await observations(gate) == expected
        for i in range(256):
            await gate.upsert_fact(fact(f"extra{i}", owner=f"u{i}"), now=START)
        skew = await steps(db, gate)
        assert await observations(gate) == expected
    return {"observations": expected, "small_bytes": size, "small_steps": small, "skew_steps": skew}


def pages(db):
    return db.execute("PRAGMA page_count").fetchone()[0]


async def capacity(root, facts):
    """Simulate open before the team page limit, separately from a capped build."""
    storage = TeamStorage.prepare(root / "team", frozenset({"work"}))
    path = storage.database("work")
    ledger = storage.ledger()
    scope = WithdrawalScope(deployment=ledger.deployment, space_id=ledger.spaces["work"].id)
    # One extra page cannot fit at the cap. Leave two free pages for a larger index.
    target = LIMIT - 2 if facts else LIMIT
    note = Memory(
        id="original",
        user_id="team",
        project="work",
        content="seed",
        source="user_stated",
        scope="shared",
        author_id="agent",
    )
    with closing(open_db(str(path))) as db:
        gate = gate_for(db)
        await gate.store(note)
        for i in range(facts):
            await gate.upsert_fact(
                fact(
                    f"release{i}",
                    owner="team",
                    subject=f"build{i}-" + "x" * 128,
                    support_event_ids=["original"],
                    scope="shared",
                )
            )
        _limit_database(db, LIMIT)
        width = db.execute("PRAGMA page_size").fetchone()[0]
        # Overflow pages reserve four bytes each for the next-page pointer.
        with write_transaction(db):
            db.execute("CREATE TABLE occupancy (data BLOB)")
            db.execute(
                "INSERT INTO occupancy VALUES (zeroblob(?))", ((target - pages(db)) * (width - 4),)
            )
        assert pages(db) == target and db.execute("PRAGMA freelist_count").fetchone()[0] == 0
        try:
            with write_transaction(db):
                db.execute(INDEX)
        except sqlite3.Error as exc:
            assert exc.sqlite_errorcode == sqlite3.SQLITE_FULL and not db.in_transaction
        else:
            raise AssertionError("index unexpectedly fit")
        check_schema(db, False)
        assert len(await gate.current_facts(user_id="team", project="work")) == facts
    before = await inspect_declared_dependencies(storage, "work", scope, requested=["original"])
    assert len(before.closure.affected_ids) == facts + 1
    # Compare a new, short note on two identical, closed files.
    control = root / "original.db"
    shutil.copyfile(path, control)
    with closing(open_db(str(control))) as db:
        gate = gate_for(db)
        _limit_database(db, LIMIT)
        await gate.store(note.model_copy(update={"id": "next", "content": "another"}))
        assert await gate.get("next", user_id="team") is not None
    with closing(open_db(str(path))) as db:
        db.execute(INDEX)
        check_schema(db, True)
        after = pages(db)
        assert after > LIMIT
        try:
            _limit_database(db, LIMIT)
        except _SpaceCapacity:
            pass
        else:
            raise AssertionError("team cap not enforced")
        gate = gate_for(db)
        assert len(await gate.current_facts(user_id="team", project="work")) == facts
        assert not await gate.current_facts(user_id="team", project="other")
    assert (
        await inspect_declared_dependencies(storage, "work", scope, requested=["original"])
        == before
    )
    return {
        "facts": facts,
        "page_bytes": width,
        "before": target,
        "limit": LIMIT,
        "after": after,
        "capped_build": "SQLITE_FULL",
        "original_write": "accepted",
        "indexed_limit": "refused",
    }


async def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with closing(open_db(str(root / "seed.db"))) as db:
            await seed(gate_for(db))
        original, indexed = await lifecycle(root, False), await lifecycle(root, True)
        assert original["observations"] == indexed["observations"]
    pressure = []
    for count in (0, 128):
        with tempfile.TemporaryDirectory() as folder:
            pressure.append(await capacity(Path(folder), count))
    print(
        json.dumps({"original": original, "indexed": indexed, "pressure": pressure}, sort_keys=True)
    )


if __name__ == "__main__":
    asyncio.run(main())
