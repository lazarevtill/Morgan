"""Independent K guards. Run -B in checkout with PYTHONPATH equal to cwd."""

import asyncio
import hashlib
import json
import tempfile
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import morgan_brain.memory.evidence as production
import structlog
from morgan_brain.composition import build_memory_module, open_evidence_context
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.revisions import RevisionResolver
from morgan_brain.memory.store.db import open_db, read_transaction
from morgan_brain.models import Memory, TemporalFact
from pydantic import ValidationError

if not __debug__:
    raise SystemExit("Run with assertions enabled")
assert Path(production.__file__).resolve().is_relative_to(Path.cwd())
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
T = datetime(2026, 10, 1, tzinfo=UTC)


def t(i):
    return T + timedelta(microseconds=i)


def gate(c):
    return MemoryGate(build_memory_module(c, embedder=None, dim=4, clock=lambda: T))


async def event(g, key, i=0, parents=(), u="u", p="p"):
    await g.store(
        Memory(
            id=key,
            user_id=u,
            project=p,
            content="Sample " + key,
            source="user_stated",
            author_id=u,
            effective_at=t(i),
            revises_event_ids=list(parents),
        )
    )


async def fact(g, key, support=(), i=0, source="agent_inferred", u="u", p="p"):
    await g.upsert_fact(
        TemporalFact(
            id=key,
            user_id=u,
            project=p,
            subject=key,
            predicate="tracks",
            object="synthetic",
            source=source,
            support_event_ids=list(support),
        ),
        now=t(i),
    )


checks = []
errors = []


async def read(g, ids, i=0, u="u", p="p"):
    result = await g.evidence(user_id=u, project=p, evidence_ids=ids, effective_at=t(i))
    assert result.requested_ids == list(dict.fromkeys(ids))
    assert all((r.user_id, r.project) == (u, p) for r in result.records)
    checks.append(
        [
            result.requested_ids,
            result.missing_ids,
            [r.model_dump(mode="json") for r in result.records],
        ]
    )
    return result


async def reject(label, g, ids, exc, part=""):
    try:
        await read(g, ids)
    except exc as e:
        assert part in str(e)
        errors.append((label, type(e).__name__))
    else:
        raise AssertionError(label)


pairs = {
    "ab": ["a", "b"],
    "copy": ["a", "b"],
    "ba": ["b", "a"],
    "bc": ["b", "c"],
    "b1": ["b"],
    "b2": ["b"],
    "ca": ["c", "a"],
    "cc": ["c", "c"],
}
wanted = list(pairs) + [
    "direct",
    "infer",
    "copy",
    "a",
    "unknown",
    "v-event",
    "v-fact",
    "q-event",
    "q-fact",
]
cur = "current"
old = "inactive_support"
conflict = "conflicted_support"


async def batch(g, i, expected, branch=None):
    ids = wanted + ([] if branch is None else ["left1", "left2", "left"])
    r = await read(g, ids, i)
    assert r.missing_ids == ["unknown", "v-event", "v-fact", "q-event", "q-fact"]
    assert [z.id for z in r.records] == [x for x in dict.fromkeys(ids) if x not in r.missing_ids]
    for z in r.records:
        if z.id in pairs:
            assert z.support_event_ids == pairs[z.id]
            assert z.support_state == (expected if "a" in pairs[z.id] else cur), z
        elif z.id in ("left1", "left2"):
            assert z.support_state == branch, z
        elif z.id == "direct":
            assert z.support_state == "intrinsic"
        elif z.id == "infer":
            assert z.support_state == "unsupported"
    return r


async def main(path):
    snap = path.with_name("undo.db")
    with closing(open_db(str(path))) as a, closing(open_db(str(path))) as b:
        g = gate(a)
        wr = gate(b)
        for key in "abc":
            await event(g, key)
        for key, sup in pairs.items():
            await fact(g, key, sup)
        await fact(g, "direct", source="user_stated")
        await fact(g, "infer")
        for prefix, u, p in [("q", "u", "q"), ("v", "v", "p")]:
            await event(g, prefix + "-event", u=u, p=p)
            await fact(g, prefix + "-fact", [prefix + "-event"], u=u, p=p)
        calls = []
        original = RevisionResolver.support_state

        def count(self, f):
            calls.append(f.id)
            return original(self, f)

        with patch.object(RevisionResolver, "support_state", count):
            first = await batch(g, 0, cur)
        print("Resolved facts", calls)
        assert calls in (
            list(pairs) + ["direct", "infer"],
            [k for k in pairs if k not in ("copy", "b2")] + ["direct", "infer"],
        )
        assert len((await read(g, ["ab"] * 32)).records) == 1
        assert len((await read(g, ["absent" + str(i) for i in range(32)])).missing_ids) == 32
        await reject("33", g, ["ab"] * 33, ValueError, "1 to 32")
        await reject("blank", g, ["ab", " "], ValueError, "nonempty")
        with read_transaction(a):
            assert first == await batch(g, 1, cur)
            await event(wr, "left", 1, ["a"])
            assert a.in_transaction and first == await batch(g, 1, cur)
        await batch(g, 1, old)
        for key in ["left1", "left2"]:
            await fact(g, key, ["left", "b"], 1)
        await event(g, "right", 2, ["a"])
        await event(g, "merged", 3, ["right", "left"])
        truth = {i: await batch(g, i, old, st) for i, st in [(1, cur), (2, conflict), (3, old)]}
        past = await batch(g, 0, cur)
        for label, sql, ids, err, part in [
            (
                "collision",
                "UPDATE facts SET id='a' WHERE id='copy'",
                ["ab", "a"],
                ValueError,
                "Ambiguous",
            ),
            (
                "confidence",
                "UPDATE facts SET confidence=1.1 WHERE id='copy'",
                ["ab", "copy"],
                ValidationError,
                "confidence",
            ),
            (
                "support json",
                "UPDATE facts SET support_event_ids='[' WHERE id='copy'",
                ["ab", "copy"],
                json.JSONDecodeError,
                "",
            ),
            (
                "later source",
                "UPDATE memories SET entities='[' WHERE id='c'",
                ["ab", "copy", "b1", "bc"],
                json.JSONDecodeError,
                "",
            ),
        ]:
            a.execute("BEGIN IMMEDIATE")
            try:
                assert a.execute(sql).rowcount == 1
                await reject(label, g, ids, err, part)
                assert a.in_transaction
            finally:
                a.rollback()
            assert past == await batch(g, 0, cur)
        for other in ["v-event", "q-event", "unknown"]:
            a.execute("BEGIN IMMEDIATE")
            try:
                a.execute(
                    "UPDATE facts SET support_event_ids=? WHERE id IN ('b1','b2')",
                    (json.dumps(["b", other]),),
                )
                r = await read(g, ["ab", "copy", "b1", "b2"])
                assert [z.support_state for z in r.records] == [cur, cur, old, old]
                assert a.in_transaction
            finally:
                a.rollback()
            assert past == await batch(g, 0, cur)

    ctx = open_evidence_context(path)
    with closing(ctx.conn):
        for i, st in [(3, old), (1, cur), (2, conflict)]:
            assert await batch(ctx.gate, i, old, st) == truth[i]
        assert await batch(ctx.gate, 0, cur) == past
    with closing(open_db(str(path))) as conn:
        g = gate(conn)
        conn.execute("VACUUM INTO ?", (str(snap),))
        await g.forget(user_id="u", project="p")
    ctx = open_evidence_context(path)
    with closing(ctx.conn):
        ids = wanted + ["left1", "left2", "left", "right", "merged"]
        gone = await read(ctx.gate, ids, 3)
        assert not gone.records and gone.missing_ids == list(dict.fromkeys(ids))
        for prefix, u, p in [("q", "u", "q"), ("v", "v", "p")]:
            r = await read(ctx.gate, [prefix + "-fact", prefix + "-event", "ab"], u=u, p=p)
            assert r.missing_ids == ["ab"] and r.records[0].support_state == cur
    ctx = open_evidence_context(snap)
    with closing(ctx.conn):
        assert await batch(ctx.gate, 2, old, conflict) == truth[2]
    print(
        len(checks),
        "full reads",
        errors,
        hashlib.sha256(json.dumps([checks, errors], sort_keys=True).encode()).hexdigest(),
    )


with tempfile.TemporaryDirectory() as td:
    asyncio.run(main(Path(td) / "gate.db"))
