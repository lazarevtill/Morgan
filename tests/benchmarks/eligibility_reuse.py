"""Replay scoped eligibility on one pinned CPU using only synthetic histories."""

import asyncio
import hashlib
import json
import logging
import random
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns as tick
from unittest.mock import patch

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory import revisions
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.revisions import EventCandidates, RevisionResolver
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.entities import EntityIndex
from morgan_brain.memory.store.fts import FtsIndex
from morgan_brain.memory.store.vectors import SqliteVectorIndex
from morgan_brain.models import MemoryQuery
from tests.benchmarks import family_cost as family
from tests.benchmarks import scoped_recall as sr

ORDER = ("AOTR", "OTRA", "TRAO", "RAOT", "RTOA", "ARTO", "OART", "TOAR")
PRIMARY = ("512", "4096")
CAP = 16384
LIMIT_SQL = "SELECT 1 FROM memories WHERE user_id=? AND project=? LIMIT 1 OFFSET ?"
TEXT = "SELECT value FROM json_each(?)"
ROWIDS = "SELECT id FROM memories WHERE rowid IN (SELECT value FROM json_each(?))"


def aggregate(conn, original, arm, user_id, project):
    assert conn.in_transaction and arm in ("T", "R")
    if arm == "R":
        if conn.execute(LIMIT_SQL, (user_id, project, CAP)).fetchone():
            return original
        sql = "SELECT json_group_array(m.rowid) FROM ("
        sql += original.sql
        sql += ") AS eligible JOIN memories AS m ON m.id=eligible.id"
    else:
        sql = "SELECT json_group_array(id) FROM ("
        sql += original.sql
        sql += ")"
    payload = conn.execute(sql, original.params).fetchone()[0]
    return EventCandidates(ROWIDS if arm == "R" else TEXT, (payload,))


def oracle(rows, q):
    active = [
        r
        for r in rows
        if r["user_id"] == q.user_id
        and r["project"] == q.project
        and r["status"] == "stored"
        and r["created_at"] <= q.effective_at
    ]
    parents = {p for r in active for p in r["revises_event_ids"]}
    return {r["id"] for r in active if r["origin_kind"] != "ask_conflict_guard"} - parents


@contextmanager
def treatment(conn, arm, free):
    original = RevisionResolver.ranked_candidates

    def build(resolver, *, user_id, project, beside=None):
        assert project and beside is None
        current = original(resolver, user_id=user_id, project=project, beside=beside)
        return aggregate(conn, current, arm, user_id, project)

    def override(search):
        def replaced(store, *args, **kwargs):
            kwargs["candidates"] = free
            return search(store, *args, **kwargs)

        return replaced

    with ExitStack() as stack:
        if arm == "O":
            for cls in (EntityIndex, FtsIndex):
                stack.enter_context(patch.object(cls, "search", override(cls.search)))
        elif arm in ("T", "R"):
            stack.enter_context(patch.object(RevisionResolver, "ranked_candidates", build))
        else:
            assert arm == "A"
        yield


async def trace(gate, conn, q, arm, expected, free):
    """Count actual UDF invocations within searches, separately from eligibility checks."""
    raw = revisions._effective_us
    calls = 0
    work = {}
    hits = {}
    sizes = {}

    def count(text):
        nonlocal calls
        calls += 1
        return raw(text)

    def before(name, c):
        assert conn.in_transaction
        start = calls
        ids = [r[0] for r in conn.execute(c.sql, c.params)]
        if name == "vector" and arm == "A":
            work["full"] = calls - start
        assert len(ids) == len(expected) and set(ids) == expected
        if c.sql in (ROWIDS, TEXT):
            sizes[name] = len(c.params[0].encode())
        return calls

    vector = SqliteVectorIndex.search

    async def traced(store, **kwargs):
        start = before("vector", kwargs["candidates"])
        result = await vector(store, **kwargs)
        work["vector"] = calls - start
        hits["vector"] = [(h.id, h.score) for h in result]
        return result

    def observe(name, search):
        def wrapped(store, *args, **kwargs):
            start = before(name, kwargs["candidates"])
            result = search(store, *args, **kwargs)
            work[name] = calls - start
            hits[name] = result
            return result

        return wrapped

    with ExitStack() as stack:
        for cls, name in ((FtsIndex, "fts"), (EntityIndex, "entity")):
            stack.enter_context(patch.object(cls, "search", observe(name, cls.search)))
        stack.enter_context(patch.object(SqliteVectorIndex, "search", traced))
        stack.enter_context(patch.object(revisions, "_effective_us", count))
        with treatment(conn, arm, free):
            answer = await gate.recall(q)
    return answer, hits, work, sizes


async def diagnose(gate, conn, queries, eligible, free, floor):
    entries = []
    for q in queries:
        ids = eligible[q.effective_at]
        entry = {"term": q.text, "cutoff": q.effective_at.isoformat(), "bytes": {}}
        for arm in ORDER[0]:
            result, hits, work, sizes = await trace(gate, conn, q, arm, ids, free[q.effective_at])
            digest = sr.digest([family.payload([result]), hits])
            assert entry.setdefault("digest", digest) == digest
            entry["bytes"][arm] = sizes
            if arm == "A":
                full = work.pop("full")
                assert full > 0 and all(v in (0, full) for v in work.values()), work
                assert ("fts" in hits) == (floor != 3) and ("entity" in hits) == (floor is not None)
                assert result.reason == {None: "no_floor", 0: None, 3: "declined"}[floor]
                entry.update(
                    full=full,
                    calls=work,
                    reason=result.reason,
                    evaluations=sum(work.values()) // full,
                    missing="fts" in hits and not hits["fts"],
                )
        entries.append(entry)
    return entries


async def cell(path, n, arm, floor=None):
    rows = family.corpus(n)
    specs = family.questions(rows, "hybrid")
    queries = [MemoryQuery(**s) for s in specs]
    eligible = {t: oracle(rows, q) for t, q in {q.effective_at: q for q in queries}.items()}
    free = {
        t: EventCandidates(TEXT, (json.dumps(sorted(ids), separators=(",", ":")),))
        for t, ids in eligible.items()
    }
    assert path.is_file()
    with closing(open_db(str(path))) as conn:
        gate = MemoryGate(
            build_memory_module(
                conn, embedder=FakeEmbedder(16), dim=16, clock=lambda: sr.NOW, floor_margin=floor
            )
        )
        conn.execute("PRAGMA query_only=ON")
        if arm == "trace":
            plan = conn.execute(
                "EXPLAIN QUERY PLAN " + LIMIT_SQL, ("owner", "personal", CAP)
            ).fetchone()[3]
            assert "SEARCH" in plan and "INDEX" in plan and "project=?" in plan, plan
            if n == 512:
                queries.append(queries[0].model_copy(update={"text": "?!", "effective_at": sr.NOW}))
            entries = await diagnose(gate, conn, queries, eligible, free, floor)
            return {
                "cap_plan": plan,
                "evaluations": Counter(e["evaluations"] for e in entries),
                "lexical_misses": sum(e["missing"] for e in entries),
                "entries": entries,
            }
        answers = []
        times = []
        for q in queries[: sr.WARMUP] + queries * 2:
            with treatment(conn, arm, free[q.effective_at]):
                start = tick()
                answer = await gate.recall(q)
                times.append(tick() - start)
            answers.append(answer)
        warm = answers[: sr.WARMUP]
        first = answers[sr.WARMUP : sr.WARMUP + 16]
        assert family.payload(warm) == family.payload(first[: sr.WARMUP])
        stamp = family.payload(first)
        assert stamp == family.payload(answers[-16:])
        sr.check(rows, specs, [[m.id for m in a.memories] for a in first], True)
        return {"answer": stamp, "ns": times[sr.WARMUP :]}


async def worker(directory, arm):
    configure_logging(logging.WARNING)
    result = {}
    for n in family.SIZES:
        path = directory / f"{n}.db"
        result[str(n)] = await cell(path, n, arm)
        if arm == "trace" and n == 512:
            for floor in (0, 3):
                result[f"floor{floor}"] = await cell(path, n, arm, floor)
    return result


def decision(cells):
    failed = []
    summary = {}
    paired = []
    averages = dict.fromkeys("OTR", Fraction(0))
    for size, blocks in cells.items():
        base = blocks["A"]
        summary[size] = {
            "p95_ns": {k: median(sr.percentile(x, 0.95) for x in v) for k, v in blocks.items()}
        }
        assert all(
            len(b) == 8 and all(len(x) == 32 and min(x) > 0 for x in b) for b in blocks.values()
        )
        for arm in "OTR":
            alt = blocks[arm]
            savings = [1 - Fraction(sum(b), sum(a)) for a, b in zip(base, alt, strict=True)]
            if size in PRIMARY:
                averages[arm] += median(savings) / len(PRIMARY)
            total = sr.median_total_within(base, alt)
            tail = sr.median_p95_within(base, alt)
            summary[size][arm] = {
                "saving": float(median(savings)),
                "total_ok": total,
                "p95_ok": tail,
            }
            if arm == "R":
                if not total:
                    failed.append(size + "_total")
                if not tail:
                    failed.append(size + "_p95")
                if size in PRIMARY:
                    paired.append(savings)
                    if median(savings) <= 0:
                        failed.append(size + "_R")
            if arm == "O" and size in PRIMARY and median(savings) < Fraction(1, 5):
                failed.append(size + "_O")
    means = {arm: float(value) for arm, value in averages.items()}
    if averages["O"] < Fraction(3, 10):
        failed.append("O_mean")
    if averages["R"] < Fraction(1, 5):
        failed.append("R_mean")
    scores = [(a + b) / 2 for a, b in zip(*paired, strict=True)]
    wins = sum(v > 0 for v in scores)
    rng = random.Random(301)  # noqa: S311 - paired bootstrap
    draws = sorted(median(rng.choices(scores, k=8)) for _ in range(10000))
    if wins < 7:
        failed.append("R_wins")
    if draws[249] <= 0:
        failed.append("R_interval")
    return {
        "passed": not failed,
        "failed": failed,
        "means": means,
        "wins": wins,
        "summary": summary,
        "interval": [float(draws[249]), float(draws[9749])],
    }


def screen(directory):
    def run(arm):
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "tests.benchmarks.eligibility_reuse",
                    arm,
                    str(directory),
                ]
            )
        )

    source = family.identity()
    prepared = asyncio.run(family.worker(directory, "prepare"))
    diagnostics = run("trace")
    inputs = {str(n): prepared[f"{n}_hybrid"] for n in family.SIZES}
    cells = {s: {a: [] for a in "AOTR"} for s in inputs}
    for order in ORDER:
        for arm in order:
            block = run(arm)
            assert block.keys() == cells.keys()
            for s, item in block.items():
                assert inputs[s].setdefault("answer", item["answer"]) == item["answer"]
                cells[s][arm].append(item["ns"])
    assert source == family.identity()
    return {
        **source,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "order": ORDER,
        "seed": family.SEED,
        "inputs": inputs,
        "diagnostics": diagnostics,
        "blocks_ns": cells,
        **decision(cells),
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    if len(sys.argv) == 3 and sys.argv[1] in (*ORDER[0], "trace"):
        print(json.dumps(asyncio.run(worker(Path(sys.argv[2]), sys.argv[1]))))
    elif len(sys.argv) == 1:
        with TemporaryDirectory() as tmp:
            print(json.dumps(screen(Path(tmp)), separators=(",", ":")))
    else:
        raise SystemExit(__doc__)
