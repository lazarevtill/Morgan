"""First-phase bounded eligibility benchmark, on synthetic hybrid reads only."""

import asyncio
import hashlib
import json
import logging
import random
import subprocess
import sys
from contextlib import closing, nullcontext
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns as tick
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.revisions import EventCandidates, RevisionResolver
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import to_match_query
from morgan_brain.models import Memory, MemoryQuery
from tests.benchmarks import eligibility_reuse as reuse
from tests.benchmarks import family_cost as family
from tests.benchmarks import scoped_recall as sr

SEED = 7319
SIZES = (512, 4096)
FORMATS = ("uuid", "mixed")
ORDER = ("AB", "BA") * 4
BYTE_LIMIT = 1 << 20


def aggregate(conn, original, user_id, project):
    assert conn.in_transaction
    if conn.execute(reuse.LIMIT_SQL, (user_id, project, reuse.CAP)).fetchone():
        return original
    sql = """
        SELECT ids FROM (
          SELECT count(*) AS n, json_group_array(id) FILTER (
             WHERE typeof(id)='text' AND length(CAST(id AS BLOB))<=64
               AND instr(id,char(0))=0
          ) AS ids FROM (
    """
    sql += original.sql
    sql += """
         )) WHERE length(CAST(ids AS BLOB))<=? AND json_array_length(ids)=n
    """
    row = conn.execute(sql, (*original.params, BYTE_LIMIT)).fetchone()
    return EventCandidates(reuse.TEXT, (row[0],)) if row else original


def treatment(conn, q, arm):
    if arm == "A":
        return nullcontext()
    assert arm == "B" and not q.keyword_only
    original = RevisionResolver.ranked_candidates

    def build(resolver, *, user_id, project, beside=None):
        assert project and beside is None
        current = original(resolver, user_id=user_id, project=project, beside=beside)
        if not to_match_query(q.text):
            return current
        return aggregate(conn, current, user_id, project)

    return patch.object(RevisionResolver, "ranked_candidates", build)


def fixture(n, style):
    with patch.object(family, "SEED", SEED):
        rows = family.corpus(n)
        specs = family.questions(rows, "hybrid")
    prefixes = ("s", 'mémoire"\t', "行\\", "ключ\x01\n")
    names = {}
    for i, row in enumerate(rows):
        key = row["id"]
        if style == "uuid":
            names[key] = str(uuid5(NAMESPACE_URL, key))
        else:
            assert style == "mixed"
            names[key] = prefixes[i % len(prefixes)] + str(i)
    for row in rows:
        row["id"] = names[row["id"]]
        row["revises_event_ids"] = [names[key] for key in row["revises_event_ids"]]
    specs.append(dict(specs[0], text="?!", effective_at=sr.NOW))
    return rows, specs


async def verify(gate, conn, rows, queries):
    plan = conn.execute(
        "EXPLAIN QUERY PLAN " + reuse.LIMIT_SQL, ("owner", "personal", reuse.CAP)
    ).fetchone()[3]
    assert "SEARCH" in plan and "INDEX" in plan and "project=?" in plan
    entries, misses, answers = [], [], []
    for index, q in enumerate(queries):
        ids = reuse.oracle(rows, q)
        entry = {
            "cutoff": q.effective_at.isoformat(),
            "eligible": len(ids),
            "ids_sha256": sr.digest(sorted(ids)),
            "query_sha256": sr.digest(q.model_dump()),
        }
        for arm in "AB":
            with treatment(conn, q, arm):
                # Outer treatment supplies B, so leave the tracer in observation mode.
                answer, hits, work, sizes = await reuse.trace(gate, conn, q, "A", ids, None)
            assert set(hits) == {"fts", "vector"} and answer.reason == "no_floor"
            stamp = family.payload([answer])
            assert entry.setdefault("answer_sha256", stamp) == stamp
            assert entry.setdefault("search_sha256", sr.digest(hits)) == sr.digest(hits)
            if arm == "A":
                answers.append(answer)
                if index < 16 and not hits["fts"]:
                    misses.append(index)
                assert work["full"] > 0 and all(v in (0, work["full"]) for v in work.values())
                entry["calls"] = work
            elif index < 16:
                assert 0 < sizes["vector"] == sizes["fts"] <= BYTE_LIMIT
                entry["bytes"] = sizes["vector"]
            else:
                assert not sizes and not hits["fts"]
                entry["bytes"] = 0
        entries.append(entry)
    assert {queries[i].text for i in misses} == {
        f"{term}{SEED}x0" for term in ("absent", "missing")
    }
    return {
        "cap_plan": plan,
        "queries": entries,
        "misses": misses,
        "answer": family.payload(answers),
    }


async def cell(path, n, style, arm):
    rows, specs = fixture(n, style)
    queries = [MemoryQuery(**s) for s in specs]
    assert path.exists() == (arm != "prepare")
    with closing(open_db(str(path))) as conn:
        gate = MemoryGate(
            build_memory_module(conn, embedder=FakeEmbedder(16), dim=16, clock=lambda: sr.NOW)
        )
        if arm == "prepare":
            for row in rows:
                assert await gate.store(Memory(**row)) == row["id"]
        conn.execute("PRAGMA query_only=ON")
        if arm == "prepare":
            roots = family.physical_roots(conn, rows)
            return {
                "corpus_sha256": sr.digest(rows),
                "queries_sha256": sr.digest(specs),
                "roots_sha256": sr.digest(sorted(roots)),
                **await verify(gate, conn, rows, queries),
            }
        answers, times = [], []
        for q in queries[: sr.WARMUP] + queries * 2:
            with treatment(conn, q, arm):
                start = tick()
                result = await gate.recall(q)
                times.append(tick() - start)
            answers.append(result)
        first = answers[sr.WARMUP : sr.WARMUP + 17]
        stamp = family.payload(first)
        assert stamp == family.payload(answers[-17:])
        assert family.payload(answers[: sr.WARMUP]) == family.payload(first[: sr.WARMUP])
        sr.check(rows, specs, [[m.id for m in a.memories] for a in first], True)
        return {"answer": stamp, "ns": times}


def panel():
    return {f"{n}_{style}": (n, style) for n in SIZES for style in FORMATS}


async def worker(directory, arm):
    configure_logging(logging.WARNING)
    return {
        key: await cell(directory / f"{key}.db", n, style, arm)
        for key, (n, style) in panel().items()
    }


def decision(cells, inputs):
    assert cells.keys() == inputs.keys() == panel().keys()
    failed, savings, summary = [], [], {}
    pools = {
        k: {a: [[] for _ in ORDER] for a in "AB"}
        for k in ("punctuation", *(f"miss_{n}" for n in SIZES))
    }
    for key, (n, _) in panel().items():
        blocks = cells[key]
        misses = inputs[key]["misses"]
        assert len(set(misses)) == len(misses) == 2 and set(misses) <= set(range(16))
        primary = {}
        for arm in "AB":
            assert len(blocks[arm]) == 8
            primary[arm] = []
            for i, block in enumerate(blocks[arm]):
                assert len(block) == sr.WARMUP + 34 and min(block) > 0
                times = block[sr.WARMUP :]
                primary[arm].append(times[:16] + times[17:33])
                for offset in (0, 17):
                    pools["punctuation"][arm][i].append(times[offset + 16])
                    pools[f"miss_{n}"][arm][i].extend(times[offset + j] for j in misses)
        a, b = primary["A"], primary["B"]
        ratios = [1 - Fraction(sum(y), sum(x)) for x, y in zip(a, b, strict=True)]
        savings.append(ratios)
        summary[key] = {
            "saving": float(median(ratios)),
            "p95_ns": {k: median(sr.percentile(x, 0.95) for x in v) for k, v in primary.items()},
        }
        if median(ratios) <= 0:
            failed.append(key + "_saving")
        if not sr.median_total_within(a, b):
            failed.append(key + "_total")
        if not sr.median_p95_within(a, b):
            failed.append(key + "_p95")
    for key, pool in pools.items():
        summary[key] = {"median_ns": {k: median(map(sum, v)) for k, v in pool.items()}}
        if not sr.median_total_within(pool["A"], pool["B"]):
            failed.append(key + "_total")
    mean = sum(map(median, savings)) / 4
    wins = sum(sum(row) > 0 for row in zip(*savings, strict=True))
    rng = random.Random(301)  # noqa: S311 - seeded bootstrap
    draws = []
    for _ in range(10000):
        indices = rng.choices(range(8), k=8)
        draws.append(sum(median(row[i] for i in indices) for row in savings) / 4)
    draws.sort()
    if mean < Fraction(1, 5):
        failed.append("mean")
    if wins < 7:
        failed.append("wins")
    if draws[249] <= 0:
        failed.append("interval")
    return {
        "passed": not failed,
        "failed": failed,
        "summary": summary,
        "mean": float(mean),
        "wins": wins,
        "interval": [float(draws[249]), float(draws[9749])],
    }


def screen(directory):
    source = family.identity()
    inputs = asyncio.run(worker(directory, "prepare"))
    cells = {key: {a: [] for a in "AB"} for key in inputs}
    for pair in ORDER:
        for arm in pair:
            result = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "tests.benchmarks.bounded_eligibility",
                        arm,
                        str(directory),
                    ]
                )
            )
            assert result.keys() == cells.keys()
            for key, block in result.items():
                assert inputs[key]["answer"] == block["answer"]
                cells[key][arm].append(block["ns"])
    assert source == family.identity()
    return {
        **source,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reuse_sha256": hashlib.sha256(Path(reuse.__file__).read_bytes()).hexdigest(),
        "order": ORDER,
        "seed": SEED,
        "warmup": sr.WARMUP,
        "inputs": inputs,
        "blocks_ns": cells,
        **decision(cells, inputs),
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    if len(sys.argv) == 3 and sys.argv[1] in ("A", "B"):
        print(json.dumps(asyncio.run(worker(Path(sys.argv[2]), sys.argv[1]))))
    elif len(sys.argv) == 1:
        with TemporaryDirectory() as tmp:
            print(json.dumps(screen(Path(tmp)), separators=(",", ":")))
    else:
        raise SystemExit(__doc__)
