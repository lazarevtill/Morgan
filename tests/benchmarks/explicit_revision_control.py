"""Compare explicit revision filtering on one synthetic, keyword-only snapshot.

Run from the checkout with PYTHONPATH=. python tests/benchmarks/explicit_revision_control.py.
See docs/measurements/2026-12-31-recall-cost/revision-control.md for the frozen rules.
"""

import asyncio
import json
import logging
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import timedelta
from unittest.mock import patch

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import FtsIndex
from morgan_brain.models import Memory, MemoryQuery
from tests.benchmarks import scoped_recall as fixture

SPLIT = (8192, 8, 5621)
CORPUS = "2c898f04c6a806e2140563e6090aaac374af46fbe7f694824a72c0732b35225e"
QUERIES = "d994eacaf5a2570447e01f8f8373c1269e223d0c9ccbd47eb7303c4fdf434beb"


def live_matches(rows, q):
    """Slot truth table independent of stored edges, timestamps and index results."""
    offset = (q.effective_at - fixture.NOW) // timedelta(microseconds=1)
    ordinary = set(range(27)) - {1, 7, 15, 23}
    live = ordinary | {-2: {1, 30}, -1: {7, 30}, 0: {7, 15, 31}, 1: {23, 31}}[offset]
    return {
        row["id"]
        for i, row in enumerate(rows)
        if i % 32 in live
        and row["user_id"] == q.user_id
        and row["project"] == q.project
        and q.text in row["content"].split()
    }


async def compare(rows, q, gold, index, gate):
    active = [
        r
        for r in rows
        if r["user_id"] == q.user_id
        and r["project"] == q.project
        and r["status"] == "stored"
        and r["created_at"] <= q.effective_at
    ]
    parents = {p for r in active for p in r["revises_event_ids"]}
    visible = {r["id"] for r in active if r["origin_kind"] != "ask_conflict_guard"}
    ranked = index.search(q.text, user_id=q.user_id, project=q.project, top_k=len(rows))
    plain = [mid for mid in ranked if mid in visible]
    filtered = [mid for mid in plain if mid not in parents]
    assert set(filtered) == gold, q
    outcome = await gate.recall(q)
    morgan = [m.id for m in outcome.memories]
    assert outcome.abstained == (not morgan)
    assert filtered[: q.top_k] == morgan, q
    return {"bm25": plain[: q.top_k], "bm25_edges": filtered[: q.top_k], "morgan": morgan}


async def run(conn):
    rows = list(fixture.corpus(*SPLIT))
    with patch.dict(fixture.SPLITS, held=SPLIT):
        questions = list(fixture.questions("held"))
    assert fixture.digest(rows) == CORPUS and fixture.digest(questions) == QUERIES
    gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: fixture.NOW))
    for row in rows:
        await gate.store(Memory(**row))
    index = FtsIndex(conn)
    conn.execute("PRAGMA query_only=ON")
    counts = {"exact": 16, "broad": 8, "missing": 8, "all": 32}
    results = {name: {} for name in counts}
    rankings = []
    wins = losses = 0
    for data in questions:
        q = MemoryQuery(**data)
        group = "exact"
        if q.text.startswith("missing"):
            group = "missing"
        elif q.text.startswith("broad"):
            group = "broad"
        gold = live_matches(rows, q)
        assert (not gold) == (group == "missing")
        arms = await compare(rows, q, gold, index, gate)
        rankings.append(arms)
        contaminated = {}
        for name, ids in arms.items():
            actual = set(ids)
            assert len(actual) == len(ids) <= q.top_k
            stale = len(actual - gold)
            contaminated[name] = bool(stale)
            for key in (group, "all"):
                results[key].setdefault(name, Counter()).update(
                    queries=1,
                    contaminated=int(bool(stale)),
                    stale=stale,
                    returned=len(ids),
                    live=len(gold),
                    answerable=int(bool(gold)),
                    complete=int(bool(gold) and gold <= actual),
                )
        if group == "exact":
            wins += contaminated["bm25"] and not contaminated["morgan"]
            losses += contaminated["morgan"] and not contaminated["bm25"]
    assert all(results[g]["morgan"]["queries"] == n for g, n in counts.items())
    assert wins >= 2 and losses == 0 and results["exact"]["morgan"]["complete"] == 16
    assert results["all"]["morgan"]["stale"] == results["missing"]["morgan"]["returned"] == 0
    return {
        "split": SPLIT,
        "top_k": 8,
        "corpus_sha256": CORPUS,
        "queries_sha256": QUERIES,
        "rankings_sha256": fixture.digest(rankings),
        "sqlite": sqlite3.sqlite_version,
        "results": results,
        "exact_wins": wins,
        "exact_losses": losses,
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required for acceptance checks")
    configure_logging(logging.WARNING)
    with closing(open_db(":memory:")) as connection:
        print(json.dumps(asyncio.run(run(connection)), sort_keys=True))
