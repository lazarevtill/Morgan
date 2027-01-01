"""Offline dated release lookup. Run with --dev RELEASE_TEXT DEV_CSV from a clean checkout.

Use --holdout with the separate confirmation CSV only after independent development replay.
See docs/measurements/2026-12-31-release-history/protocol.md. No generated answers.
"""

import argparse
import asyncio
import csv
import gc
import hashlib
import json
import logging
import os
import platform
import random
import re
import sqlite3
import subprocess
import tempfile
import time
import tracemalloc
from collections import Counter
from contextlib import closing
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import morgan_brain
from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, TemporalFact

COMMIT = "f68e91e4c93d31a0aaf99926b4897c77571e6e81"
SOURCE = "de066d85dd6a8e216e7b8884253ab1ab2db0fbed1de56db56101356f4612b612"
DEV = "49497d0fbe5c9de05192d2be233c5b32c156ebef64b3dc2e56fd2155cead7a82"
HELD = "c6db1621f4c93bec3594b940f4f0d36c8f6b103822d66c3803bbea1db5e0ac6e"
SCOPE = {"user_id": "reader", "project": "releases"}
ARMS = ("empty", "current", "bm25", "keyword_date", "sql", "morgan")
TIMED = ("sql", "morgan")
LINE = re.compile(r"Date: Date\{(\d+), (\d+), (\d+)\}, Version: Version\{1, (\d+), (\d+)\},")


def token(branch):
    return "go" + branch.replace(".", "x")


class Release(NamedTuple):
    start: datetime
    branch: str
    patch: int
    line: int

    @property
    def name(self):
        return self.branch + (f".{self.patch}" if self.patch else "")

    @property
    def source(self):
        return f"{COMMIT}:L{self.line}"

    @property
    def day(self):
        return self.start.date().isoformat()

    @property
    def text(self):
        return f"{token(self.branch)} {self.name} {self.day}"

    def row(self):
        return (
            *SCOPE.values(),
            self.branch,
            self.day,
            self.patch,
            self.name,
            self.source,
            self.text,
        )


def parse(text, branches):
    lines = text.splitlines()
    events = []
    future = outside = 0
    for i, line in enumerate(lines, 1):
        if "Date:" not in line and "Version:" not in line:
            continue
        match = LINE.fullmatch(line.strip())
        assert match, i
        year, month, day, minor, patch = map(int, match.groups())
        event = Release(datetime(year, month, day, tzinfo=UTC), f"1.{minor}", patch, i)
        if i < len(lines) and re.fullmatch(r"Future:\s+true,", lines[i].strip()):
            future += 1
        elif event.branch not in branches:
            outside += 1
        else:
            assert event.day <= "2022-04-07"
            events.append(event)
    assert future == text.count("Future:")
    assert len({e.name for e in events}) == len(events)
    assert {e.branch for e in events} == set(branches)
    return sorted(events), {"future": future, "outside": outside, "included": len(events)}


def schema(db):
    db.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE releases(owner,project,branch,day,patch INTEGER,version,id TEXT PRIMARY KEY,body);
    CREATE INDEX lookup ON releases(owner,project,branch,day DESC,patch DESC);
    CREATE VIRTUAL TABLE terms USING fts5(body);
    """)


def insert_sql(db, events):
    for event in events:
        with db:
            row = db.execute("INSERT INTO releases VALUES(?,?,?,?,?,?,?,?)", event.row())
            db.execute("INSERT INTO terms(rowid,body) VALUES(?,?)", (row.lastrowid, event.text))


async def insert_morgan(gate, events, clock):
    winners = {(e.branch, e.day): e for e in events}  # Chronological, ascending numeric patch.
    for e in events:
        clock[0] = e.start
        await gate.store(
            Memory(**SCOPE, id=e.source, content=e.text, source="tool_observed", created_at=e.start)
        )
        if winners[e.branch, e.day] == e:
            fact = TemporalFact(
                **SCOPE,
                id="fact:" + e.name,
                subject=e.branch,
                predicate="release",
                object=e.name,
                source="agent_inferred",
                valid_from=e.start,
                support_event_ids=[e.source],
            )
            await gate.upsert_fact(fact, now=e.start)


_SELECT = "SELECT r.* FROM releases AS r "
_SCOPE = "WHERE owner=? AND project=? AND branch=? "
_DATED = _SCOPE + "AND day<=? "
_RECENT = "ORDER BY day DESC,patch DESC LIMIT 1"
_MATCH = _SELECT + "JOIN terms ON terms.rowid=r.rowid " + _DATED + "AND terms MATCH ? "
QUERIES = {
    "current": _SELECT + _SCOPE + _RECENT,
    "sql": _SELECT + _DATED + _RECENT,
    "keyword_date": _MATCH + _RECENT,
    "bm25": _MATCH + "ORDER BY bm25(terms),id LIMIT 1",
}


async def lookup(db, gate, arm, branch, day):
    if arm == "empty":
        return None
    if arm != "morgan":
        args = [*SCOPE.values(), branch]
        if arm != "current":
            args.append(day)
        if arm in ("bm25", "keyword_date"):
            args.append(token(branch))
        return db.execute(QUERIES[arm], args).fetchone()
    at = datetime.fromisoformat(day + "T23:59:59.999999+00:00")
    facts = await gate.current_facts(**SCOPE, subject=branch, effective_at=at)
    if not facts:
        return None
    (fact,) = facts
    evidence = await gate.evidence(
        **SCOPE, evidence_ids=[fact.id, *fact.support_event_ids], effective_at=at
    )
    return fact, evidence


def verify_event(record, event):
    assert (record.user_id, record.project) == tuple(SCOPE.values())
    assert (record.id, record.content) == (event.source, event.text)
    assert record.source == "tool_observed" and record.revision_state == "active"
    assert record.created_at == record.recorded_at == event.start


def validate(raw, arm, branch, day, catalog):
    if raw is None:
        return None
    if arm != "morgan":
        e = catalog[raw[6]]
        assert raw == e.row() and e.branch == branch
        return e
    fact, evidence = raw
    projection, record = evidence.records
    e = catalog[record.id]
    verify_event(record, e)
    assert not evidence.missing_ids and evidence.requested_ids == [fact.id, e.source]
    assert (
        fact.subject == e.branch == branch and fact.predicate == "release" and fact.object == e.name
    )
    assert projection.content == f"{branch} release {e.name}"
    assert projection.superseded_by == fact.superseded_by
    end = min(
        (r.start for r in catalog.values() if r.branch == branch and r.start > e.start),
        default=None,
    )
    assert e.day <= day and (end is None or day < end.date().isoformat())
    for f in fact, projection:
        assert (f.user_id, f.project) == tuple(SCOPE.values())
        assert f.id == "fact:" + e.name and f.source == "agent_inferred"
        assert f.support_event_ids == [e.source] and f.support_state == "current"
        assert f.recorded_at == f.valid_from == e.start and f.valid_to == end
    return e


async def read_all(db, gate, events, questions):
    # Include the losing sources of same-day ties in the storage check.
    catalog = {e.source: e for e in events}
    for i in range(0, len(events), 32):
        batch = events[i : i + 32]
        outcome = await gate.evidence(
            **SCOPE, evidence_ids=[e.source for e in batch], effective_at=events[-1].start
        )
        assert not outcome.missing_ids
        for record, e in zip(outcome.records, batch, strict=True):
            verify_event(record, e)
    assert sorted(db.execute("SELECT * FROM releases")) == sorted(e.row() for e in events)
    raw = {arm: [await lookup(db, gate, arm, *q) for q in questions] for arm in ARMS}
    answers = {
        arm: [validate(row, arm, *q, catalog) for row, q in zip(rows, questions, strict=True)]
        for arm, rows in raw.items()
    }
    return raw, answers


def score(questions, labels, events, answers):
    by_version = {e.name: e for e in events}
    expected = [by_version[v] if v else None for v in labels]
    branches = sorted({b for b, _ in questions}, key=lambda b: int(b.split(".")[1]))
    scores = {}
    for arm, found in answers.items():
        paired = list(zip(questions, expected, found, strict=True))
        failures = [i for i, (_, x, y) in enumerate(paired) if x != y]
        scores[arm] = {
            "exact": len(paired) - len(failures),
            "version_hits": sum(bool(x and y and x.name == y.name) for _, x, y in paired),
            "source_hits": sum(x is not None and x == y for _, x, y in paired),
            "abstentions": found.count(None),
            "correct_abstentions": sum(x is y is None for _, x, y in paired),
            "future": sum(y is not None and y.day > d for (_, d), _, y in paired),
            "stale": sum(y is not None and y.day <= d and y != x for (_, d), x, y in paired),
            "failure_indices": failures,
            "by_branch": {b: sum(x == y for (k, _), x, y in paired if k == b) for b in branches},
        }
    for s in scores.values():
        delta = {b: scores["morgan"]["by_branch"][b] - s["by_branch"][b] for b in branches}
        rng = random.Random(301)  # noqa: S311 - paired branch bootstrap
        gains = list(delta.values())
        draws = sorted(sum(rng.choices(gains, k=len(branches))) for _ in range(10000))
        s.update(morgan_minus_arm=delta, ci95_count=[draws[249], draws[9749]])
    return {
        "passed": all(scores[a]["exact"] == len(questions) for a in TIMED),
        "scores": scores,
        "expected": [*labels],
        "answers": {a: [e.name if e else None for e in rows] for a, rows in answers.items()},
    }


async def measure(db, gate, questions, verified):
    # The reopened correctness pass warmed both paths. Validation is outside measurement.
    ns = {arm: [] for arm in TIMED}
    peaks = {arm: [] for arm in TIMED}
    quantiles = {}
    for block in range(8):
        for arm in TIMED if block % 2 == 0 else reversed(TIMED):
            samples = []
            for q, expected in zip(questions, verified[arm], strict=True):
                start = time.perf_counter_ns()
                result = await lookup(db, gate, arm, *q)
                samples.append(time.perf_counter_ns() - start)
                assert result == expected
                del result
            ns[arm].append(samples)
    for arm in TIMED:
        times = sorted(v for block in ns[arm] for v in block)
        quantiles[arm] = [times[(len(times) * p - 1) // 100] for p in (50, 95, 99)]
        for _ in range(3):
            gc.collect()
            tracemalloc.start(1)
            tracemalloc.reset_peak()
            initial = tracemalloc.get_traced_memory()[0]
            panel = [await lookup(db, gate, arm, *q) for q in questions]
            peak = tracemalloc.get_traced_memory()[1] - initial
            tracemalloc.stop()
            assert panel == verified[arm]
            peaks[arm].append(peak)
            del panel
    return {"blocks_ns": ns, "p50_p95_p99_ns": quantiles, "python_peak_bytes": peaks}


async def replay(root, events, questions, labels):
    paths = {a: root / (a + ".db") for a in TIMED}
    clock = [events[0].start]
    ingestion = {}
    for first in (True, False):
        with (
            closing(sqlite3.connect(paths["sql"])) as db,
            closing(open_db(str(paths["morgan"]))) as conn,
        ):
            gate = MemoryGate(
                build_memory_module(conn, embedder=None, dim=16, clock=lambda: clock[0])
            )
            if first:
                schema(db)
                start = time.perf_counter_ns()
                insert_sql(db, events)
                ingestion["sql"] = time.perf_counter_ns() - start
                start = time.perf_counter_ns()
                await insert_morgan(gate, events, clock)
                ingestion["morgan"] = time.perf_counter_ns() - start
                original, answers = await read_all(db, gate, events, questions)
            else:
                raw, reopened = await read_all(db, gate, events, questions)
                assert raw == original and reopened == answers
                costs = await measure(db, gate, questions, raw)
    return {
        "restart_equal": True,
        "morgan_intervals": [
            [r[0].valid_from.isoformat(), r[0].valid_to and r[0].valid_to.isoformat()]
            if r
            else None
            for r in original["morgan"]
        ],
        "ingestion_ns": ingestion,
        "closed_bytes": {a: p.stat().st_size for a, p in paths.items()},
        **score(questions, labels, events, answers),
        **costs,
    }


def run(args):
    assert Path(morgan_brain.__file__).resolve().parent == Path.cwd() / "morgan_brain"
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    versions = [platform.python_version(), sqlite3.sqlite_version, version("sqlite-vec")]
    assert versions == ["3.12.3", "3.45.1", "0.1.9"]
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9) and not tracemalloc.is_tracing()
    assert os.environ["PYTHONHASHSEED"] == "0"
    csv_hash = DEV if args.dev else HELD
    branches = [f"1.{i}" for i in (range(9, 15) if args.dev else range(15, 18))]
    source = args.source.read_bytes()
    labels = args.csv.read_bytes()
    assert len(source) == 27266 and hashlib.sha256(source).hexdigest() == SOURCE
    assert hashlib.sha256(labels).hexdigest() == csv_hash
    events, counts = parse(source.decode(), branches)
    assert counts["future"] == 2 and sum(counts.values()) == 134
    counts["facts"] = len({(e.branch, e.day) for e in events})
    header, *cases = csv.reader(labels.decode().splitlines())
    assert header == ["branch", "date", "version"]
    assert Counter(row[0] for row in cases) == dict.fromkeys(branches, 5)
    questions = [(b, date.fromisoformat(day).isoformat()) for b, day, _ in cases]
    configure_logging(logging.WARNING)
    with tempfile.TemporaryDirectory() as tmp:
        result = asyncio.run(replay(Path(tmp), events, questions, [v for _, _, v in cases]))
    return {
        "head": head,
        "cpu": cpu,
        "versions": versions,
        "counts": counts,
        "questions": questions,
        "source_sha256": SOURCE,
        "labels_sha256": csv_hash,
        "source_commit": COMMIT,
        "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "catalog": {e.name: [e.day, e.source] for e in events},
        **result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required. Remove -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--holdout", action="store_true")
    parser.add_argument("source", type=Path)
    parser.add_argument("csv", type=Path)
    print(json.dumps(run(parser.parse_args()), sort_keys=True, separators=(",", ":")))
