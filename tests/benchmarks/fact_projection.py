"""Run on one pinned CPU with --dev MAIN CANDIDATE. Use --holdout only if development passes.

The unit is peak traced Python bytes above a fresh trace, excluding native SQLite allocations.
See docs/measurements/2026-12-31-fact-projection/protocol.md for the acceptance gates.
"""

import argparse
import asyncio
import gc
import hashlib
import json
import logging
import os
import platform
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
import tracemalloc
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median

NOW = datetime(2026, 12, 1, tzinfo=UTC)
START = NOW - timedelta(days=2)
PROJECTS = ("work", "personal", "team")
SCOPES = {"named": {}, "two": {"include_personal": True}, "all": {"all_projects": True}}
TERMS = ("missing", "foreign", "registry bonus", "atlas bonus", "shade", "relay", "swap", "swap")
STATES = {"0": "inactive_support", "1": "conflicted_support", "2": "current", "3": "unsupported"}
PAIRS = 7
SCRIPT = Path(__file__).resolve()


def records(seed, count, user, project):
    from morgan_brain.models import Memory, TemporalFact

    prefix = f"{seed}:{user}:{project}:"
    common = {"user_id": user, "project": project, "author_id": user, "source": "user_stated"}

    def event(key, parents=(), text="basis"):
        return Memory(
            **common,
            id=prefix + key,
            content=text,
            created_at=START,
            revises_event_ids=[prefix + p for p in parents],
        )

    yield event("root")
    yield event("source")
    for i in range(count):
        # Attach each fact while its support is current, then supersede or fork that source.
        if i == 1:
            yield event("left", ["root"])
        elif i == 2:
            yield event("right", ["root"])
        support = [prefix + ("root", "left", "source")[i]] if i < 3 else []
        words = "registry relay " + ("atlas " if i < 2 or i % 2 == 0 else "")
        if i < 2:
            words += "bonus "
        if user != "owner":
            words += "foreign "
        fields = {
            **common,
            "source": "agent_inferred" if i < 4 else "user_stated",
            "subject": f"subject{seed}x{i}",
            "predicate": {2: "paint_shade", 3: "paint_shade", 4: "swap"}.get(i, "holds"),
            "support_event_ids": support,
        }
        if i == 4:
            yield TemporalFact(**fields, id=prefix + "old", object="previous", valid_from=START)
        yield TemporalFact(
            **fields,
            id=prefix + str(i),
            object=words + "notes " * (i * seed % 31),
            valid_from=NOW if i == 4 else START,
        )
    yield TemporalFact(
        **common,
        id=prefix + "future",
        subject="future",
        predicate="swap",
        object="scheduled",
        valid_from=NOW + timedelta(days=1),
    )
    for i in range(4):
        yield event(f"note{i}", text="relay")


async def seed_database(gate, seed, count):
    from morgan_brain.models import Memory

    inputs = hashlib.sha256()
    for user in ("owner", "other"):
        for project in PROJECTS:
            for row in records(seed, count, user, project):
                inputs.update(row.model_dump_json().encode())
                if isinstance(row, Memory):
                    await gate.store(row)
                else:
                    await gate.upsert_fact(row, now=START)
    return inputs.hexdigest()


async def check_evidence(gate, seed, count):
    digest = hashlib.sha256()
    for project in PROJECTS:
        ids = [r.id for r in records(seed, count, "owner", project)]
        denied = [
            f"{seed}:other:{project}:2",
            f"{seed}:owner:{'team' if project == 'work' else 'work'}:2",
        ]
        for i in range(0, len(ids), 30):
            chunk = ids[i : i + 30]
            result = await gate.evidence(
                user_id="owner", project=project, evidence_ids=chunk + denied, effective_at=NOW
            )
            assert result.missing_ids == denied and [m.id for m in result.records] == chunk
            for m in result.records:
                if m.kind == "semantic":
                    assert m.support_state == STATES.get(m.id.split(":")[-1], "intrinsic")
                digest.update(m.model_dump_json().encode())
    return digest.hexdigest()


def check(q, response):
    rows = response.memories
    assert response.abstained == (not rows)
    assert response.reason == ("keyword_only" if rows else "empty")
    projects = set(q.scopes() or PROJECTS)
    for m in rows:
        assert m.project in projects and m.user_id == q.user_id
        assert m.id.split(":")[-1] not in {"0", "1", "future"}
        assert m.support_state not in ("inactive_support", "conflicted_support")
    if q.user_id == "absent" or q.text in TERMS[:2]:
        assert not rows
    elif q.text == "shade":
        assert len(rows) == min(q.top_k, 2 * len(projects))
        assert all(m.support_state in ("current", "unsupported") for m in rows)
    elif q.text == "swap":
        suffix = ":old" if q.effective_at < NOW else ":4"
        assert len(rows) == len(projects) and all(m.id.endswith(suffix) for m in rows)
    else:
        assert len(rows) == q.top_k
        assert sum(m.kind == "episodic" for m in rows) == (4 if q.text == "relay" else 0)
    outcome = [response.reason, response.abstained, [m.model_dump_json() for m in rows]]
    return hashlib.sha256(json.dumps(outcome).encode()).hexdigest()


async def measure(gate, seed, count):
    from morgan_brain.models import MemoryQuery

    queries = [
        MemoryQuery(
            **scope,
            user_id="owner",
            project="work",
            text=text,
            effective_at=NOW - timedelta(microseconds=int(i == 6)),
            top_k=8,
        )
        for scope in SCOPES.values()
        for i, text in enumerate(TERMS)
    ]
    controls = [
        queries[4].model_copy(update={"top_k": 1}),
        queries[2].model_copy(update={"user_id": "absent"}),
    ]
    answers = [check(q, await gate.recall(q)) for q in controls]
    peaks, times = [], []
    for trace in (True, False):
        if trace:
            tracemalloc.start(1)
        for q in (queries[0], queries[2]):
            await gate.recall(q)
        tracemalloc.stop()
        for i, q in enumerate(queries):
            gc.collect()
            if trace:
                tracemalloc.start(1)
                tracemalloc.reset_peak()
                initial = tracemalloc.get_traced_memory()[0]
                response = await gate.recall(q)
                peak = tracemalloc.get_traced_memory()[1] - initial
                tracemalloc.stop()
                peaks.append(peak)
                answers.append(check(q, response))
            else:
                start = time.perf_counter_ns()
                response = await gate.recall(q)
                times.append(time.perf_counter_ns() - start)
                assert check(q, response) == answers[i + len(controls)]
            del response
    return {
        "peak_bytes": peaks,
        "elapsed_ns": times,
        "answers": hashlib.sha256("".join(answers).encode()).hexdigest(),
        "queries": hashlib.sha256(
            "".join(q.model_dump_json() for q in queries + controls).encode()
        ).hexdigest(),
        "evidence": await check_evidence(gate, seed, count),
    }


async def worker(action, path, seed, count):
    import sqlite_vec

    import morgan_brain
    from morgan_brain.composition import build_memory_module
    from morgan_brain.logging_setup import configure_logging
    from morgan_brain.memory.gate import MemoryGate
    from morgan_brain.memory.store.db import open_db

    assert Path(morgan_brain.__file__).parent == Path.cwd() / "morgan_brain"
    configure_logging(logging.WARNING)
    with closing(open_db(path)) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: NOW))
        if action == "seed":
            return {
                "inputs": await seed_database(gate, seed, count),
                "sqlite_vec": sqlite_vec.__version__,
            }
        conn.execute("PRAGMA query_only=ON")
        return await measure(gate, seed, count)


def score(blocks):
    def gains(indices):
        medians = [
            [median(row["peak_bytes"][i] for i in indices) for row in pair] for pair in blocks
        ]
        return [(base - candidate) / base for base, candidate in medians]

    savings = gains(range(24))
    rng = random.Random(301)  # noqa: S311 - reproducible bootstrap
    samples = sorted(median(rng.choices(savings, k=PAIRS)) for _ in range(10000))
    groups = {name: median(gains(range(i * 8, i * 8 + 8))) for i, name in enumerate(SCOPES)}
    for name, start in (("unrelated", 0), ("broad", 2)):
        groups[name] = median(gains([i for i in range(24) if i % 8 in (start, start + 1)]))
    latency = [
        [median(metric(pair[i]["elapsed_ns"]) for pair in blocks) for i in (0, 1)]
        for metric in (sum, lambda x: sorted(x)[-2])
    ]
    passed = (
        median(savings) >= 0.2
        and sum(x > 0 for x in savings) >= 6
        and samples[249] > 0
        and min(groups["unrelated"], groups["broad"]) >= 0.2
        and min(groups.values()) >= 0
        and all(b <= 1.1 * a for a, b in latency)
    )
    return {
        "passed": passed,
        "paired_reductions": savings,
        "median_reduction": median(savings),
        "ci95": [samples[249], samples[9749]],
        "group_reductions": groups,
        "median_total_p95_ns": latency,
    }


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    assert not git("status", "--porcelain", "--", "morgan_brain")
    return git("rev-parse", "HEAD")


def compare(roots, path, seed, count):
    def run(root, action):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-B", str(SCRIPT), action, str(path), str(seed), str(count)],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(root), "PYTHONHASHSEED": "0"},
            )
        )

    heads = list(map(revision, roots))
    affinity = sorted(os.sched_getaffinity(0))
    assert len(affinity) == 1 and heads[0] != heads[1]
    info = run(roots[0], "seed")
    blocks = []
    for pair in range(PAIRS):
        results = {}
        for arm in (pair % 2, 1 - pair % 2):
            result = run(roots[arm], "measure")
            for key in ("queries", "answers", "evidence"):
                value = result.pop(key)
                assert info.setdefault(key, value) == value, key
            results[arm] = result
        blocks.append([results[0], results[1]])
    assert heads == list(map(revision, roots))
    return {
        **info,
        **score(blocks),
        "blocks": blocks,
        "heads": heads,
        "seed": seed,
        "count": count,
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "cpu": affinity,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "clock": NOW.isoformat(),
        "scopes": list(SCOPES),
        "terms": TERMS,
    }


def main():
    if sys.argv[1:2] in (["seed"], ["measure"]):
        action, path, seed, count = sys.argv[1:]
        assert Path(path).exists() == (action == "measure")
        return asyncio.run(worker(action, path, int(seed), int(count)))
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--dev", action="store_true")
    stage.add_argument("--holdout", action="store_true")
    parser.add_argument("main", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    split = (1163, 256) if args.dev else (9479, 1024)
    with tempfile.TemporaryDirectory() as tmp:
        return compare(
            [args.main.resolve(), args.candidate.resolve()], Path(tmp) / "facts.db", *split
        )


if __name__ == "__main__":
    if not __debug__ or tracemalloc.is_tracing():
        raise ValueError("Require assertions enabled and no pre-existing allocation trace")
    print(json.dumps(main(), separators=(",", ":")))
