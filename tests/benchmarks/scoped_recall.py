"""Run with two trusted, clean checkouts: python scoped_recall.py BASE CANDIDATE > run.json

Seven pairs alternate AB/BA. The primary endpoint is held-out, one-project keyword
recall among sixteen projects. Require >=20% median paired block-time reduction,
>=6 wins, positive bootstrap lower bound and positive development reduction.
Secondary median block time and every median block p95 may regress at most 10%.
Any eligibility or complete output mismatch aborts the run. No model calls.
"""

# ruff: noqa: S311 -- seeded fixture and bootstrap, no secrets
import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import platform
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from statistics import median

NOW = datetime(2026, 1, 15, 12, tzinfo=UTC)
SPLITS = {"dev": (2048, 4, 131), "held": (8192, 16, 881), "single": (8192, 1, 881)}
PANELS = {
    "dev": "dev",
    "held": "held",
    "two": "held",
    "all": "held",
    "hybrid": "held",
    "single": "single",
}
PAIRS = 7
WARMUP = 8


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def project(number):
    return f"project{number}" if number else "personal"


def corpus(count, projects, seed):
    """Each 32-row group has a fork and merge, replacement, and three ineligible targets."""
    rng = random.Random(seed)
    for start in range(0, count, 32):
        cycle, number = divmod(start // 32, projects)
        owner = "other" if cycle % 16 >= 14 else "owner"
        tag = (cycle % 16 - 14) if owner == "other" else cycle % 8
        for i in range(32):
            parents = {7: [1], 15: [1], 23: [7, 15], 31: [30]}.get(i, [])
            offset = {7: -1, 15: 0, 23: 1, 29: 2, 31: 0}.get(i, -2)
            marker = ""
            if i in (1, 7, 15, 23):
                marker = f"anchor{seed}x{tag}"
            elif i >= 27:
                marker = f"target{seed}x{tag}"
            yield {
                "id": f"event{seed}x{start + i}",
                "user_id": owner,
                "project": project(number),
                "content": f"broad{seed}x{i % 8} {marker} item{rng.getrandbits(64)}",
                "created_at": NOW + timedelta(microseconds=offset),
                "revises_event_ids": [f"event{seed}x{start + p}" for p in parents],
                "source": "user_stated",
                "author_id": owner,
                "origin_kind": "ask_conflict_guard" if i == 28 else "remember",
                "status": "quarantined" if i == 27 else "stored",
            }


def questions(panel):
    _, projects, seed = SPLITS[PANELS[panel]]
    rng = random.Random(seed)
    for i in range(8):
        for token in ("target", "broad", "missing", "anchor"):
            yield {
                "user_id": "owner",
                "project": project(rng.randrange(1, projects) if projects > 1 else 0),
                "include_personal": panel == "two",
                "all_projects": panel == "all",
                "text": f"{token}{seed}x{i}",
                "top_k": 8,
                "effective_at": NOW + timedelta(microseconds=i % 4 - 2),
            }


def check(rows, queries, returned, hybrid):
    """An independent set oracle. The control separately pins exact ordering and metadata."""
    for q, ids in zip(queries, returned, strict=True):
        active = [
            r
            for r in rows
            if r["user_id"] == q["user_id"]
            and r["created_at"] <= q["effective_at"]
            and r["status"] == "stored"
            and (
                q["all_projects"]
                or r["project"] == q["project"]
                or (q["include_personal"] and r["project"] == "personal")
            )
        ]
        parents = {p for r in active for p in r["revises_event_ids"]}
        eligible = {
            r["id"]
            for r in active
            if r["origin_kind"] != "ask_conflict_guard"
            and (hybrid or q["text"] in r["content"].split())
        } - parents
        assert len(ids) == len(set(ids)) == min(q["top_k"], len(eligible)), q
        assert set(ids) <= eligible, q


async def worker(directory, prepare):
    import sqlite_vec

    import morgan_brain
    from morgan_brain.composition import build_memory_module
    from morgan_brain.logging_setup import configure_logging
    from morgan_brain.memory.embedder import FakeEmbedder
    from morgan_brain.memory.gate import MemoryGate
    from morgan_brain.memory.store.db import open_db
    from morgan_brain.models import Memory, MemoryQuery

    assert Path(morgan_brain.__file__).parent == Path.cwd() / "morgan_brain"
    configure_logging(logging.WARNING)
    results = {}
    for panel, split in PANELS.items():
        hybrid = panel == "hybrid"
        if prepare and panel != split and not hybrid:
            continue
        path = directory / (panel if hybrid else split)
        assert path.exists() != prepare
        with closing(open_db(str(path))) as conn:
            gate = MemoryGate(
                build_memory_module(
                    conn, embedder=FakeEmbedder(16) if hybrid else None, dim=16, clock=lambda: NOW
                )
            )
            if prepare:
                for row in corpus(*SPLITS[split]):
                    await gate.store(Memory(**row))
                continue
            conn.execute("PRAGMA query_only=ON")
            queries = [MemoryQuery(**q) for q in questions(panel)]
            for q in queries[:WARMUP]:
                await gate.recall(q)
            timings, answers = [], []
            for q in queries:
                start = time.perf_counter_ns()
                outcome = await gate.recall(q)
                timings.append(time.perf_counter_ns() - start)
                assert outcome.abstained == (not outcome.memories)
                answers.append(
                    (
                        outcome.reason,
                        outcome.abstained,
                        [m.model_dump(mode="json") for m in outcome.memories],
                    )
                )
            results[panel] = {
                "ns": timings,
                "answer_sha256": digest(answers),
                "ids": [[m["id"] for m in a[2]] for a in answers],
            }
    return results if not prepare else sqlite_vec.__version__


def revision(path):
    def git(*args):
        return subprocess.check_output(
            [os.environ.get("GIT", "git"), *args], cwd=path, text=True
        ).strip()

    if git("status", "--porcelain", "--", "morgan_brain"):
        raise ValueError(f"Uncommitted package changes in {path}")
    return git("rev-parse", "HEAD")


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def median_time_ratio(base, candidate):
    """Compare inclusive timing thresholds before rounding reductions for reports."""
    return median(Fraction(sum(b), sum(a)) for a, b in zip(base, candidate, strict=True))


def median_total_within(base, candidate):
    return 10 * median(Fraction(sum(b)) for b in candidate) <= 11 * median(
        Fraction(sum(b)) for b in base
    )


def median_p95_within(base, candidate):
    def tail(arm):
        return median(Fraction(percentile(b, 0.95)) for b in arm)

    return 10 * tail(candidate) <= 11 * tail(base)


def summarize(blocks):
    base, candidate = blocks
    savings = [1 - sum(b) / sum(a) for a, b in zip(base, candidate, strict=True)]
    rng = random.Random(301)
    bootstrap = sorted(median(rng.choices(savings, k=PAIRS)) for _ in range(10000))
    p95s = [median(percentile(b, 0.95) for b in arm) for arm in blocks]
    return {
        "median_reduction": median(savings),
        "wins": sum(x > 0 for x in savings),
        "paired_ci95": [bootstrap[249], bootstrap[9749]],
        "median_p95_reduction": 1 - p95s[1] / p95s[0],
        "pooled_p50_p95_p99_ms": [
            [percentile([n for b in arm for n in b], p) / 1e6 for p in (0.5, 0.95, 0.99)]
            for arm in blocks
        ],
        "blocks_ns": blocks,
    }


def compare(paths, directory):
    def run(path, stage):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-B", str(Path(__file__).resolve()), stage, str(directory)],
                cwd=path,
                env={**os.environ, "PYTHONPATH": str(path)},
            )
        )

    heads = list(map(revision, paths))
    vec = run(paths[0], "--prepare")
    panels = {panel: [[], []] for panel in PANELS}
    expected = {}
    for pair in range(PAIRS):
        for arm in (pair % 2, 1 - pair % 2):
            measured = run(paths[arm], "--measure")
            for panel, split in PANELS.items():
                result = measured[panel]
                if panel not in expected:
                    rows, queries = list(corpus(*SPLITS[split])), list(questions(panel))
                    check(rows, queries, result["ids"], panel == "hybrid")
                    expected[panel] = {
                        "corpus_sha256": digest(rows),
                        "queries_sha256": digest(queries),
                        "answer_sha256": result["answer_sha256"],
                    }
                assert result["answer_sha256"] == expected[panel]["answer_sha256"], panel
                panels[panel][arm].append(result["ns"])
    assert heads == list(map(revision, paths))
    stats = {p: expected[p] | summarize(blocks) for p, blocks in panels.items()}
    held = stats["held"]
    passed = (
        median_time_ratio(*panels["held"]) <= Fraction(4, 5)
        and held["wins"] >= 6
        and held["paired_ci95"][0] > 0
        and stats["dev"]["median_reduction"] > 0
        and all(median_p95_within(*blocks) for blocks in panels.values())
        and all(
            median_total_within(base, candidate)
            for panel, (base, candidate) in panels.items()
            if panel != "held"
        )
    )
    return {
        "heads": heads,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "sqlite": sqlite3.sqlite_version,
        "sqlite_vec": vec,
        "splits": SPLITS,
        "warmup": WARMUP,
        "pairs": PAIRS,
        "panels": stats,
        "timing_gate": passed,
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required for the eligibility and parity checks")
    if sys.argv[1:2] in (["--prepare"], ["--measure"]):
        print(json.dumps(asyncio.run(worker(Path(sys.argv[2]), sys.argv[1] == "--prepare"))))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("base", type=Path)
        parser.add_argument("candidate", type=Path)
        args = parser.parse_args()
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(compare([args.base.resolve(), args.candidate.resolve()], Path(tmp))))
