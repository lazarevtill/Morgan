"""Offline consolidation selection and capture. See the 2026-12-31-source-selection protocol.

taskset -c 4 python -B .../consolidation_sources.py --candidate-sha SHA --dev MAIN CANDIDATE
Repeat on CPU 9. Replace --dev with --holdout dev4.json dev9.json after both pass.
"""

import argparse
import asyncio
import gc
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
import tracemalloc
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import median

BASE = "cc91292269b1dabc168dab2a748d94d210746565"
SCRIPT = Path(__file__).resolve()
DEV, HOLDOUT = [4523, 4096], [9187, 8192]
NOW = datetime(2026, 12, 31, tzinfo=UTC)
PROJECTS = ("dense", "sparse", "small")
CELLS = {f"{p}_{op}": (p, op) for p in PROJECTS for op in ("select", "capture")}
ENV = dict.fromkeys(
    ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "PYTHONNOUSERSITE"), "1"
)
ENV["PYTHONHASHSEED"] = "0"


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def receipt_digest(record):
    return digest({k: v for k, v in record.items() if k != "receipt_sha256"})


def identity(seed, project, index, user="owner"):
    return digest([seed, user, project, index])[:32]


async def populate(gate, clock, seed, count):
    from morgan_brain.models import Memory, TemporalFact

    inputs = hashlib.sha256()
    clock[0] = NOW - timedelta(days=1)
    scopes = [("owner", p, 64 if p == "small" else count) for p in PROJECTS]
    for user, project, size in [*scopes, ("other", "dense", 1)]:
        scope = {"user_id": user, "project": project}
        eligible = []
        stride = size // 64 if project == "sparse" else 1
        for i in range(size):
            clock[0] += timedelta(seconds=1)
            key = identity(seed, project, i, user)
            source = "agent_inferred"
            if (i + 1) % stride == 0:
                source = ("user_stated", "tool_observed")[len(eligible) % 2]
                eligible.append(key)
            event = Memory(
                **scope,
                id=key,
                author_id=user,
                source=source,
                content=f"inventory item {i}",
                created_at=NOW - timedelta(days=2, seconds=i),
            )
            inputs.update(digest([clock[0], event.model_dump(mode="json")]).encode())
            await gate.store(event)
        if user == "other":
            continue
        for j, key in enumerate(eligible[-24:]):
            clock[0] += timedelta(seconds=1)
            fact = TemporalFact(
                **scope,
                id=f"fact-{project}-{j}",
                source="agent_inferred",
                subject=f"entry{j}",
                predicate="records",
                object="item",
                support_event_ids=[key],
                valid_from=clock[0],
            )
            inputs.update(digest(fact.model_dump(mode="json")).encode())
            await gate.upsert_fact(fact, now=clock[0])
            if j % 2:
                clock[0] += timedelta(seconds=1)
                await gate.close_fact(fact.id, **scope, now=clock[0])
                inputs.update(digest([fact.id, clock[0]]).encode())
    return inputs.hexdigest()


def expected(seed, count, project):
    size = 64 if project == "small" else count
    stride = size // 64 if project == "sparse" else 1
    newest = range(size - 1, -1, -stride)
    # Dense fills the limit from uncited rows. Sparse and small need ten citations.
    uncited = newest[24:74]
    indices = [*uncited, *newest[: 50 - len(uncited)]]
    return [identity(seed, project, i) for i in indices]


async def request(gate, project, op, user="owner"):
    if op == "capture":
        generation = gate.capture_erasure_generation()
    ids = gate.newest_consolidation_sources(user_id=user, project=project)
    if op == "select":
        return ids, None
    result = await gate.capture_consolidation_basis(
        user_id=user, project=project, event_ids=ids, generation=generation
    )
    return ids, result


def validate(result, oracle, project):
    ids, captured = result
    assert ids == oracle
    if captured is None:
        return digest(ids)
    basis = captured.basis
    assert basis.generation == 0 and basis.prepared_at == NOW
    assert [m.id for m in captured.episodics] == [s.event_id for s in basis.sources] == ids
    current = {f"fact-{project}-{j}" for j in range(0, 24, 2)} if len(oracle) == 50 else set()
    assert set(basis.fact_ids) == {f.id for f in captured.facts} == current
    return digest(
        [
            asdict(basis),
            [row.model_dump(mode="json") for row in (*captured.episodics, *captured.facts)],
        ]
    )


async def measure(gate, seed, count):
    import resource

    answers = {}
    for user, project, ids in (
        ("owner", "empty", []),
        ("other", "dense", [identity(seed, "dense", 0, "other")]),
    ):
        result = await request(gate, project, "capture", user)
        answers[user] = validate(result, ids, project)
        del result
    cells = {key: {"ns": [], "bytes": []} for key in CELLS}
    for trace in (False, True):
        for key, (project, op) in CELLS.items():
            oracle = expected(seed, count, project)
            for i in range(3) if trace else range(-2, 8):
                if trace:
                    gc.collect()
                    tracemalloc.start(1)
                    tracemalloc.reset_peak()
                    initial = tracemalloc.get_traced_memory()[0]
                    result = await request(gate, project, op)
                    peak = tracemalloc.get_traced_memory()[1] - initial
                    tracemalloc.stop()
                    cells[key]["bytes"].append(peak)
                else:
                    start = time.perf_counter_ns()
                    result = await request(gate, project, op)
                    elapsed = time.perf_counter_ns() - start
                    if i >= 0:
                        cells[key]["ns"].append(elapsed)
                value = validate(result, oracle, project)
                assert answers.setdefault(key, value) == value
                del result
        if not trace:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"cells": cells, "rss_kib": rss, "answers": digest(answers)}


def worker(action, path, seed, count):
    import morgan_brain
    from morgan_brain.composition import build_memory_module
    from morgan_brain.logging_setup import configure_logging
    from morgan_brain.memory.gate import MemoryGate
    from morgan_brain.memory.store.db import open_db

    assert action in ("seed", "measure") and Path(path).exists() == (action == "measure")
    assert not tracemalloc.is_tracing()
    assert Path(morgan_brain.__file__).resolve().parent == Path.cwd() / "morgan_brain"
    configure_logging(logging.WARNING)
    clock = [NOW]
    with closing(open_db(path)) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: clock[0]))
        if action == "seed":
            result = asyncio.run(populate(gate, clock, int(seed), int(count)))
        else:
            conn.execute("PRAGMA query_only=ON")
            result = asyncio.run(measure(gate, int(seed), int(count)))
    print(json.dumps(result))


def bootstrap(savings):
    # Common denominators let us sort as integers and retain exact even-sample medians.
    unit = math.lcm(*(v.denominator for v in savings))
    values = [int(v * unit) for v in savings]
    rng = random.Random(301)  # noqa: S311 - deterministic paired bootstrap
    sums = sorted(sum(sorted(rng.choices(values, k=8))[3:5]) for _ in range(10000))
    return [Fraction(sums[i], 2 * unit) for i in (249, 9749)]


def positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def score_cell(pairs, large):
    savings, differences, times = [], [], []
    for control, candidate in pairs:
        for row in control, candidate:
            assert len(row["ns"]) == 8 and len(row["bytes"]) == 3
            assert all(positive_int(v) for v in row["ns"] + row["bytes"])
        old, new = median(control["bytes"]), median(candidate["bytes"])
        savings.append(Fraction(old - new, old))
        differences.append(old - new)
        times.append(Fraction(sum(candidate["ns"]), sum(control["ns"])))
    interval = bootstrap(savings)
    wins = sum(x > 0 for x in savings)
    passed = median(times) <= Fraction(11, 10) and (
        not large
        or (
            median(savings) >= Fraction(1, 5)
            and median(differences) >= 192 * 1024
            and wins >= 7
            and interval[0] > 0
        )
    )
    quantiles = []
    for arm in range(2):
        ns = sorted(t for pair in pairs for t in pair[arm]["ns"])
        quantiles.append([ns[31], ns[60], ns[63]])  # nearest rank, 64 observations
    return {
        "passed": passed,
        "wins": wins,
        "saving": float(median(savings)),
        "saved_bytes": median(differences),
        "time_ratio": float(median(times)),
        "ci95": list(map(float, interval)),
        "median_peak_bytes": [median(median(p[i]["bytes"]) for p in pairs) for i in range(2)],
        "median_block_ns": [median(sum(p[i]["ns"]) for p in pairs) for i in range(2)],
        "p50_p95_p99_ns": quantiles,
    }


def score(blocks):
    assert len(blocks) == 8 and all(len(pair) == 2 for pair in blocks)
    for pair in blocks:
        for row in pair:
            assert row["cells"].keys() == CELLS.keys()
            assert positive_int(row["rss_kib"])
    a, b = [median(pair[i]["rss_kib"] for pair in blocks) for i in range(2)]
    cells = {
        key: score_cell(
            [[row["cells"][key] for row in pair] for pair in blocks], project != "small"
        )
        for key, (project, _) in CELLS.items()
    }
    rss_ok = b - a <= 8192 or 10 * b <= 11 * a
    return {
        "passed": rss_ok and all(cell["passed"] for cell in cells.values()),
        "rss_kib": [a, b],
        "cells": cells,
    }


def require_pass(dev, settings):
    assert len(dev) == 2 and {r["cpu"] for r in dev} == {4, 9}
    for r in dev:
        assert r["receipt_sha256"] == receipt_digest(r)
        assert r["settings"] == settings and r["split"] == DEV
        assert r["inputs"] == dev[0]["inputs"] and r["answers"] == dev[0]["answers"]
        assert r["score"] == score(r["blocks"]) and r["score"]["passed"]


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    assert not git("status", "--porcelain", "--untracked-files=all")
    return git("rev-parse", "HEAD")


def compare(roots, path, split):
    deadline = time.monotonic() + 300

    def run(arm, action):
        root = roots[arm]
        entry = "import runpy,sys;runpy.run_path(sys.argv[1])['worker'](*sys.argv[2:])"
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    entry,
                    str(SCRIPT),
                    action,
                    str(path),
                    *map(str, split),
                ],
                cwd=root,
                env={**os.environ, **ENV, "PYTHONPATH": str(root)},
                timeout=deadline - time.monotonic(),
            )
        )

    def snapshot():
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    data = {"inputs": run(0, "seed"), "blocks": []}
    data["db_sha256"] = snapshot()
    for i in range(8):
        pair = {}
        for arm in (i % 2, 1 - i % 2):
            row = run(arm, "measure")
            answers = row.pop("answers")
            assert data.setdefault("answers", answers) == answers
            assert snapshot() == data["db_sha256"]
            pair[arm] = row
        data["blocks"].append([pair[0], pair[1]])
    data["score"] = score(data["blocks"])
    assert time.monotonic() <= deadline
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dev", action="store_true")
    group.add_argument("--holdout", nargs=2, type=Path, metavar=("DEV4", "DEV9"))
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("roots", nargs=2, type=Path, metavar="ROOT")
    args = parser.parse_args()
    roots = [p.resolve() for p in args.roots]
    heads = list(map(revision, roots))
    assert heads == [BASE, args.candidate_sha] and heads[0] != heads[1]
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in {4, 9}
    versions = [platform.python_version(), sqlite3.sqlite_version, version("sqlite-vec")]
    assert versions == ["3.12.3", "3.45.1", "0.1.9"]
    settings = {
        "heads": heads,
        "runner": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python_sqlite_vec": versions,
        "env": ENV,
        "as_of": NOW.isoformat(),
    }
    if args.holdout:
        require_pass([json.loads(p.read_text()) for p in args.holdout], settings)
    split = DEV if args.dev else HOLDOUT
    with tempfile.TemporaryDirectory() as tmp:
        result = compare(roots, Path(tmp) / "snapshot.db", split)
    assert heads == list(map(revision, roots))
    assert settings["runner"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    result.update(settings=settings, cpu=cpu, split=split)
    result["receipt_sha256"] = receipt_digest(result)
    print(json.dumps(result, sort_keys=True))


if not __debug__:
    raise SystemExit("Assertions required. Remove -O.")
if __name__ == "__main__":
    main()
