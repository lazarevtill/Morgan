"""Attribute recall time to isolated revision families on one pinned Linux CPU.

Run python -B -m tests.benchmarks.family_cost from a clean checkout. The screen
measures work available for a later experiment, not a speedup.
"""

import asyncio
import hashlib
import json
import logging
import os
import platform
import random
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing, nullcontext
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns as tick
from unittest.mock import patch

import sqlite_vec

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.revisions import RevisionResolver
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemoryQuery
from tests.benchmarks import scoped_recall as sr

BASE = "9226100f5596468749b3f58f12690eca59c704ae"
TREE = "5748509d27dc91e2bedda633afb2a0568148e0f2"
SEED = 4199
SIZES = (64, 512, 4096)
PAIRS = 8
PASSES = 3
MODES = ("keyword", "hybrid")


def corpus(n):
    rows = list(sr.corpus(n + 64, 1, SEED))
    for i, r in enumerate(rows):
        r["user_id"] = r["author_id"] = "other" if n <= i < n + 32 else "owner"
        r["project"] = sr.project(int(i >= n + 32))
        if i >= n:
            # Identical text, separate IDs, parent links and authority.
            r["content"] = rows[i - n]["content"]
        else:
            r["content"] += "".join(f" wide{SEED}x{j}" for j in range(8) if (i + j) % 8 < 4)
    return rows


def questions(rows, mode):
    terms = [(f"wide{SEED}x{j}", j % 4 - 2) for j in range(8)]
    terms.extend((rows[i]["content"].split()[1], 0) for i in (2, 9, 18, 26))
    terms.extend((f"{tag}{SEED}x0", 0) for tag in ("target", "anchor", "absent", "missing"))
    random.Random(SEED).shuffle(terms)  # noqa: S311 - reproducible query order
    return [
        {
            "user_id": "owner",
            "project": "personal",
            "include_personal": False,
            "all_projects": False,
            "text": text,
            "keyword_only": mode == "keyword",
            "top_k": 8,
            "effective_at": sr.NOW + timedelta(microseconds=offset),
        }
        for text, offset in terms
    ]


def physical_roots(conn, rows):
    """Check stored lineage against fixture parents without query eligibility filters."""
    expected = {}
    for r in rows:
        user, project = r["user_id"], r["project"]
        # The gate persists merge parents in canonical ID order.
        parents = sorted(r["revises_event_ids"])
        roots = {expected[user, project, p][0] for p in parents}
        assert len(roots) <= 1
        expected[user, project, r["id"]] = (next(iter(roots), r["id"]), parents, r["status"])
    stored = {
        (u, p, i): (root, json.loads(parents), status)
        for u, p, i, root, parents, status in conn.execute(
            "SELECT user_id,project,id,revision_root_id,revises_event_ids,status FROM memories"
        )
    }
    assert expected == stored
    counts = Counter((u, p, root) for (u, p, _), (root, _, _) in stored.items())
    return {
        key
        for key, (root, parents, status) in stored.items()
        if status == "stored" and key[2] == root and not parents and counts[key] == 1
    }


def calibrate():
    samples = []
    for _ in range(10001):
        start = tick()
        samples.append(tick() - start)
    return median(samples)


def probe(roots, fee, stats):
    original = RevisionResolver.family

    def timed(resolver, event):
        key = (event.user_id, event.project, event.revision_root_id or event.id)
        if key in resolver._cache:
            stats["hits"] += 1
        else:
            stats["misses"] += 1
            if key in roots:
                start = tick()
                value = original(resolver, event)
                raw = tick() - start
                stats["eligible"] += 1
                stats["raw_ns"] += raw
                stats["eligible_ns"] += max(0, raw - fee)
                return value
        return original(resolver, event)

    return patch.object(RevisionResolver, "family", timed)


def payload(outcomes):
    answers = []
    for result in outcomes:
        assert result.abstained == (not result.memories)
        answers.append(
            (result.reason, result.abstained, [m.model_dump(mode="json") for m in result.memories])
        )
    return sr.digest(answers)


async def measure(gate, rows, queries, roots, fee):
    stats = Counter()
    requests = [MemoryQuery(**q) for q in queries]
    times, answers, eligible = [], [], []
    instrument = fee is not None
    with probe(roots, fee, stats) if instrument else nullcontext():
        warm = [await gate.recall(q) for q in requests[: sr.WARMUP]]
        stats.clear()
        for _ in range(PASSES):
            batch = []
            for q in requests:
                before = stats["eligible_ns"]
                start = tick()
                outcome = await gate.recall(q)
                times.append(tick() - start)
                eligible.append(stats["eligible_ns"] - before)
                batch.append(outcome)
            answers.append(batch)
    first = answers[0]
    expected = payload(first)
    assert all(payload(batch) == expected for batch in answers[1:])
    assert payload(warm) == payload(first[: sr.WARMUP])
    ids = [[m.id for m in outcome.memories] for outcome in first]
    sr.check(rows, queries, ids, not queries[0]["keyword_only"])
    block = {"ns": times, "answer_sha256": expected}
    if instrument:
        assert stats["eligible"] <= stats["misses"] and sum(eligible) == stats["eligible_ns"]
        block.update(stats, eligible_by_call_ns=eligible, clock_ns=fee)
    return block


async def worker(directory, stage):
    configure_logging(logging.WARNING)
    result = {}
    preparing = stage == "prepare"
    fee = calibrate() if stage == "instrumented" else None
    for n in SIZES:
        rows = corpus(n)
        path = directory / f"{n}.db"
        assert path.exists() != preparing
        with closing(open_db(str(path))) as conn:
            gate = MemoryGate(
                build_memory_module(conn, embedder=FakeEmbedder(16), dim=16, clock=lambda: sr.NOW)
            )
            if preparing:
                for row in rows:
                    identity = await gate.store(Memory(**row))
                    assert identity == row["id"]
            conn.execute("PRAGMA query_only=ON")
            roots = physical_roots(conn, rows)
            fixture = sr.digest(rows)
            for mode in MODES:
                queries = questions(rows, mode)
                item = {
                    "n": n,
                    "corpus_sha256": fixture,
                    "queries_sha256": sr.digest(queries),
                    "roots_sha256": sr.digest(sorted(roots)),
                    "roots": len(roots),
                }
                if not preparing:
                    item["block"] = await measure(gate, rows, queries, roots, fee)
                result[f"{n}_{mode}"] = item
    return result


def decision(cells):
    failed = []
    primary = []
    assert set(cells) == {f"{n}_{m}" for n in SIZES for m in MODES}
    summaries = {}
    for key, cell in cells.items():
        plain, observed = cell["plain"], cell["instrumented"]
        assert len(plain) == len(observed) == PAIRS
        original = [b["ns"] for b in plain]
        traced = [b["ns"] for b in observed]
        assert all(len(x) == 16 * PASSES and min(x) > 0 for x in original + traced)
        assert len({b["answer_sha256"] for b in plain + observed}) == 1, key
        assert len({(b["hits"], b["misses"], b["eligible"]) for b in observed}) == 1, key
        share = median(Fraction(b["eligible_ns"], sum(b["ns"])) for b in observed)
        if not sr.median_total_within(original, traced):
            failed.append(key + "_total")
        if not sr.median_p95_within(original, traced):
            failed.append(key + "_p95")
        if cell["n"] in (64, 512):
            primary.append(share)
            if share < Fraction(1, 5):
                failed.append(key + "_share")
        summaries[key] = {
            "share": float(share),
            "total_ratio": median(map(sum, traced)) / median(map(sum, original)),
            "p95_ratio": median(sr.percentile(x, 0.95) for x in traced)
            / median(sr.percentile(x, 0.95) for x in original),
        }
    assert len(primary) == 4
    mean = sum(primary) / 4
    if mean < Fraction(3, 10):
        failed.append("primary_mean")
    return {
        "passed": not failed,
        "failed": failed,
        "primary_mean": float(mean),
        "summary": summaries,
    }


def identity():
    head = sr.revision(Path.cwd())
    git = os.environ.get("GIT", "git")
    assert not subprocess.check_output([git, "status", "--porcelain"])
    assert (
        subprocess.check_output([git, "rev-parse", "HEAD:morgan_brain"], text=True).strip() == TREE
    )
    assert platform.system() == "Linux" and platform.python_version() == "3.12.3"
    assert sqlite3.sqlite_version == "3.45.1" and os.environ.get("PYTHONHASHSEED") == "0"
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "morgan_brain" and getattr(module, "__file__", None):
            assert Path(module.__file__).resolve().is_relative_to(Path.cwd() / "morgan_brain")
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9)
    return {
        "head": head,
        "base": BASE,
        "tree": TREE,
        "cpu": cpu,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "sqlite_vec": sqlite_vec.__version__,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scoped_recall_sha256": hashlib.sha256(Path(sr.__file__).read_bytes()).hexdigest(),
    }


def screen(directory):
    source = identity()
    cells = asyncio.run(worker(directory, "prepare"))
    arms = ("plain", "instrumented")
    for pair in range(PAIRS):
        for stage in arms[::-1] if pair % 2 else arms:
            measured = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "tests.benchmarks.family_cost",
                        stage,
                        str(directory),
                    ]
                )
            )
            assert measured.keys() == cells.keys()
            for key, item in measured.items():
                block = item.pop("block")
                cell = cells[key]
                assert item == {k: v for k, v in cell.items() if k not in arms}
                previous = cell.get("plain")
                if previous:
                    assert block["answer_sha256"] == previous[0]["answer_sha256"]
                cell.setdefault(stage, []).append(block)
    assert source == identity()
    return {
        **source,
        "seed": SEED,
        "pairs": PAIRS,
        "warmups_per_cell": sr.WARMUP,
        "measured_calls": PAIRS * 2 * len(cells) * 16 * PASSES,
        "warmup_calls": PAIRS * 2 * len(cells) * sr.WARMUP,
        "calibration_pairs": 10001,
        "embedder": "FakeEmbedder(16)",
        "passes": PASSES,
        "top_k": 8,
        "clock": sr.NOW.isoformat(),
        "cells": cells,
        **decision(cells),
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    if len(sys.argv) == 3 and sys.argv[1] in ("plain", "instrumented"):
        print(json.dumps(asyncio.run(worker(Path(sys.argv[2]), sys.argv[1]))))
    elif len(sys.argv) == 1:
        with TemporaryDirectory() as tmp:
            print(json.dumps(screen(Path(tmp)), separators=(",", ":")))
    else:
        raise SystemExit(__doc__)
