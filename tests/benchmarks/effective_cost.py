"""Development only. Run on one pinned CPU with the trusted fixture's tests/benchmarks path."""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import random
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

from morgan_brain.memory.revisions import RevisionResolver, _effective_us, instant
from morgan_brain.memory.store.episodic import EpisodicStore
from tests.benchmarks import scoped_recall as sr

FIXTURE = "8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6"
FAMILY_SHA = "e0386bf40560a26b533dbbb3f68376573eebad4af263475ce27676f084e34013"
ORACLE_SHA = "17dd96ec29f293dda399a945a39586c3e566fb74ef8558923f45e2670ea8b174"
ORDER = ("ADBI", "DBIA", "BIAD", "IADB", "IBDA", "AIBD", "DAIB", "BDAI")
SIZES = (64, 512, 4096)
MODES = ("keyword", "hybrid")
SEED = 28411
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
UNIT = timedelta(microseconds=1)


def constants(value):
    if value is None:
        return None
    return (instant(datetime.fromisoformat(value)) - EPOCH) // UNIT


def integer(value):
    if value is None:
        return None
    delta = instant(datetime.fromisoformat(value)) - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


CLOCKS = {"A": _effective_us, "D": _effective_us, "B": constants, "I": integer}


class ClockConnection(sqlite3.Connection):
    """Vary only the callback installed by RevisionResolver."""

    def __init__(self, *args, arm, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm = arm
        self.installed = None
        self.registrations = None  # enabled in the untimed probe only

    def create_function(self, name, narg, func, *, deterministic=False):
        if name != "morgan_effective_us":
            return super().create_function(name, narg, func, deterministic=deterministic)
        assert func is _effective_us and narg == 1 and deterministic
        if self.arm == "D" and self.installed is not None:
            return
        target = CLOCKS[self.arm]
        super().create_function(name, narg, target, deterministic=deterministic)
        self.installed = target
        if self.registrations is not None:
            self.registrations += 1


def probe(arm, *, uncached):
    """Isolate repreparation of one unrelated statement across resolver constructions."""
    options = {"cached_statements": 0} if uncached else {}
    with closing(ClockConnection(":memory:", arm=arm, **options)) as conn:
        conn.row_factory = sqlite3.Row
        episodes = EpisodicStore(conn)
        conn.registrations = 0
        prepares = 0

        def authorize(action, *_):
            nonlocal prepares
            if action == sqlite3.SQLITE_SELECT:
                prepares += 1
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorize)

        def repeat(count):
            start = conn.registrations, prepares
            for i in range(count):
                RevisionResolver(episodes, conn=conn, at=sr.NOW)
                assert [r[0] for r in conn.execute("SELECT ?", (i,))] == [i]
            return {
                "resolvers": count,
                "registrations": conn.registrations - start[0],
                "select_prepares": prepares - start[1],
            }

        warmup = repeat(sr.WARMUP)
        measured = repeat(32)
        assert conn.installed is CLOCKS[arm]
        assert conn.registrations == (1 if arm == "D" else sr.WARMUP + 32)
        return {"warmup": warmup, "warmed": measured}


def load_fixture(directory):
    path = directory / "family_cost.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FAMILY_SHA:
        raise ValueError("Unexpected family_cost.py revision")
    spec = importlib.util.spec_from_file_location("clock_fixture", path)
    assert spec and spec.loader
    family = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(family)
    assert family.sr is sr and family.SIZES == SIZES and family.MODES == MODES
    family.SEED, family.PASSES = SEED, 2
    return family


def identity(family):
    root = Path.cwd() / "tests/benchmarks"
    assert Path(__file__).resolve() == root / "effective_cost.py"
    assert Path(sr.__file__).resolve() == root / "scoped_recall.py"
    source = family.identity()
    assert source["runner_sha256"] == FAMILY_SHA and source["scoped_recall_sha256"] == ORACLE_SHA
    return {
        **source,
        "fixture_revision": FIXTURE,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


async def worker(family, directory, arm):
    made = []

    def factory(*args, **kwargs):
        conn = ClockConnection(*args, arm=arm, **kwargs)
        made.append(conn)
        return conn

    # Preserve open_db's initialization and the default sqlite3 statement cache.
    with patch.object(sqlite3, "connect", partial(sqlite3.connect, factory=factory)):
        result = await family.worker(directory, "plain")
    assert len(made) == len(SIZES) and all(c.installed is CLOCKS[arm] for c in made)
    return result


def miss_indices(family, inputs):
    misses = {}
    for n in SIZES:
        rows = family.corpus(n)
        for mode in MODES:
            key = f"{n}_{mode}"
            queries = family.questions(rows, mode)
            assert len(queries) == 16 and sr.digest(queries) == inputs[key]["queries_sha256"]
            labels = {f"absent{SEED}x0", f"missing{SEED}x0"}
            positions = [i for i, q in enumerate(queries) if q["text"] in labels]
            assert len(positions) == 2
            misses[key] = positions + [i + 16 for i in positions]
    return misses


def compare(cells, misses, arm, base, primary, threshold):
    failed, paired, summary = [], [], {}
    for key, blocks in cells.items():
        a, b = blocks[base], blocks[arm]
        savings = [1 - Fraction(sum(y), sum(x)) for x, y in zip(a, b, strict=True)]
        is_primary = int(key.split("_")[0]) in primary
        if is_primary:
            paired.append(savings)
            if median(savings) <= 0:
                failed.append(key + "_saving")
        summary[key] = {"saving": float(median(savings)), "primary": is_primary}
        for subset in ("all", "misses"):
            x, y = a, b
            if subset == "misses":
                x, y = (
                    [[block[i] for i in misses[key]] for block in arm_blocks]
                    for arm_blocks in (a, b)
                )
            if not sr.median_total_within(x, y):
                failed.append(f"{key}_{subset}_total")
            if not sr.median_p95_within(x, y):
                failed.append(f"{key}_{subset}_p95")
            summary[key][subset] = {
                "total_ratio": median(map(sum, y)) / median(map(sum, x)),
                "p95_ratio": median(sr.percentile(v, 0.95) for v in y)
                / median(sr.percentile(v, 0.95) for v in x),
            }
    assert len(paired) == 4
    mean = sum(map(median, paired)) / 4
    scores = [sum(row) / 4 for row in zip(*paired, strict=True)]
    wins = sum(v > 0 for v in scores)
    rng = random.Random(301)  # noqa: S311 - paired bootstrap
    draws = sorted(median(rng.choices(scores, k=8)) for _ in range(10000))
    if mean < threshold:
        failed.append("mean")
    if wins < 7:
        failed.append("wins")
    if draws[249] <= 0:
        failed.append("interval")
    return {
        "passed": not failed,
        "failed": failed,
        "mean": float(mean),
        "wins": wins,
        "interval": [float(draws[249]), float(draws[9749])],
        "cells": summary,
    }


def decision(cells, misses):
    assert cells.keys() == misses.keys() == {f"{n}_{m}" for n in SIZES for m in MODES}
    for key, blocks in cells.items():
        assert blocks.keys() == CLOCKS.keys() and len(set(misses[key])) == 4
        assert all(
            len(values) == 8 and all(len(v) == 32 and min(v) > 0 for v in values)
            for values in blocks.values()
        )
    d = compare(cells, misses, "D", "A", (64, 512), Fraction(1, 5))
    i = compare(cells, misses, "I", "A", (512, 4096), Fraction(1, 5))
    b = compare(cells, misses, "I", "B", (512, 4096), Fraction(1, 20))
    return {
        "D_vs_A": d,
        "I_vs_A": i,
        "I_vs_B": b,
        "passed": {"D": d["passed"], "I": i["passed"] and b["passed"]},
    }


def screen(family, source, directory):
    probes = {
        arm: {cache: probe(arm, uncached=cache == "disabled") for cache in ("default", "disabled")}
        for arm in CLOCKS
    }
    inputs = asyncio.run(family.worker(directory, "prepare"))
    misses = miss_indices(family, inputs)
    cells = {key: {arm: [] for arm in CLOCKS} for key in inputs}
    answers = {}
    for order in ORDER:
        for arm in order:
            response = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "tests.benchmarks.effective_cost",
                        str(Path(family.__file__).parent),
                        "--worker",
                        arm,
                        str(directory),
                    ],
                    env={**os.environ, "PYTHONPATH": str(Path.cwd())},
                )
            )
            assert response["source"] == source
            measured = response["measured"]
            assert measured.keys() == inputs.keys()
            for key, item in measured.items():
                block = item.pop("block")
                assert item == inputs[key]
                stamp = block["answer_sha256"]
                assert answers.setdefault(key, stamp) == stamp
                cells[key][arm].append(block["ns"])
    return {
        "source": source,
        "order": ORDER,
        "seed": SEED,
        "warmups": sr.WARMUP,
        "passes": family.PASSES,
        "diagnostic": probes,
        "inputs": inputs,
        "answer_sha256": answers,
        "miss_indices": misses,
        "blocks_ns": cells,
        **decision(cells, misses),
    }


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help=f"tests/benchmarks at {FIXTURE}")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    family = load_fixture(args.fixture.resolve())
    source = identity(family)
    if args.worker:
        arm, tmp = args.worker
        assert arm in CLOCKS
        result = {"source": source, "measured": asyncio.run(worker(family, Path(tmp), arm))}
    else:
        with TemporaryDirectory() as tmp:
            result = screen(family, source, Path(tmp))
    assert source == identity(family)
    return result


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
