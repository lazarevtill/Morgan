"""Exercise the oracle on tiny synthetic data and score fixed observations only."""

import hashlib
import subprocess
import sys
from contextlib import closing

import pytest

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from tests.benchmarks import consolidation_sources as study


@pytest.mark.asyncio
async def test_closed_citations_last_and_recording_order(tmp_path):
    path = tmp_path / "tiny.db"
    clock = [study.NOW]
    with closing(open_db(str(path))) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: clock[0]))
        await study.populate(gate, clock, 137, 128)
    before = hashlib.sha256(path.read_bytes()).digest()
    with closing(open_db(str(path))) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: study.NOW))
        conn.execute("PRAGMA query_only=ON")
        for project, op in study.CELLS.values():
            result = await study.request(gate, project, op)
            study.validate(result, study.expected(137, 128, project), project)
        ids, captured = await study.request(gate, "sparse", "capture")
        indices = [*range(79, 0, -2), *range(127, 107, -2)]
        assert ids == [study.identity(137, "sparse", i) for i in indices]
        assert len(captured.facts) == 12
        assert len({m.recorded_at for m in captured.episodics}) == 50
        for owner, project, ids in (
            ("owner", "empty", []),
            ("other", "dense", [study.identity(137, "dense", 0, "other")]),
        ):
            study.validate(await study.request(gate, project, "capture", owner), ids, project)
    assert before == hashlib.sha256(path.read_bytes()).digest()


def observation(peak, latency):
    return {"bytes": [1, peak, 10**9], "ns": [latency] * 8}


@pytest.mark.parametrize(
    "base,saved,wins,time,large,passed",
    [
        (983040, 196608, 7, 110, True, True),
        (983041, 196608, 8, 110, True, False),
        (980000, 196607, 8, 110, True, False),
        (983040, 196608, 6, 110, True, False),
        (983040, 0, 0, 110, False, True),
        (983040, 196608, 8, 111, False, False),
    ],
)
def test_exact_cell_guards(base, saved, wins, time, large, passed):
    pairs = [
        [observation(base, 100), observation(base - saved if i < wins else base, time)]
        for i in range(8)
    ]
    assert study.score_cell(pairs, large)["passed"] is passed


def test_boolean_is_not_a_measurement():
    pairs = [[observation(1000, 100), observation(800, True)] for _ in range(8)]
    with pytest.raises(AssertionError):
        study.score_cell(pairs, False)


def test_confirmation_requires_independent_rescored_development():
    settings = {"heads": ["a", "b"]}

    def report(cpu, growth):
        def row(peak, rss):
            return {"cells": {k: observation(peak, 100) for k in study.CELLS}, "rss_kib": rss}

        blocks = [[row(1000000, 64000), row(800000, 64000 + growth)] for _ in range(8)]
        data = {
            "settings": settings,
            "cpu": cpu,
            "split": study.DEV,
            "blocks": blocks,
            "inputs": "synthetic",
            "answers": "checked",
            "score": study.score(blocks),
        }
        data["receipt_sha256"] = study.digest(data)
        return data

    first, second = report(4, 8192), report(9, 8192)
    study.require_pass([first, second], settings)
    with pytest.raises(AssertionError):
        study.require_pass([first, first], settings)
    second["blocks"][0][1]["rss_kib"] += 1
    with pytest.raises(AssertionError):
        study.require_pass([first, second], settings)
    second = report(9, 8193)
    assert not second["score"]["passed"]
    second.pop("receipt_sha256")
    second["score"]["passed"] = True
    second["receipt_sha256"] = study.digest(second)
    with pytest.raises(AssertionError):
        study.require_pass([first, second], settings)


def test_requires_assertions():
    result = subprocess.run(
        [sys.executable, "-B", "-O", str(study.SCRIPT)], capture_output=True, text=True
    )
    assert result.returncode and "Assertions required" in result.stderr
