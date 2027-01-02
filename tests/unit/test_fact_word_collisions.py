"""Synthetic plumbing and strict two-axis thresholds without elapsed time measurements."""

import itertools
import sys

import pytest

from tests.benchmarks import fact_word_collisions as fc


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process RSS")
@pytest.mark.asyncio
async def test_unmeasured_workers():
    data = await fc.worker([(0, 3), (2, 6)], itertools.count().__next__)
    assert len(data["answers"]) == 6
    assert list(data["ns"].values()) == [[1] * 24] * 6


def receipt(cpu, original, increment):
    cells = {f"{n}/{s}/{k}" for n, s in fc.CASES for k in ("stem", "mixed", "exact")}

    def samples(t):
        return {"ns": {c: [t if c == "0/128/stem" else original] * 24 for c in cells}}

    blocks = [
        {"seed": s, "order": o, "A": samples(original), "C": samples(original + increment)}
        for s, o in fc.SCHEDULE
    ]
    return {
        "cpu": cpu,
        "blocks": blocks,
        "score": fc.score(blocks),
        "trees": fc.TREES,
        "code": {},
        "versions": [],
        "answers": dict.fromkeys(cells),
    }


def test_requires_both_strict_limits_on_both_cpus():
    bad = receipt(4, 800000, 100001)
    for good in (receipt(9, 800000, 100000), receipt(9, 1100000, 110000)):
        assert fc.combine([bad, good])["passed"]
    assert fc.combine([bad, receipt(9, 800000, 100001)])["veto"] == [
        "0/128/stem/mean",
        "0/128/stem/p95",
    ]
