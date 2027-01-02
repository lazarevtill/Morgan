"""Independent arithmetic and off-panel transport with fake instrument callbacks."""

import sys

import pytest

from tests.benchmarks import preview_cost as pc


@pytest.mark.skipif(sys.platform != "linux", reason="Private POSIX team fixtures")
def test_preview_and_exact_replay_without_timing(tmp_path):
    result = pc.panel(tmp_path, pc.SMOKE)
    assert result["cases"] == 14 and result["score"] is None
    assert result["blocks_ns"] == []


def test_strict_bootstrap_and_inclusive_bounds():
    def results(ordinary, measured, second):
        return pc.summarize(
            [{"ordinary": [ordinary], "instrumented": [measured], "second": [n]} for n in second],
            [0],
        )

    assert results(400, 360, [90] * 8)["thresholds_met"]
    assert results(400, 440, [110] * 8)["thresholds_met"]
    assert not results(400, 441, [200] * 8)["thresholds_met"]
    assert not results(400, 359, [200] * 8)["thresholds_met"]
    assert not results(400, 400, [99] * 8)["thresholds_met"]
    at_limit = results(400, 400, [80] * 3 + [120] * 5)
    assert at_limit["ci95"][0] == 0.2 and not at_limit["thresholds_met"]


def test_metrics_use_block_totals_and_reject_missing_cases(monkeypatch):
    modes = []

    def stub(indices, seen, *, instrument):
        modes.append(instrument)
        return (
            [90 if i % 2 else 10 for i in indices],
            [15 if i % 2 else 5 for i in indices] if instrument else [],
            176,
        )

    monkeypatch.setattr(pc, "block", stub)
    blocks = pc.measure((), {}, pc.SMOKE, pc.layout(4))
    assert modes == [False] + [True, False, False, True] * 4
    assert all(b["ordinary"] == b["instrumented"] == [10, 90] * 28 for b in blocks)
    result = pc.score(pc.SMOKE, blocks)
    assert result["overall"]["share"] == 0.2 and not result["passed"]
    assert len(result["by_size"]) == 4
    blocks[-1]["sdk_reads"][-1] -= 1
    with pytest.raises(AssertionError):
        pc.score(pc.SMOKE, blocks)
    blocks[-1]["sdk_reads"][-1] += 1
    blocks[-1]["ordinary"].pop()
    with pytest.raises(AssertionError):
        pc.score(pc.SMOKE, blocks)
