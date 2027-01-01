"""Synthetic checks for handbook load and reload. No timed trials."""

import itertools
import shutil
import sys

import pytest

from tests.benchmarks import handbook_load as load


def test_median_and_nearest_rank_controls_use_larger_allowance():
    base = [5_000_000] * 24
    good = [6_000_000] * 22 + [8_000_000, 20_000_000]
    assert load.compare(base, good, False)["passed"]
    for i in (0, 22):
        over = good.copy()
        over[i:] = [v + 1 for v in over[i:]]
        assert not load.compare(base, over, False)["passed"]


def test_exact_primary_threshold_and_resampling():
    row = load.compare([100] * 24, [80] * 24, True)
    assert row["passed"] and row["wins"] == 24 and row["ci95"] == [0.2, 0.2]
    assert not load.compare([100] * 24, [81] * 24, True)["passed"]
    assert not load.compare([100] * 24, [50] * 18 + [100] * 6, True)["passed"]


def test_group_boundaries_and_blob_order():
    paths = [f"p{i}.md" for i in range(33)]
    books = {"team": [{"files": paths, "commit": "pin"}]}
    calls = [("rev-parse",)] * 2 + [
        ("ls-tree", "-zl", "pin", "--", *batch) for batch in (paths[:32], paths[32:])
    ]
    calls.extend(("cat-file", "blob", p) for p in paths)
    result = load.counts(calls, books, "B")
    assert result["total"] == 37 and result["blob_order_sha256"] == load.digest(paths)
    with pytest.raises(AssertionError):
        load.counts(calls, books, "A")


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("git"), reason="Linux team and Git")
@pytest.mark.asyncio
async def test_off_panel_snapshot_trace_and_changed_first(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    fixture = load.snapshot(repo, 901, [[1] * 8, [1] * 8])
    assert len(set(fixture["commits"])) == 3
    fixture["panels"] = {"primary": fixture["panels"]["primary"]}
    ticks = iter(itertools.count(1))
    monkeypatch.setattr(load, "monotonic_ns", lambda: next(ticks))
    baseline = await load.worker(str(repo), fixture, False, "A")
    assert next(ticks) == 1
    assert baseline["commands"]["primary"]["startup"]["total"] == 64
    result = await load.worker(str(repo), fixture, True, None)
    assert result["ns"]["primary"] == dict.fromkeys(load.OPS, 1)
    checks = baseline["checks"]["primary"]
    assert result["checks"]["primary"] == dict(checks, unchanged=checks["changed"])
