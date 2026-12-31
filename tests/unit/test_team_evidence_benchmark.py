"""Fixed numerical guards and synthetic response checks, without timing the test host."""

import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

from tests.benchmarks import team_evidence as study


def blocks(candidate, wins=8):
    control = [[100] * 128 for _ in range(8)]
    changed = [
        [candidate(*study.CELLS[i]) for i in study.order(study.DEV, pair) * 2]
        if pair < wins
        else row
        for pair, row in enumerate(control)
    ]
    return [control, changed]


@pytest.mark.parametrize(
    "small,large,wins,passed",
    [
        (80, 110, 7, True),
        (81, 110, 8, False),
        (80, 110, 6, False),
        (80, 111, 8, False),
    ],
)
def test_inclusive_evidence_thresholds(small, large, wins, passed):
    times = blocks(lambda _, w, *rest: small if w <= 4 else large, wins)
    assert study.score(study.DEV, times)["passed"] is passed


def test_primary_tail_guard_even_when_full_panel_passes():
    times = blocks(lambda sample, w, p, s: 111 if not sample and w == 1 and p else 70)
    result = study.score(study.DEV, times)
    assert result["guards"]["all"] and not result["guards"]["primary"]
    assert not result["passed"]


def test_width_guard_when_overall_tail_and_modes_pass():
    times = blocks(lambda _, w, *rest: 111 if w == 32 else 70)
    for pair, row in enumerate(times[0]):
        for j, index in enumerate(study.order(study.DEV, pair) * 2):
            if study.CELLS[index][1] == 8:
                row[j] = 120
    result = study.score(study.DEV, times)
    assert [key for key, ok in result["guards"].items() if not ok] == ["32"]
    assert not result["passed"]


def test_development_receipt_is_rescored():
    raw = blocks(lambda *args: 80)
    dev = {
        "seed": study.DEV,
        "heads": [],
        "code": {},
        "workload_sha256": study.digest(study.workload(study.DEV)),
        "score": study.score(study.DEV, raw),
        "blocks_ns": raw,
    }
    study.require_pass(dev, [], {})
    dev["blocks_ns"] = blocks(lambda *args: 81)
    with pytest.raises(AssertionError):
        study.require_pass(dev, [], {})


def test_reader_utc_ignores_wall_clock_reversal_after_anchor(monkeypatch):
    anchor = wall = datetime(2026, 1, 1, tzinfo=UTC)

    class WallClock(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is UTC
            return wall

    monkeypatch.setattr(study, "datetime", WallClock)
    monkeypatch.setattr(study, "monotonic_ns", iter([100, 1100, 2199, 3100]).__next__)
    clock = study.reader_clock()
    before = clock.now(UTC)
    wall -= timedelta(seconds=10)
    assert WallClock.now(UTC) < before
    observed = clock.now(UTC).isoformat()
    after = clock.now(UTC)
    assert before == anchor + timedelta(microseconds=1)
    assert clock.fromisoformat(observed) == anchor + timedelta(microseconds=2)
    assert after == anchor + timedelta(microseconds=3)
    study.validate(
        {
            "space": "alpha",
            "records": [],
            "missing_ids": ["x"],
            "namespace": "n",
            "observed_at": observed,
        },
        "alpha",
        {"ids": ["x"], "portable_namespace": True},
        {},
        "n",
        before,
        after,
    )


def test_only_in_window_observation_is_excluded():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    data = {"space": "test", "records": [], "missing_ids": ["x"], "namespace": "test"}
    request = {"ids": ["x"], "portable_namespace": True}
    response = dict(data, observed_at=now.isoformat())
    study.validate(response, "test", request, {}, "test", now, now)
    assert response == data
    for at in (now - timedelta(microseconds=1), now + timedelta(microseconds=1)):
        with pytest.raises(AssertionError):
            study.validate(
                dict(data, observed_at=at.isoformat()), "test", request, {}, "test", now, now
            )


def test_optimized_python_rejected():
    result = subprocess.run(
        [sys.executable, "-O", str(study.SCRIPT)], capture_output=True, text=True
    )
    assert result.returncode != 0 and "Assertions are required" in result.stderr


def test_reject_boolean_observation():
    times = blocks(lambda *_: 80)
    times[0][0][0] = True
    with pytest.raises(AssertionError):
        study.score(study.DEV, times)
