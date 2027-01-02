"""Verify the inclusive shared-support gates with fixed observations, no clock or fixture."""

import pytest

from tests.benchmarks.shared_support import GROUPS, score


@pytest.mark.parametrize(
    "cluster,control,wins,passed",
    [(80, 110, 7, True), (81, 110, 8, False), (80, 111, 8, False), (80, 110, 6, False)],
)
def test_paired_totals_and_control_boundaries(cluster, control, wins, passed):
    labels = [name for name, count in GROUPS.items() for _ in range(count)]
    base = [100] * 240
    candidate = [cluster if name == "cluster" else control for name in labels] * 5
    result = score(labels, [[base] * 8, [candidate] * wins + [base] * (8 - wins)])
    assert result["passed"] is passed


def test_cluster_tail_guard_is_independent_of_all_calls():
    labels = [name for name, count in GROUPS.items() for _ in range(count)]
    # Interleave repeats as the runner does, with just seven slower clustered calls.
    slow = iter([111] * 7 + [70] * 113)
    block = [next(slow) if name == "cluster" else 100 for name in labels * 5]
    result = score(labels, [[[100] * 240] * 8, [block] * 8])
    assert result["guards"]["all_p95"]
    assert not result["guards"]["cluster_p95"]
    assert not result["passed"]


def test_invalid_observation_cannot_pass_as_one_nanosecond():
    labels = [name for name, count in GROUPS.items() for _ in range(count)]
    malformed = [True, *([100] * 239)]
    with pytest.raises(AssertionError):
        score(labels, [[[100] * 240] * 8, [malformed] * 8])
