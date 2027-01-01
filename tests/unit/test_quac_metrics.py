"""Synthetic calibration checks, including a brute-force reference."""

import json
from fractions import Fraction
from math import isfinite

import pytest

from tests.benchmarks.quac_metrics import METHODS, REJECT_ALL, Row, keep, report, score, summary


def test_return_counts_windows_and_unsupported_positive():
    rows = [
        Row(False, True, True, 1, 91, 1, 1, 1, 1),
        Row(False, False, True, 2, 184, 2, 2, 0.6, 0.8),
        Row(False, False, False, 2, 195, 3, 2, 0.7, 0.3),
        Row(True, False, False, 1, 40, 4, 0.5, 0.2, 0.1),
        Row(True, False, False, 0, 0, 5, 0, 0, 0),
    ]
    raw = summary(rows)
    assert raw["hits1"] == 1 and raw["hits2"] == 2
    assert raw["success"] == 2 / 3 and raw["specificity"] == 1 / 2
    assert raw["returns"] == 4 and raw["false_returns"] == 1
    assert raw["hit_given_return"] == 0.5 and raw["positive_given_return"] == 0.75
    assert raw["windows"] == 6 and raw["words"] == 510
    assert raw["utility"] == 7 / 12
    chosen = report(rows)["turn"]
    assert chosen["threshold"] == -3  # Same utility at -2, choose lower.
    assert chosen["correct_abstentions"] == 2 and chosen["words"] == 470
    assert chosen == summary(rows, "turn", -3)


def test_exact_two_point_bound_and_recovery_tiebreak():
    good = Row(False, False, True, 2, 200, 1, 2, 0.75, 0.75)
    low = Row(False, True, True, 1, 100, 2, 1, 0.25, 0.25)
    negative = Row(True, False, False, 2, 200, 2, 1, 0.25, 0.25)
    no_result = Row(True, False, False, 0, 0, 3, 0, 0, 0)
    # A high cutoff would cost more than the allowed loss at 49 positives.
    assert report([good] * 48 + [low, negative])["idf"]["threshold"] == 0.25
    rows = [good] * 49 + [low, negative]
    assert report(rows)["idf"]["threshold"] == 0.75
    # One lost positive and one fewer false return are now exactly equal in utility.
    tied = report(rows + [no_result] * 49)["idf"]
    assert tied["hits2"] == 50 and tied["threshold"] == 0


def test_no_hits_and_finite_always_abstain():
    empty = Row(False, False, False, 0, 0, 2, 0, 0, 0)
    false = Row(True, False, False, 1, 35, 1, 1, 1, 1)
    out = report([false, empty])
    assert not keep(empty, "turn", -99)
    for method in METHODS:
        stats = out[method]
        assert stats["returns"] == 0 and stats["threshold"] == REJECT_ALL
        assert stats["hit_given_return"] is None and isfinite(stats["threshold"])
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert summary([empty])["specificity"] is None
    assert summary([false])["success"] is None
    assert summary([])["utility"] is None
    with pytest.raises(ValueError):
        report([empty])


def test_sweep_matches_exhaustive_attainable_cutoffs():
    rows = [
        Row(
            i % 5 == 0,
            False,
            i % 5 != 0 and i % 9 != 0 and i % 8 != 0,
            0 if i % 8 == 0 else 2,
            0 if i % 8 == 0 else 150,
            1 + i % 7,
            i % 11,
            (i % 13) / 13,
            (i % 17) / 17,
        )
        for i in range(137)
    ]
    raw = summary(rows)
    p, n = raw["positives"], raw["negatives"]
    best = report(rows)
    for method in METHODS:
        options = []
        for t in {REJECT_ALL, *(score(r, method) for r in rows)}:
            result = summary(rows, method, t)
            recovery = Fraction(result["hits2"], p)
            if Fraction(raw["hits2"], p) - recovery <= Fraction(2, 100):
                utility = (recovery + Fraction(result["correct_abstentions"], n)) / 2
                options.append((utility, recovery, -t))
        assert best[method]["threshold"] == -max(options)[2]
