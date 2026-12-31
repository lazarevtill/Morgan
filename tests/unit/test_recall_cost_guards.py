"""Acceptance guards over fixed observations, without measuring the machine running CI."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.benchmarks import scoped_recall as scope


@pytest.mark.parametrize(
    "base,candidate,tail,expected",
    [
        # Median paired loss is only 9%, but the median block total doubles.
        ([100] * 4 + [1000] * 3, [90, 90, 90, 200, 1090, 1090, 1090], 10, False),
        # Both the secondary median total and primary p95 are at the permitted 10% loss.
        ([40] * 3 + [100] + [1000] * 3, [60, 60, 60, 110, 1090, 1090, 1200], 11, True),
        ([100] * 7, [100] * 7, 12, False),
    ],
)
def test_timing_gate(monkeypatch, tmp_path, base, candidate, tail, expected):
    totals = {"main": iter(base), "candidate": iter(candidate)}

    def worker(args, *, cwd, env):
        if args[-2] == "--prepare":
            return "null"
        result = {"answer_sha256": "same", "ids": [[] for _ in range(32)]}
        primary = [10] * 31 + [200] if cwd == "main" else [tail] * 31 + [1]
        secondary = [1] * 31 + [next(totals[cwd]) - 31]
        return json.dumps(
            {
                "held": dict(result, ns=primary),
                "dev": dict(result, ns=[1] * 31 + [100 if cwd == "main" else 50]),
                "two": dict(result, ns=secondary),
            }
        )

    monkeypatch.setattr(scope, "PANELS", {"held": "held", "dev": "dev", "two": "held"})
    monkeypatch.setattr(scope, "corpus", lambda *_: [])
    monkeypatch.setattr(scope, "revision", str)
    monkeypatch.setattr(scope, "subprocess", SimpleNamespace(check_output=worker))
    assert scope.compare(["main", "candidate"], tmp_path)["timing_gate"] is expected


def test_scifact_refuses_disabled_assertions():
    runner = Path(scope.__file__).with_name("scifact_recall_cost.py")
    result = subprocess.run([sys.executable, "-O", str(runner)], capture_output=True, text=True)
    assert result.returncode != 0 and "Assertions required" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    "candidate_ns,expected", [(799_999, True), (800_000, True), (800_001, False)]
)
def test_scoped_exact_primary_saving(monkeypatch, tmp_path, candidate_ns, expected):
    def worker(args, *, cwd, env):
        if args[-2] == "--prepare":
            return "null"
        result = {"answer_sha256": "same", "ids": [[] for _ in range(32)]}
        ns = 1_000_000 if cwd == "main" else candidate_ns
        return json.dumps({"held": dict(result, ns=[ns] * 32), "dev": dict(result, ns=[ns] * 32)})

    monkeypatch.setattr(scope, "PANELS", {"held": "held", "dev": "dev"})
    monkeypatch.setattr(scope, "corpus", lambda *_: [])
    monkeypatch.setattr(scope, "revision", str)
    monkeypatch.setattr(scope, "subprocess", SimpleNamespace(check_output=worker))
    assert scope.compare(["main", "candidate"], tmp_path)["timing_gate"] is expected


@pytest.fixture
def factorial(monkeypatch):
    monkeypatch.setitem(sys.modules, "scoped_recall", scope)
    monkeypatch.setattr(scope, "PAIRS", 8)
    from tests.benchmarks import recall_factorial

    return recall_factorial


@pytest.mark.parametrize(
    "candidate_ns,expected", [(799_999, True), (800_000, True), (800_001, False)]
)
def test_factorial_exact_primary_saving(factorial, candidate_ns, expected):
    blocks = {arm: [[1_000_000] * 32 for _ in range(8)] for arm in "MAB"}
    blocks["E"] = [[candidate_ns] * 32 for _ in range(8)]
    assert factorial.summarize(blocks, True)["pass"] is expected


@pytest.mark.parametrize(
    "tail_ns,expected", [(1_099_999, True), (1_100_000, True), (1_100_001, False)]
)
def test_factorial_exact_p95_regression(factorial, tail_ns, expected):
    blocks = {arm: [[1_000_000] * 32 for _ in range(8)] for arm in "MAB"}
    # Total still saves over 20%; only p95 is at the boundary.
    blocks["E"] = [[500_000] * 29 + [tail_ns] * 3 for _ in range(8)]
    assert factorial.summarize(blocks, True)["pass"] is expected


@pytest.mark.parametrize(
    "tail_ns,expected", [(1_099_999, True), (1_100_000, True), (1_100_001, False)]
)
def test_scoped_exact_p95_regression(tail_ns, expected):
    base = [[1_000_000] * 32 for _ in range(7)]
    candidate = [[500_000] * 29 + [tail_ns] * 3 for _ in range(7)]
    assert scope.median_p95_within(base, candidate) is expected


@pytest.mark.parametrize(
    "candidate_ns,expected", [(949_999, True), (950_000, True), (950_001, False)]
)
def test_factorial_exact_component_saving(factorial, candidate_ns, expected):
    blocks = {"M": [[1_250_000] * 32 for _ in range(8)]}
    blocks.update({arm: [[1_000_000] * 32 for _ in range(8)] for arm in "AB"})
    blocks["E"] = [[candidate_ns] * 32 for _ in range(8)]
    assert factorial.summarize(blocks, True)["pass"] is expected


def test_factorial_even_pair_median(factorial):
    blocks = {arm: [[1_000_000] * 32 for _ in range(8)] for arm in "MAB"}
    blocks["E"] = [[799_999] * 32 for _ in range(4)] + [[800_001] * 32 for _ in range(4)]
    assert factorial.summarize(blocks, True)["pass"]
