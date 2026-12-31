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
