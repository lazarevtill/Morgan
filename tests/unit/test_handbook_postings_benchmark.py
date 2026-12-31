"""Fixed, clock-free checks of the development fixture and three-arm decision gates."""

import subprocess
import sys
from collections import Counter

import pytest

from tests.benchmarks import handbook_postings as study


def test_balanced_development_order_and_fixture():
    plan = study.schedule(study.DEV)
    assert len(plan) == 12
    orders = Counter(arms for arms, _ in plan)
    assert len(orders) == 6 and set(orders.values()) == {2}
    assert all(sorted(indices) == list(range(64)) for _, indices in plan)
    for name, count in (("big", 64), ("small", 4)):
        files, probes = study.generate(study.DEV, name)
        assert len(files) == count and all(f.count("## ") == 32 for f in files.values())
        assert len(set(probes)) == 64
        assert all(30 <= len(q.split()) <= 60 for q in probes[7::8])
        corpus = "".join(files.values())
        assert sum(q in corpus for q in probes[3::8]) == 4


def test_long_queries_alternate_sparse_and_dense_matches():
    from morgan_brain import team_handbook as h

    files, probes = study.generate(study.DEV, "big")
    source = h.HandbookSource(name="big", checkout=".", commit="a" * 40, files=list(files))
    chunks = tuple(c for name, text in files.items() for c in h._chunks(source, name, text))
    index = h._LexicalIndex(chunks)
    for slot, query in enumerate(probes[7::8]):
        order, exact = index.rank(query)
        assert not any(exact)
        if slot % 2:
            assert len(order) == len(chunks)
        else:
            suffixes = query.split()[5:]
            assert len(set(suffixes)) == 25 + slot * 4
            assert all(10000 <= int(s) < 10000 + len(chunks) for s in suffixes)
            assert 0 < len(order) < len(chunks) // 4


def rounds(b=800, c=720):
    def row(t):
        return {
            "times_ns": {
                "big": [t] * 64,
                "small": [100] * 64,
                "startup": 200,
                "cold": 400,
                "one_shot": 100,
            },
            "rss_kib": dict.fromkeys((*study.STAGES, "final"), 102400),
        }

    return [{"A": row(900), "B": row(b), "C": row(c)} for _ in range(12)]


def test_inclusive_twenty_and_ten_percent_and_no_switch():
    exact = study.score(rounds())
    assert exact["selected"] == "C" and exact["passed"]
    assert not study.score(rounds(c=721))["passed"]
    fallback = rounds(b=720, c=650)
    assert study.score(fallback)["selected"] == "B"
    assert not study.score(fallback, locked="C")["passed"]
    assert study.score(rounds(b=720, c=648), locked="B")["selected"] == "B"


def test_eight_mib_and_single_worker_limits():
    data = rounds()
    for row in data:
        row["C"]["rss_kib"].update(reload=110592, final=110593)
    assert study.score(data)["passed"]
    for row in data:
        row["C"]["rss_kib"]["reload"] += 1
    assert not study.score(data)["guards"]["C"]["rss_reload"]
    data[0]["B"]["rss_kib"]["final"] = 192 * 1024 + 1
    assert not study.score(data)["rss_cap"]


def test_common_regression_can_veto_fast_blocks():
    data = rounds(c=500)
    for row in data:
        row["C"]["times_ns"]["big"][1::8] = [991] * 8
    result = study.score(data)
    assert result["comparisons"]["C_vs_A"]["passed"]
    assert not result["guards"]["C"]["common"] and not result["passed"]


def test_development_inputs_and_raw_results_are_required():
    prior = {
        "identity": {"heads": ["A", "B", "C"]},
        "seed": study.DEV,
        "manifest": {"commit": "fixture"},
        "rounds": rounds(),
        "score": study.score(rounds()),
    }
    prior["receipt_sha256"] = study.digest(prior)
    assert study.require_pass(prior, prior["identity"], prior["manifest"]) == "C"
    with pytest.raises(AssertionError):
        study.require_pass(prior, prior["identity"], {"commit": "changed"})
    prior.pop("receipt_sha256")
    prior["rounds"] = rounds(c=840)
    prior["receipt_sha256"] = study.digest(prior)
    with pytest.raises(AssertionError):
        study.require_pass(prior, prior["identity"], prior["manifest"])


def test_refuses_disabled_assertions():
    result = subprocess.run(
        [sys.executable, "-O", str(study.SCRIPT)], capture_output=True, text=True
    )
    assert result.returncode and "Assertions are required" in result.stderr
