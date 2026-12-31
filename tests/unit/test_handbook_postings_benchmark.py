"""Fixed, clock-free checks of the development fixture and three-arm decision gates."""

import subprocess
import sys
from collections import Counter

import pytest

from tests.benchmarks import handbook_postings as study


def test_balanced_development_order_and_fixture():
    plan = study.schedule(study.DEV)
    # Original d7929ec permutations and query order with D in the third slot.
    assert study.digest(plan) == "ae7ca98afbe525c4492569a93e16bc74251c27c052703be566cf20f2283c1640"
    assert len(plan) == 12
    orders = Counter(arms for arms, _ in plan)
    assert len(orders) == 6 and set(orders.values()) == {2}
    assert all(sorted(indices) == list(range(64)) for _, indices in plan)
    hashes = {}
    queries = {}
    for name, count in (("big", 64), ("small", 4)):
        files, probes = study.generate(study.DEV, name)
        hashes[name] = study.digest(files)
        queries[name] = probes
        assert len(files) == count and all(f.count("## ") == 32 for f in files.values())
        assert len(set(probes)) == 64
        assert all(30 <= len(q.split()) <= 60 for q in probes[7::8])
        corpus = "".join(files.values())
        assert sum(q in corpus for q in probes[3::8]) == 4
    assert hashes == {
        "big": "82261a76bef3506355874a9044a3c8011e724c7acd4912b0a644f4d8452efc19",
        "small": "73cb3623c40cf49ac06ebcb1a5bda16c5c45ac6fd3896c45bf5bbb695e9cb3ba",
    }
    assert (
        study.digest(queries) == "409fe5e3db476e498047386ccfa7dbcc51c3a7019e4f09b9cd6ddb7d2fc3a5c9"
    )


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


def rounds(b=800, d=720):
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

    return [{"A": row(900), "B": row(b), "D": row(d)} for _ in range(12)]


@pytest.mark.parametrize("invalid", [True, 0, -1, 1.5, "1"])
def test_measurements_require_positive_integers(invalid):
    row = rounds()[0]["D"]
    row["times_ns"]["big"][0] = invalid
    with pytest.raises(AssertionError):
        study.metrics(row)


def test_inclusive_twenty_and_ten_percent_and_no_switch():
    exact = study.score(rounds())
    assert exact["selected"] == "D" and exact["passed"]
    assert not study.score(rounds(d=721))["passed"]
    fallback = study.score(rounds(b=720, d=650))
    assert fallback["comparisons"]["B_vs_A"]["passed"]
    assert not fallback["passed"] and fallback["selected"] is None
    assert study.score(rounds(b=720, d=648))["selected"] == "D"


def test_eight_mib_and_single_worker_limits():
    data = rounds()
    for row in data:
        row["D"]["rss_kib"].update(reload=110592, final=110593)
    assert study.score(data)["passed"]
    for row in data:
        row["D"]["rss_kib"]["reload"] += 1
    assert not study.score(data)["guards"]["D"]["rss_reload"]
    data[0]["B"]["rss_kib"]["final"] = 192 * 1024 + 1
    assert not study.score(data)["rss_cap"]


def test_common_regression_can_veto_fast_blocks():
    data = rounds(d=500)
    for row in data:
        row["D"]["times_ns"]["big"][1::8] = [991] * 8
    result = study.score(data)
    assert result["comparisons"]["D_vs_A"]["passed"]
    assert not result["guards"]["D"]["common"] and not result["passed"]


def test_development_inputs_and_raw_results_are_required():
    prior = {
        "identity": {"heads": ["A", "B", "D"]},
        "seed": study.DEV,
        "manifest": {"commit": "fixture"},
        "rounds": rounds(),
        "score": study.score(rounds()),
    }
    prior["receipt_sha256"] = study.digest(prior)
    study.require_pass(prior, prior["identity"], prior["manifest"])
    with pytest.raises(AssertionError):
        study.require_pass(prior, prior["identity"], {"commit": "changed"})
    prior.pop("receipt_sha256")
    prior["rounds"] = rounds(d=840)
    prior["receipt_sha256"] = study.digest(prior)
    with pytest.raises(AssertionError):
        study.require_pass(prior, prior["identity"], prior["manifest"])
    # Even a valid, fully rescored B-only pass must keep confirmation sealed.
    prior.pop("receipt_sha256")
    prior["rounds"] = rounds(b=720, d=650)
    prior["score"] = study.score(prior["rounds"])
    prior["receipt_sha256"] = study.digest(prior)
    with pytest.raises(AssertionError):
        study.require_pass(prior, prior["identity"], prior["manifest"])


def test_refuses_disabled_assertions():
    result = subprocess.run(
        [sys.executable, "-O", str(study.SCRIPT)], capture_output=True, text=True
    )
    assert result.returncode and "Assertions are required" in result.stderr
