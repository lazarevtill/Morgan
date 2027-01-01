"""Fixed observations only, with no public questions or labels."""

from math import log2

import pytest

from tests.benchmarks import miracl_score as s


def test_binary_relevance_and_depth():
    r = s.metrics(["b", "a", "c"], {"a", "c"})
    assert r["ndcg8"] == pytest.approx((1 / log2(3) + 0.5) / (1 + 1 / log2(3)))
    assert r["recall8"] == r["all8"] == r["hit8"] == 1
    assert r["hit1"] == 0 and r["mrr8"] == 0.5
    assert s.metrics([], {"a"})["empty"] == 1
    r = s.metrics(range(8), set(range(10)))
    assert r["ndcg8"] == 1 and r["recall8"] == 0.8 and r["all8"] == 0


def test_component_and_receipt_checks(monkeypatch):
    k = "dev_query7"
    doc = f"candidate_{k}_00007"
    row = {"id": k, "component": k, "positive": [doc], "exposed": True, "rank": [], "reverse": []}
    split = s.partition([k])
    new = {"revision": s.HEADS[1], "split": split, "assignment": "a" * 64, "rows": [row]}
    old = {**new, "revision": s.HEADS[0], "rows": [{**row, "native": [], "nfc": []}]}
    _, counts = s.align(old, new, split)
    assert counts["eligible"]["queries"] == 1 and counts["mixed_components"] == 0
    plan = {"assignment": old["assignment"], split: counts}
    with pytest.raises(s.Invalid, match="unexpected screen"):
        s.score(old, new, split, plan)
    monkeypatch.setattr(s, "SCREEN", s.digest(plan))
    assert s.score(old, new, split, plan)["decision"] == "defer"
    # Matching arms alone cannot catch identical dropped questions or changed labels.
    for field, wrong in (("queries", 2), ("digest", "b" * 64)):
        other = {**plan, split: {**counts, field: wrong}}
        monkeypatch.setattr(s, "SCREEN", s.digest(other))
        with pytest.raises(s.Invalid, match="plan counts or digest"):
            s.score(old, new, split, other)
    for bad in (
        {"exposed": False},
        {"component": "x"},
        {"positive": []},
        {"rank": [doc, doc]},
        {"reverse": ["candidate_dev_query8_00000"]},
        {"native": [doc]},
    ):
        with pytest.raises(s.Invalid):
            s.align(old, {**new, "rows": [{**row, **bad}]}, split)
    with pytest.raises(s.Invalid):
        s.align(old, {**new, "rows": [row, row]}, split)


def test_reversed_ties_can_change_membership_only_at_full_depth():
    k = "dev_query7"
    ids = [f"candidate_{k}_{i:05d}" for i in range(9)]
    row = {"id": k, "exposed": True, "positive": [], "rank": ids[:7], "reverse": ids[1:8]}
    report = {"revision": s.HEADS[1], "split": "dev", "assignment": "a" * 64, "rows": [row]}
    with pytest.raises(s.Invalid, match="tie control membership"):
        s.index(report, s.HEADS[1], "dev")
    row["reverse"] = row["rank"][::-1]
    assert s.index(report, s.HEADS[1], "dev")[k] == row
    row.update(rank=ids[:8], reverse=ids[1:])
    assert s.index(report, s.HEADS[1], "dev")[k] == row


def test_paired_hit_transitions_and_resampling():
    x = {
        "id": "q",
        "component": "q",
        "rank": ["a"],
        "positive": ["a"],
        "reverse": ["b"],
        "nfc": [],
        "native": [],
    }
    y = {"rank": ["b"], "reverse": ["a"]}
    out = s.population([(x, y)])
    assert out["lost_hit1"] == out["lost_hit8"] == ["q"]
    assert out["reverse_delta"] == 1 and out["delta"] == -1 and out["ci95"] == [-1, -1]
    assert s.interval({"a": [1, 1, 1], "b": [-1]}) == [-1, 1]
    assert s.interval({str(i): [i] * i for i in range(1, 11)}) == [101 / 20, 240 / 29]


def test_strict_margins_and_confirmation_only_gain():
    p = {"delta": 0.05, "ci95": [0.01, 0.08], "reverse_delta": 0, "nfc_delta": 0}
    panels = {
        name: {"all": {**p, "delta": 0.01}, "exposed": p} for name in ("conditional", "utility")
    }
    assert s.decide("dev", panels, True)["decision"] == "noninferior"
    assert s.decide("holdout", panels, True)["decision"] == "gain"
    assert not s.decide("dev", panels, False)["passed"]
    for measure in panels:
        for group, margin in (("all", -0.005), ("exposed", -0.020)):
            original = panels[measure][group]
            panels[measure][group] = {**p, "ci95": [margin, 0]}
            assert not s.decide("dev", panels, True)["passed"]
            for veto in (
                {"delta": 0.009},
                {"reverse_delta": -0.01},
                {"nfc_delta": -0.01},
                {"ci95": [0, 0.1]},
            ):
                panels[measure][group] = {**p, **veto}
                assert s.decide("holdout", panels, True)["decision"] == "noninferior"
            panels[measure][group] = original


def test_missing_labels_stay_in_utility_and_controls():
    old = {
        "id": "a",
        "component": "a",
        "rank": [],
        "reverse": [],
        "native": [],
        "nfc": [],
        "positive": [],
        "exposed": True,
    }
    hit = {"rank": ["x"], "reverse": ["x"]}
    pairs = [
        (old, hit),
        ({**old, "id": "b", "positive": ["x"]}, hit),
        ({**old, "id": "c", "component": "c", "exposed": False}, hit),
    ]
    result = s.evaluate(pairs, "holdout")
    assert result["conditional"]["all"]["delta"] == 1
    assert result["utility"]["all"]["delta"] == 1 / 3
    assert result["utility"]["exposed"]["ci95"] == [0.5, 0.5]
    assert result["no_positive"]["all"]["returned"]["candidate"] == 2
    assert result["no_positive"]["exposed"]["empty_counts"]["original"] == 1
    assert result["unexposed_changes"] == ["c"] and not result["passed"]
