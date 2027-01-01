"""Synthetic controls for the subject upper bound."""

import sqlite3
from contextlib import closing

import pytest

from tests.benchmarks import fact_ties as t
from tests.benchmarks import subject_ties as s


def test_complete_phrases_and_all_matches():
    assert s.contains(s.tokens("THE CAFE\u0301"), s.tokens("The Café"))
    assert not s.contains(s.tokens("café"), s.tokens("The Café"))
    assert not s.contains(["token"], [])
    with closing(sqlite3.connect(":memory:")) as db:
        fields = {str(i): ("Blue Hill", "river", "river river") for i in range(9)}
        fields["gold"] = ("River", "runs", "over the distant green mountains")
        s.index(db, fields)
        plain, w1, _, _, phrase = s.controls(
            db, "river", {k: s.tokens(v[0]) for k, v in fields.items()}
        )
        assert plain == w1 == list(map(str, range(8)))
        assert phrase == ["gold", *plain[:7]]


async def test_reconstruction_against_gate_keeps_misses_and_checks_hashes():
    edge = ("a", "located_in", "b")
    facts = {edge: ("The Hill", "located_in", "Paris")}
    queries = [(0, str(i), q, t.digest(edge)) for i, q in enumerate(("the hill", "?!"))]
    _, ref = await t.order(facts, queries, 301)
    _, report = s.order(facts, queries, ref)
    assert report["metrics"]["subject_bound"]["hit8"] == 0.5
    assert report["gold_phrase_exposed"] == 1
    for key in ("observed_sha256", "ranks_sha256"):
        with pytest.raises(AssertionError):
            s.order(facts, queries, {**ref, key: "changed"})


def test_separate_vetoes():
    metrics = {k: {"hit8": 0.9, "ndcg8": 0.75} for k in s.CONTROLS}
    metrics["subject_bound"] = {"hit8": 0.88, "ndcg8": 0.8}
    other = {**metrics, "phrase": {"ndcg8": 0.81}}
    result = s.decision(metrics, [{"metrics": metrics}, {"metrics": other}], [0, 0.1])
    assert result["failed"] == ["order", "interval", "coverage"]
