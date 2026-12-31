"""Synthetic controls for the offline SciFact packing experiment."""

import sqlite3
from contextlib import closing

import pytest

from morgan_brain.memory.store.db import open_db
from tests.benchmarks import rationale_budget as study


def test_archive_hash_is_checked_before_parsing(tmp_path):
    path = tmp_path / "invalid.tar.gz"
    path.write_bytes(b"invalid fixture")
    with pytest.raises(ValueError, match="pinned SciFact"):
        study.inputs(path, holdout=False)


def test_pack_exact_utf8_budget_skip_atomicity_and_provenance():
    key = ("d", 0)
    text = 'µ"\\\n'
    fill = study.BUDGET - len(study.compact([[*key, text]]))
    bodies = {"d": [text + "x" * fill, "another"], "e": ["short"] * 4}
    encoded = {
        (d, i): study.compact([d, i, original])
        for d, body in bodies.items()
        for i, original in enumerate(body)
    }
    chosen, package, oversized, _ = study.pack([key, ("d", 1)], bodies, encoded)
    assert chosen == [key] and len(package) == 2048 and oversized == 1
    whole, _, skipped, _ = study.pack([("d", None), ("e", None)], bodies, encoded)
    assert whole == [("e", i) for i in range(4)] and skipped == 1
    selected, _, _, capped = study.pack(whole, bodies, encoded)
    assert selected == whole[:3] and capped == 1
    encoded[key] = encoded["e", 0]
    with pytest.raises(AssertionError):
        study.pack([key], bodies, encoded)


def test_complete_alternative_required_in_every_document():
    gold = {
        "a": [{"sentences": [0, 1]}, {"sentences": [2, 4]}],
        "b": [{"sentences": [3]}],
    }
    chosen = [("x", 1), ("x", 2), ("b", 3), ("a", 0), ("a", 2)]
    assert study.outcome(gold, chosen, b"[]", 0, 0)[:5] == [0, 1, 2, 2, 3]
    assert study.outcome(gold, [*chosen, ("a", 4)], b"[]", 0, 0)[0] == 1
    assert study.outcome(gold, [("a", 0), ("a", 1)], b"[]", 0, 0)[0] == 0
    assert study.outcome({}, [], b"[]", 0, 0)[0] == 0


def test_group_before_filtering_and_remove_transitive_dev_overlap():
    dev = [{"id": 0, "claim": "Ａ  term", "evidence": {"7": []}, "cited_doc_ids": []}]
    train = [
        {"id": 1, "claim": "independent", "evidence": {}, "cited_doc_ids": [9]},
        {"id": 2, "claim": "third", "evidence": {}, "cited_doc_ids": [5]},
        {"id": 3, "claim": "second", "evidence": {"5": []}, "cited_doc_ids": [7]},
        {"id": 4, "claim": "a term", "evidence": {}, "cited_doc_ids": []},
    ]
    kept, excluded = study.select(dev, train, {"5": []})
    assert kept == [(train[0], 1)]
    assert excluded == {2: ["dev_component"], 3: ["dev_component"], 4: ["dev_component"]}


def test_fusion_keeps_global_ordinal_after_filtering():
    docs = ["a"] + [str(n) for n in range(18)] + ["b"]
    bodies = {d: ["sentence"] for d in docs}
    prefix = [("outside", i) for i in range(100)]
    middle = [("outside", i) for i in range(100, 125)]
    matches = [*prefix, ("b", 0), *middle, ("a", 0)]
    *_, restricted, fused = study.orders(matches, [docs], bodies)
    assert restricted == [("b", 0), ("a", 0)]
    assert fused == restricted[::-1]


def test_equal_fusion_scores_prefer_earlier_global_sentence():
    docs = [str(i) for i in range(1, 13)]
    matches = [("outside", i) for i in range(39)]
    # Both scores equal 5/198, but floating-point addition favors the later sentence.
    matches[27], matches[38] = ("12", 0), ("6", 0)
    *_, fused = study.orders(matches, [docs], {d: ["body"] for d in docs})
    assert fused == [("12", 0), ("6", 0)]


async def test_equal_parent_scores_sort_by_string_id_and_heading_is_not_a_body_hit():
    texts = {"2": "title\norange", "10": "title\norange"}
    bodies = {d: ["orange"] for d in texts}
    with closing(sqlite3.connect(":memory:")) as db, closing(open_db(":memory:")) as conn:
        gate = await study.index(db, conn, texts, bodies)
        sentences, parents = await study.rankings(db, gate, "title", texts)
        assert not sentences and parents[:2] == (["10", "2"], ["10", "2"])
        claim = {
            "id": 1,
            "claim": "orange",
            "evidence": {"2": [{"label": "CONTRADICT", "sentences": [0]}]},
        }
        rows, hashes = await study.evaluate(db, gate, texts, bodies, [(claim, 0)])
        assert len(hashes) == len(study.ARMS) == 14
        assert rows[0]["arms"][0][0] == 0
        assert all(outcome[0] for outcome in rows[0]["arms"][1:])
        assert study.summary(rows)["arms"]["global"]["source_mrr"] == 0.5


def test_both_inclusive_thresholds_and_raw_fusion_tie():
    # One synthetic component makes every draw identical, isolating exact boundary arithmetic.
    rows = []
    for i in range(100):
        arms = [[i < 50, 0, 1] for _ in study.ARMS]
        for name in ("morgan_fusion", "native_fts_fusion"):
            arms[study.ARMS.index(name)] = [i < 55, 0, i < 98]
        rows.append({"component": 1, "arms": arms, "documents": 1})
    result = study.comparison(rows)
    assert result["policy"]["passed"] and not result["specific"]["passed"]
    rows[97]["arms"][-1][2] = 0
    assert not study.comparison(rows)["policy"]["passed"]
