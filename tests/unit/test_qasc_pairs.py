"""Clock-free synthetic checks of the QASC split and scoring protocol."""

import pytest

from tests.benchmarks import qasc_pairs as study


def test_both_hashes_are_required_before_parsing(tmp_path, monkeypatch):
    for split in study.INPUTS:
        (tmp_path / f"{split}.jsonl").write_text("invalid", encoding="utf-8")
    monkeypatch.setitem(study.INPUTS, "train", (1, study.digest("invalid")))
    with pytest.raises(ValueError, match="validation projection digest"):
        study.load(tmp_path)


def test_screened_bridge_links_both_splits_before_filtering():
    rows = [
        study.Row("a", "What?", "left", "Straße"),
        study.Row("b", "WＨAT?", "other", "blue"),
        study.Row("c", "password", "STRASSE", "cross   pool"),
        study.Row("d", "why?", " ", "unknown"),
        study.Row("e", "next", "same", "Same"),
    ]
    valid = [study.Row("v", "when?", "CROSS pool", "right")]
    _, _, report = study.prepare(rows, valid)
    assert report["original_component_size_histogram"] == {"1": 2, "4": 1}
    assert report["train"]["excluded"] == {
        "validation_component": 2,
        "lexical_screen": 1,
        "empty": 1,
        "duplicate_gold": 1,
    }
    assert report["confirmation"]["inventory_sources"] == 2
    assert not report["passed"]


def test_pools_are_distinct_and_stable_with_train_reordered():
    train = [study.Row(str(i), f"question{i}", f"left{i}", f"right{i}") for i in range(10)]
    valid = [study.Row("v", "held out", "ONE", "two"), study.Row("w", "also held", "one", "three")]
    config = {"sample": 2, "size": 6, "minimum": 1}
    first, second, report = study.prepare(train, valid, **config)
    assert report["passed"]
    assert study.prepare(train[::-1], valid, **config)[2] == report
    assert second.notes[study.digest("one")] == "ONE"
    assert first.notes.keys().isdisjoint(second.notes)
    for pool in first, second:
        assert all(set(row.gold) <= pool.notes.keys() for row in pool.questions)
        assert list(pool.notes) == sorted(pool.notes, key=lambda k: study.digest("notes:" + k))
    assert "held out" not in study.compact(report)
    assert not study.prepare(train, valid, sample=2, size=3, minimum=1)[2]["passed"]
