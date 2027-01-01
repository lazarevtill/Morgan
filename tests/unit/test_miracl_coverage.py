"""Only synthetic topics and passage IDs enter these published-list checks."""

import gzip

import pytest

from tests.benchmarks.miracl_coverage import availability, groups, judgments, summary


def test_join_uses_exact_question_without_local_ids():
    original = ["a\tпро_тест", "b\tответ"]
    panels = groups(original, [("b", "про_тест")])
    assert panels["shared_exposed"] == {"a"}
    assert panels["extra_unexposed"] == {"b"}
    with pytest.raises(ValueError, match="Ambiguous"):
        groups(original, [("x", "ответ"), ("y", "ответ")])


def test_published_cutoff_is_numeric_stable_and_retains_missing(tmp_path):
    ids = {"a", "b", "c"}
    labels, duplicates = judgments(["a 0 z 1", "a 0 y 1", "a 0 x 0", "a 0 x 0", "b 0 z 1"], ids)
    assert duplicates == 1
    path = tmp_path / "run.gz"
    with gzip.open(path, "wt", encoding="utf-8") as run:
        run.write("a Q0 x 101 2 run\na Q0 z 1 2 run\nb Q0 x 1 2 run\na Q0 y 2 10 run\n")
        for i in range(98):
            run.write(f"a Q0 p{i} 3 3 run\n")
    first = availability(path, labels)
    assert first == {"a": (100, 2, 1), "b": (1, 0, 0), "c": (0, 0, 0)}
    other = {"a": (0, 0, 0), "b": (1, 1, 1), "c": (0, 0, 0)}
    result = summary(ids, labels, {"left": first, "right": other})
    assert result["no_qrels"] == result["no_positive"] == 1
    assert result["paired"]["left_vs_right"] == {"left": 1, "right": 1}
    assert result["runs"]["left"] == {
        "any_positive": 1,
        "macro_fraction": 0.25,
        "judged": 2,
        "positive": 1,
        "explicit_zero": 1,
        "unjudged": 99,
        "missing": 1,
        "short_nonempty": 1,
    }


@pytest.mark.parametrize("row", ["a Q0 x 2 3 run", "b Q0 y 1 2 run", "a Q0 z 4 nan run", "a Q0"])
def test_invalid_original_rows_refused(tmp_path, row):
    path = tmp_path / "run.gz"
    with gzip.open(path, "wt", encoding="utf-8") as run:
        run.write("a Q0 x 1 2 run\n" + row)
    with pytest.raises(ValueError):
        availability(path, {"a": {}})


def test_conflicting_labels_refused():
    with pytest.raises(ValueError, match="Conflicting"):
        judgments(["a 0 d 1", "a 0 d 0"], {"a"})
