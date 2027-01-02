"""Handmade rankings and relevance judgments only."""

import gzip
import math
from collections import Counter

import pytest

from tests.benchmarks import shallow_fusion as bench


def archive(path, text):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)


def test_groups_transitive_and_missing_counted(tmp_path):
    (tmp_path / "topics.tsv").write_text(
        "2\tCAFÉ\n10\t cafe\u0301 \n4\tx\n5\ty\n", encoding="utf-8"
    )
    (tmp_path / "labels.tsv").write_text("2 0 b 1\n10 0 a 1\n4 0 b 1\n4 0 b 1\n5 0 c 1\n5 0 b 0\n")
    labels, groups, duplicates = bench.judgments(tmp_path)
    assert groups == [["10", "2", "4"], ["5"]] and duplicates == 1
    for source in bench.SOURCES:
        archive(tmp_path / f"{source}.gz", "2 Q0 b 1 -1 X\n2 Q0 u 2 3 X\n5 Q0 b 1 4 X\n")
    with pytest.raises(ValueError, match="coverage"):
        bench.language(tmp_path)
    result, blocks = bench.replay(tmp_path, labels, groups, duplicates)
    assert result["lists"]["bm25"]["missing"] == 2
    assert result["lists"]["mdpr"]["nonempty_below_8"] == 2
    assert result["arms"]["rrf60"]["ndcg"] == pytest.approx(0.25 / math.log2(3))
    assert result["arms"]["condensed10"]["ndcg"] == 0.25
    assert result["arms"]["rrf10"]["unjudged"] == 1
    assert result["arms"]["rrf10"]["zero"] == 1
    assert result["paired"]["ties"] == 4
    assert [b[0] for b in blocks] == [3, 1]


@pytest.mark.parametrize("row", ["x 0 a 1", "1 0 a 0", "1 0 a 3", "1 0 a"])
def test_bad_judgment(tmp_path, row):
    (tmp_path / "topics.tsv").write_text("1\ttopic\n")
    (tmp_path / "labels.tsv").write_text("1 0 a 1\n" + row + "\n")
    with pytest.raises(ValueError):
        bench.judgments(tmp_path)


@pytest.mark.parametrize(
    "row", ["1 Q0 b 1 nan X", "1 Q0 b 2 inf X", "X Q0 b 1 2 X", "1 Q0 b 1 2", "1 Q0 a 2 1 X"]
)
def test_bad_run(tmp_path, row):
    path = tmp_path / "run.gz"
    archive(path, "1 Q0 a 1 4 X\n" + row + "\n")
    with pytest.raises(ValueError):
        bench.prefixes(path, ["1"], {"1"}, Counter())


def test_file_order_and_flat_score_ties(tmp_path):
    path = tmp_path / "run.gz"
    archive(path, "1 Q0 x 4 1 X\n1 Q0 z 3 2 X\n1 Q0 a 2 2.0 X\n")
    dense = bench.prefixes(path, ["1"], {"1"}, Counter())["1"]
    assert dense == [("z", 2), ("a", 2), ("x", 1)]
    result, _ = bench.arms(dense, [("q", 8), ("a", 8)], [])
    assert result["score_sum"] == ["z", "a", "x", "q"]
    assert result["alternate"] == ["z", "q", "a", "x"]
    assert result["rrf60"] == ["a", "z", "q", "x"]
    assert result["keyword60"] == ["a", "q", "z", "x"]
    assert bench.arms([], [], [])[0]["alternate"] == []


def test_sixteenth_agreement_reverses_and_depth_stays_fixed():
    def source(prefix):
        return [(prefix + str(i), 100 - i) for i in range(15)] + [("same", 3), ("deep", 0)]

    lists, unions = bench.arms(source("d"), source("b"), [])
    assert lists["rrf60"][0] == "same"
    assert lists["rrf10"][0] == "d0"
    assert unions["union64"] - unions["union16"] == {"deep"}


def test_draw_reweights_components_and_reselects_strongest():
    # Components have unequal sizes and different best baselines.
    blocks = [[1, 1, 0, 0.75], [3, 0, 3, 2.25]]

    class OnceEach:
        def __init__(self):
            self.indices = iter([0, 1])

        def randrange(self, n):
            assert n == 2
            return next(self.indices)

    assert bench.draw(blocks, OnceEach()) == [0.25, 0.75, 0.75]
    assert bench.interval([blocks]) == [-0.25, 0]
    assert bench.gap([[1, 0, 0.75], [0, 1, 0.75]]) == 0.25


def test_failures_even_with_large_pooled_gain():
    def report(candidate):
        return {
            "arms": {
                name: {"ndcg": candidate if name == "rrf10" else 0.4} for name in bench.MATCHED
            },
            "delta": {"keyword": 0.1, "condensed": 0.1, "hit8": 0, "recall": 0},
        }

    first, second = report(0.6), report(0.4)
    second["delta"].update(recall=-0.011, keyword=-0.001)
    result = bench.decision({"fi": first, "ja": second}, [0, 0.1])
    assert not result["passed"]
    assert set(result["failed"]) == {"ja_margin", "ja_recall", "ja_keyword", "lower_bound"}


def test_pin_mismatch(tmp_path):
    tmp_path.joinpath("xx").mkdir()
    tmp_path.joinpath("xx", "topics.tsv").write_bytes(b"x")
    with pytest.raises(ValueError, match="pin"):
        bench.verify(tmp_path, {"xx": {"topics": [1, "wrong"]}})


@pytest.mark.parametrize(
    ("topics", "labels"),
    [("a\tone\na\ttwo\n", "a 0 p 1\n"), ("a\tone\n", ""), ("a\tone\n", "a 0 p 0\n")],
)
def test_repeated_or_uncovered_topic(tmp_path, topics, labels):
    (tmp_path / "topics.tsv").write_text(topics)
    (tmp_path / "labels.tsv").write_text(labels)
    with pytest.raises(ValueError):
        bench.judgments(tmp_path)


def test_reject_duplicate_below_replay_prefix(tmp_path):
    path = tmp_path / "run.gz"
    archive(path, "".join(f"1 Q0 d{i} {i} {-i} X\n" for i in range(65)) + "1 Q0 d64 66 -66 X\n")
    with pytest.raises(ValueError, match="Duplicate ranked"):
        bench.prefixes(path, ["1"], {"1"}, Counter())
