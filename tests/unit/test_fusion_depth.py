"""Handmade rankings for depth controls. No archive data needed."""

import gzip

from tests.benchmarks import fusion_depth as depth
from tests.benchmarks import shallow_fusion as base


def overlapping_lists():
    # d0 gains a second vote but was already returned. b15 rises into the eight.
    # b14 gains a vote at rank 64 but stays below the eight.
    fresh = [f"x{i}" for i in range(8)]
    d = [f"d{i}" for i in range(16)] + ["b15", *fresh] + [f"f{i}" for i in range(38)] + ["b14"]
    b = [f"b{i}" for i in range(16)] + fresh + ["d0"]
    return [(doc, -i) for i, doc in enumerate(d)], [(doc, -i) for i, doc in enumerate(b)]


def test_restrict_after_fusion_before_truncation_and_count_votes():
    d, b = overlapping_lists()
    lists, unions = depth.arms(d, b, [])
    old = ["d0", "b0", "d1", "b1", "d2", "b2", "d3", "b3"]
    assert lists["rrf16"] == old
    assert lists["keyword16"][:2] == ["b0", "d0"]
    assert lists["rrf64"] == ["d0", "b15", "x0", "x1", "x2", "x3", "x4", "x5"]
    assert lists["restricted64"] == ["d0", "b15", "b14", *old[1:6]]
    labels = {"d0": 1, "d1": 1, "b15": 1, "x0": 1, "x1": 0}
    assert depth.changes(lists, unions["union16"], d, b, labels) == {
        "promoted": 7,
        "displaced": 7,
        "promoted_positive": 2,
        "displaced_positive": 1,
        "promoted_unjudged": 4,
        "entrants_outside_short_union": 6,
        "positive_entrants": 1,
        "second_votes_short_union": 3,
        "second_votes_top8": 2,
        "second_votes_promoted": 1,
        "second_votes_promoted_positive": 1,
    }


def test_score_sum_rescales_each_prefix():
    scores = [20] + [10] * 15 + [0] * 16 + [-80] * 32
    d = [(f"d{i}", v) for i, v in enumerate(scores)]
    b = [(f"b{i}", v) for i, v in enumerate([10, 6, 2, 0])]
    lists, _ = depth.arms(d, b, [])
    assert lists["score_sum16"][:4] == ["d0", "b0", "b1", "b2"]
    assert lists["score_sum32"][:4] == ["d0", "b0", "b1", "d1"]
    assert lists["score_sum64"][:4] == ["d0", "b0", "d1", "d2"]


def test_missing_runs_and_overlapping_arms_match_original(tmp_path):
    d, b = overlapping_lists()
    for name, items in zip(base.SOURCES, (d, b, []), strict=True):
        with gzip.open(tmp_path / f"{name}.gz", "wt") as stream:
            for i, (doc, score) in enumerate(items):
                stream.write(f"q Q0 {doc} {i + 1} {score} test\n")
    judged = {doc: int(doc == "x0") for doc, _ in d + b}
    labels = {"q": judged, "absent": {"gold": 1}}
    args = tmp_path, labels, [["absent"], ["q"]], 0
    report, blocks = depth.replay(*args)
    original, _ = base.replay(*args)
    assert report["length_histograms"][32] == {
        "bm25": {0: 1, 25: 1},
        "mdpr": {0: 1, 32: 1},
        "union": {0: 1, 47: 1},
    }
    assert report["common_judged"]["topics"] == 1
    assert report["arms"]["union16"]["positive"] == 0
    assert report["arms"]["union64"]["positive"] == 1
    assert [block[0] for block in blocks] == [1, 1]
    assert len(blocks[0]) == 1 + len(depth.MATCHED)
    for current, previous in {
        "rrf16": "rrf60",
        "rrf64": "deep60",
        "keyword16": "keyword60",
        "score_sum16": "score_sum",
        "alternate": "alternate",
        "condensed16": "condensed60",
    }.items():
        assert report["rankings_sha256"][current] == original["rankings_sha256"][previous]
        assert report["arms"][current] == original["arms"][previous]


def test_intermediate_depth_counts_but_restricted_and_hybrid_are_references():
    arms = {name: {"ndcg": 0.4} for name in depth.MATCHED}
    arms.update(
        hybrid={"ndcg": 1}, restricted64={"ndcg": 1}, rrf64={"ndcg": 0.55}, rrf32={"ndcg": 0.51}
    )
    report = {"arms": arms, "delta": {"keyword": 0, "condensed": 0, "hit8": 0, "recall": 0}}
    result = base.decision({"id": report}, [0.01, 0.08], depth.MATCHED)
    assert result["passed"] and result["strongest"] == "rrf32"
    arms["score_sum64"]["ndcg"] = 0.56
    result = base.decision({"id": report}, [-0.1, 0.02], depth.MATCHED)
    assert result["strongest"] == "score_sum64"
    assert set(result["failed"]) == {"id_margin", "two_points", "lower_bound"}
