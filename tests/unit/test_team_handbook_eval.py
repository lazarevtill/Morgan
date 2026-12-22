"""The benchmark penalizes misses and reports false returns independently."""

from morgan_brain.eval.team_handbook import Probe, Result, score


def test_scoring_keeps_unanswerable_separate_from_retrieval_quality() -> None:
    rows = [
        Result(Probe("a", "exact", "ID", "right"), ("right",), 2),
        Result(Probe("b", "literal", "named item", "right"), ("wrong", "right"), 4),
        Result(Probe("c", "paraphrase", "unnamed item", "right"), (), 5),
        Result(Probe("d", "unanswerable", "unknown", None), ("wrong",), 1),
        Result(Probe("e", "unanswerable", "unknown", None), (), 3),
    ]
    assert score(rows) == {
        "answerable": 3,
        "unanswerable": 2,
        "hit_at_1": 1,
        "hit_at_3": 2,
        "mrr_at_5": 0.5,
        "false_returns": 1,
        "median_ms": 3,
    }
