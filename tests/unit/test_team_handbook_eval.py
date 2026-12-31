"""The benchmark penalizes misses and reports false returns independently."""

from morgan_brain.eval.team_handbook import Probe, Result, score
from morgan_brain.team_handbook import Chunk, _LexicalIndex


def test_sparse_terms_preserve_ties_and_exact_identifier_counts() -> None:
    texts = ("restart", "unrelated", "restart OPS-142", "restart", "OPS-1420")
    index = _LexicalIndex(tuple(Chunk("guide", "test", "", "", 1, 1, text) for text in texts))
    assert index.rank("restart missing RESTART ops-142") == ([2, 4, 0, 3], [0, 0, 1, 0, 0])
    assert index.rank("missing") == ([], [0, 0, 0, 0, 0])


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
