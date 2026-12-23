"""Metric behaviour for the public-data benchmark without downloading it."""

import math
from pathlib import Path

import pytest

from morgan_brain.eval.handbook_arguana import load_sample, score_ranks


def test_rank_metrics_keep_misses_in_denominator() -> None:
    score = score_ranks([1, 3, 10, 0])
    assert (score["hit_at_1"], score["hit_at_3"], score["hit_at_10"]) == (1, 2, 3)
    assert score["mrr_at_10"] == pytest.approx((1 + 1 / 3 + 1 / 10) / 4)
    assert score["ndcg_at_10"] == pytest.approx((1 + 0.5 + 1 / math.log2(11)) / 4)


def test_pinned_archive_rejects_other_input(tmp_path: Path) -> None:
    fixture = tmp_path / "not-the-pinned.zip"
    fixture.write_bytes(b"local fixture")
    with pytest.raises(ValueError, match="pinned BEIR"):
        load_sample(fixture)
