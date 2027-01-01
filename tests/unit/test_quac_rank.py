"""Hand-labelled checks of section-local rankings and coverage, with no QuAC inputs."""

import math

import pytest

from morgan_brain import team_handbook as h
from tests.benchmarks.quac_rank import section

EMPTY = ([], 0.0, 0.0, 0.0)


def test_empty_queries_and_isolated_sections():
    with section(["red"]) as first, section(["blue"]) as second, section([]) as empty:
        for rank, query in ((first, "blue"), (second, "red"), (first, '"___?!'), (empty, "red")):
            assert rank(query) == {"morgan": EMPTY, "sqlite": EMPTY}
        assert first("red")["morgan"][0] == second("blue")["sqlite"][0] == [0]


def test_source_order_ties_and_quoted_distinct_terms():
    with section(["or one", "OR two", "Or three"]) as rank:
        results = rank('OR "or" OR!?')
        assert results == rank("or")
        assert results["morgan"] == ([0, 1], pytest.approx(math.log(4 / 3.5)), 1, 1)
        assert results["sqlite"] == ([0, 1], pytest.approx(1e-6), 1, 1)


def test_coverage_uses_only_returned_windows_and_weights_unseen_terms():
    with section(["red common", "blue common", "gold common"]) as rank:
        results = rank("red_BLUE gold common common missing")
    for indices, raw, fraction, weighted in results.values():
        assert indices == [0, 1] and raw > 0
        assert fraction == 3 / 5
        rare, common, unseen = (math.log(4 / df) for df in (1.5, 3.5, 0.5))
        assert weighted == pytest.approx((2 * rare + common) / (3 * rare + common + unseen))


def test_sqlite_accent_match_does_not_override_morgan_word_coverage():
    with section(["café"]) as rank:
        results = rank("CAFE")
    assert results["morgan"] == EMPTY
    hits, raw, fraction, weighted = results["sqlite"]
    assert hits == [0] and raw > 0 and fraction == weighted == 0


def test_raw_score_belongs_to_first_returned_window_after_key_priority():
    with section(["alpha beta", "OPS-17 " + "tail " * 30]) as rank:
        results = rank("OPS-17 alpha beta")
    # The key adds a third distinct Morgan term. The shorter document wins BM25 alone.
    norm = 1.2 * (0.25 + 0.75 * 33 / 17.5)
    raw = 3 * math.log(2) * 2.2 / (1 + norm)
    assert results["morgan"] == ([1, 0], pytest.approx(raw), 1, 1)
    assert results["sqlite"][0] == [0, 1]
    with section(["OPS 17"]) as rank:
        assert rank("OPS-17")["morgan"] == EMPTY


def test_inconsistent_score_reconstruction_stops_the_run(monkeypatch):
    monkeypatch.setattr(h._LexicalIndex, "rank", lambda self, query: ([1, 0], [0, 0]))
    with section(["same", "same"]) as rank, pytest.raises(ValueError, match="BM25"):
        rank("same")
