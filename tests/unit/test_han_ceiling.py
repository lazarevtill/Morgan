"""Synthetic controls for the development-only Han feasibility bound."""

import pytest

from tests.benchmarks import han_ceiling as hc

TEXT = "".join(chr(0x4E00 + i) for i in range(34))


def _row(group, body, *questions):
    return {"component": group, "body": body, "questions": questions}


async def test_distinct_pair_boundaries_and_lexical_veto():
    queries = [f" {TEXT[: n + 1]}？ " for n in (7, 8, 32, 33)]
    queries.extend([TEXT, TEXT + "a?", TEXT[:8] + TEXT[7] * 5 + "?", "甲乙" * 16 + "?"])
    result = await hc.ceiling([_row(0, TEXT[:9], *queries)])
    assert result["questions"] == 8
    assert result["lexical_empty"] == 7
    assert result["excluded_first_reason"] == {
        "no_question_mark": 1,
        "no_han_run": 1,
        "too_few": 2,
        "too_many": 1,
        "lexical_hit": 1,
    }
    assert result["triggered"] == 2
    assert result["possible_gains"] == 1


async def test_round_up_and_remove_whole_component():
    rows = [_row(0, TEXT[:5], TEXT[:9] + "?", TEXT[:10] + "?"), _row(0, TEXT)]
    result = await hc.ceiling(rows)
    assert result["triggered"] == 2
    assert result["possible_gains"] == 1
    assert result["additional_returns"] == 0
    rows.extend([_row(1, TEXT[:6]), _row(2, TEXT[:6])])
    result = await hc.ceiling(rows)
    assert result["additional_returns"] == 2
    assert result["both"] == 1


def test_rejection_boundaries():
    assert not hc.failures(175, 69)
    assert len(hc.failures(174, 70)) == 2


async def test_manifest_checked_before_lexical_search(monkeypatch):
    def load(directory, stage):
        assert stage == "dev"
        return [], {"assignment_sha256": hc.ASSIGNMENT}

    monkeypatch.setattr(hc.han_panels, "load", load)
    with pytest.raises(ValueError, match="manifest"):
        await hc.main(None)
