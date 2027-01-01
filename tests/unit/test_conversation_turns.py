"""Synthetic histories only."""

import json
from fractions import Fraction

import pytest

from tests.benchmarks import conversation_turns as t


def fixture():
    turns = []
    queries = []
    for user in ("first", "second"):
        for n in range(1, 5):
            common = {
                "user_name": user,
                "assistant_name": "bot",
                "conversation_id": n,
                "conversation_date": f"2020-01-0{n}" if n > 1 else None,
            }
            turns.append(dict(common, role="system", content="hidden", turn_id="0"))
            for i in range(1, 5):
                turns.append(
                    dict(
                        common,
                        turn_id=f"D{n}:{i}",
                        role="assistant" if i % 2 else "user",
                        content=f"secret{user}{n}" if i % 2 else "yes",
                    )
                )
            queries.append(
                dict(
                    common,
                    question=["secretfirst1 secretfirst1", "?!", "secretfirst4", "yes"][n - 1],
                    answer="private",
                    evidence_turn_ids=["D1:2", "D1:2", "D4:2"] if n == 1 else ["D1:4"],
                )
            )
    return turns, queries


async def test_order_cutoff_and_no_cross_participant_matches():
    people = t.prepare(*fixture())
    panel = list(people.values())
    counts = t.inventory(panel)
    assert counts["eligible"] == 8 and counts["future"] == counts["duplicate_labels"] == 2
    report = await t.screen(panel, False)
    assert report["ranking_sha256"]["gate"] == report["ranking_sha256"]["fts"]
    assert report["primary"]["totals"]["gate"]["ids"] == 18
    assert report["primary"]["totals"]["previous"]["ids"] == 2
    assert report["primary"]["totals"]["quarter"]["hits"] == 3
    assert report["without_mixed"]["questions"] == 6
    assert "secret" not in json.dumps(report)


def test_predecessors_reset_and_bad_ids_fail():
    turns, queries = fixture()
    for row in turns[5:10]:
        if row["role"] != "system":
            row["role"] = "assistant" if row["role"] == "user" else "user"
    assert t.prepare(turns, queries)["first"][2].replies["D2:1"] is None
    turns[2]["turn_id"] = "D1:4"
    with pytest.raises(AssertionError):
        t.prepare(turns, queries)


def test_positive_only_ties_and_target_budget():
    assert t.top({"z": 1, "a": 1, "b": 0}) == ["z", "a"]
    assert t.metric(["x"], {"x"}, {"x": "é" * 4096})[-1] == 8192
    with pytest.raises(AssertionError):
        t.metric(["x"], {"x"}, {"x": "é" * 4097})


def test_tied_controls_reselected_and_confirmation_win_veto():
    rows = [
        [Fraction(i == j % 2) for i in range(len(t.CONTROLS))] + [Fraction(3, 5)] for j in range(8)
    ]
    result = t.compare(rows, [0] * len(t.ARMS), True)
    assert result["hit8_delta"] == 0.1 and result["ci95"][0] < 0
    assert result["failed"] == ["lower_bound", "participant_wins"]
    assert result["wins_vs_best"] == {"empty": 4, "recent": 4}


def test_confirmation_requires_a_matching_passing_receipt():
    study = {"cpu": 4}
    scores = {
        "passed": True,
        "failed": [],
        "hit8_delta": 0.05,
        "ci95": [0.01, 0.1],
        "mrr8_delta": 0,
    }
    row = {
        "study": study,
        "split": "dev",
        "counts": {"labeled": 80},
        "primary": {"participants": 8, "questions": 80, "comparison": scores},
    }
    receipt = {**row, "receipt_sha256": t.digest(row)}
    t.require_pass(receipt, study)
    with pytest.raises(AssertionError):
        t.require_pass(receipt, {"cpu": 9})
    with pytest.raises(AssertionError):
        t.require_pass({**receipt, "receipt_sha256": "0" * 64}, study)
    scores["hit8_delta"] = 0.049
    with pytest.raises(AssertionError):
        t.require_pass({**row, "receipt_sha256": t.digest(row)}, study)
