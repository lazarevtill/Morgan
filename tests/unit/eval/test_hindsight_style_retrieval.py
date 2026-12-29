"""Synthetic controls for the offline retrieval protocol, not serving ACL tests."""

import importlib
from datetime import date
from pathlib import Path

import pytest

from morgan_brain.eval.hindsight_style_retrieval import (
    ARMS,
    CANDIDATE_SLOTS,
    GRAPH_MAX_VISITS,
    Evidence,
    eligible,
    frozen_rows,
    graph_rank,
    metrics,
    model_assets,
    multi_fuse,
    pack,
    rank_arms,
    time_rank,
    time_window,
)
from morgan_brain.team_handbook import HandbookIndex

DAY = date(2023, 5, 31)
SCOPE = ("user-a", "project-a", "reader-a")


def record(
    session: str,
    text: str,
    scope: tuple[str, str, str] = SCOPE,
    *,
    published: date = DAY,
    current: bool = True,
    ordinal: int = 0,
) -> Evidence:
    return Evidence(session, ordinal, text, published, scope, current)


def test_two_hops_and_forbidden_bridge_noninterference() -> None:
    base = [
        record("seed", "alpha omega"),
        record("bridge", "alpha beta"),
        record("support", "beta answer"),
        record("unrelated", "gamma other"),
    ]
    visible = eligible(base, SCOPE, DAY)
    ranked, visits = graph_rank(visible, [0])
    assert ranked == [1, 2]
    assert visits <= GRAPH_MAX_VISITS
    foreign = [
        record(f"foreign-{i}", "alpha omega gamma", ("user-b", "project-b", "reader-b"))
        for i in range(30)
    ]
    wrong_scope = [
        record("same-user-other-project", "alpha gamma", ("user-a", "other", "reader-a")),
        record("same-project-other-reader", "alpha gamma", ("user-a", "project-a", "other")),
    ]
    # Forbidden high-degree terms would change DF and bridge the unrelated row
    # if indexed globally. Eligibility comes before the graph construction.
    filtered = eligible(base + foreign + wrong_scope, SCOPE, DAY)
    assert filtered == visible
    assert graph_rank(filtered, [0]) == (ranked, visits)
    assert (
        rank_arms(filtered, "alpha", DAY, [0, 1, 2])[:3]
        == rank_arms(visible, "alpha", DAY, [0, 1, 2])[:3]
    )


def test_explicit_stale_and_not_yet_observed_excluded_not_inferred() -> None:
    old = record("old", "old value", current=False)
    new = record("new", "current value")
    future = record("future", "backdated claim not observed", published=date(2023, 6, 1))
    assert eligible([old, new, future], SCOPE, DAY) == [new]
    assert eligible([old, new, future], SCOPE, date(2023, 4, 1)) == []
    # This is a current-state cutoff fixture, not reconstruction of historical validity.


def test_temporal_window_uses_publication_time_and_relevance_order() -> None:
    rows = [
        record("april", "x", published=date(2023, 4, 1)),
        record("may", "y", published=date(2023, 5, 2)),
        record("may2", "z", published=date(2023, 5, 30)),
    ]
    assert time_window("what happened last month?", DAY) == (date(2023, 4, 1), date(2023, 4, 30))
    assert time_window("what happened in May 2023?", DAY) == (date(2023, 5, 1), DAY)
    assert time_window("what happened in 2022 and 2023?", DAY) is None
    assert time_window("what did we say?", DAY) is None
    assert time_rank(rows, [1, 0, 2], (date(2023, 5, 1), DAY)) == [1, 2]


def test_hybrid_fusion_parity_and_slot_budget() -> None:
    lexical, dense, exact = [0, 2, 1], [1, 2], [0, 1, 0]
    for query in ("shared memory", "INC-1234"):
        assert multi_fuse(query, exact, [lexical, dense]) == HandbookIndex._rank(
            query, lexical, dense, exact
        )
    assert all(sum(limits) == CANDIDATE_SLOTS for limits in ARMS.values())


def test_full_envelope_budget_never_exceeds_even_oversized_top() -> None:
    rows = [
        record("large", "x" * 500),
        record("one", "one"),
        record("two", "two"),
        record("one", "repeat", ordinal=1),
    ]
    # Character count is an intentionally synthetic deterministic token-counter stub.
    budget = len(rows[1].serialized() + rows[2].serialized())
    result, spent, limited = pack(rows, [0, 1, 3, 2], len, budget)
    assert result == [1, 2]
    assert spent == budget and limited
    assert metrics({"one", "two"}, [rows[i].session for i in result])["complete"]
    assert pack(rows, [0], len, budget) == ([], 0, True)
    assert pack(rows, [], len, budget) == ([], 0, False)


def test_partial_support_is_not_complete_under_budget() -> None:
    rows = [record("one", "first evidence"), record("two", "second evidence" * 10)]
    budget = len(rows[0].serialized())
    result, spent, limited = pack(rows, [0, 1], len, budget)
    assert result == [0] and spent <= budget and limited
    assert metrics({"one", "two"}, [rows[i].session for i in result]) == {
        "recall": 0.5,
        "mrr": 1.0,
        "complete": False,
    }


def test_frozen_sample_deterministic_and_not_rank_selected() -> None:
    rows = [{"question_id": f"answer-{i}", "question_type": "one"} for i in range(8)]
    rows += [{"question_id": f"a-{i}_abs", "question_type": "one"} for i in range(5)]
    selected = frozen_rows(rows)
    assert selected == frozen_rows(list(reversed(rows)))
    assert len(selected) == 6
    assert sum(row["question_id"].endswith("_abs") for row in selected) == 2


def test_no_time_window_arm_is_only_different_lexical_dense_allocation() -> None:
    from morgan_brain.team_handbook import Chunk, _LexicalIndex

    rows = [record(str(i), f"common item {i}") for i in range(12)]
    dense = list(reversed(range(len(rows))))
    ranks, _, parsed, _, used = rank_arms(rows, "common", DAY, dense)
    lexical, exact = _LexicalIndex(tuple(Chunk("", "", "", "", 1, 1, r.text) for r in rows)).rank(
        "common"
    )
    assert not parsed
    assert used["hybrid_time"] == 14
    assert ranks["hybrid_time"] == HandbookIndex._rank("common", lexical[:7], dense[:7], exact)


def test_missing_optional_dependency_has_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_numpy(name: str) -> None:
        assert name == "numpy"
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib, "import_module", missing_numpy)
    with pytest.raises(RuntimeError, match="locally available numpy, onnxruntime and tokenizers"):
        model_assets(Path("unused-local-path"))
