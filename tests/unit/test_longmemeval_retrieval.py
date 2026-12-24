from morgan_brain.eval.longmemeval_retrieval import evaluate, measures


def test_all_evidence_is_stricter_than_one_hit() -> None:
    assert measures({"a", "b"}, ["off-topic", "a"]) == (0.5, 1.0, 0.0, 0.5)


def test_abstention_and_evidence_denominators_are_separate() -> None:
    row = {
        "question_type": "temporal-reasoning",
        "haystack_dates": ["2023/05/30 (Tue) 23:40", "2023/05/31 (Wed) 08:00"],
        "haystack_session_ids": ["left", "right"],
        "haystack_sessions": [
            [{"role": "user", "content": "Kiwi"}],
            [{"role": "user", "content": "Melon"}],
        ],
        "answer_session_ids": ["left"],
    }
    result = evaluate(
        [
            dict(row, question_id="test", question="Kiwi"),
            dict(row, question_id="test_abs", question="Quasar", answer_session_ids=[]),
        ]
    )
    lexical = result["morgan_lexical"]["all"]
    assert lexical["answerable"] == lexical["unanswerable"] == 1
    assert lexical["all_evidence_at_5"] == lexical["no_candidate_at_5_rate"] == 1
    assert result["recent"]["all"]["no_candidate_at_5_rate"] == 0
