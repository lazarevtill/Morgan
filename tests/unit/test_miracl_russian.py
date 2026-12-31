"""Synthetic controls for the label and split admission checks."""

import hashlib

import pytest

from tests.benchmarks import miracl_russian as pilot


def test_exposure_uses_original_groups_and_native_tokens():
    expected = {"слово": False, "сло\u0301во": True, "до_после": True, "слово слово": False}
    assert dict(pilot.vocabulary(expected)) == expected


def test_shared_positive_connects_negative_occurrences_but_negative_only_does_not():
    queries = {
        "d": pilot.Query("other"),
        "c": pilot.Query("third", positive={"4"}),
        "b": pilot.Query("CAFÉ"),
        "a": pilot.Query(" cafe\u0301 "),
    }
    counts = pilot.assign(
        queries,
        [
            ("d", {"6": ("x", "x")}),
            ("c", {"4": ("body", "body"), "5": ("body", "body")}),
            ("b", {"2": ("BODY", "title\nBODY"), "3": ("x", "x")}),
            ("a", {"1": ("alone", "alone")}),
        ],
    )
    assert [queries[q].component for q in "abcd"] == ["a", "a", "a", "d"]
    assert counts["negative_only_shared_bodies"] == 1
    assert counts["duplicate_projections_within_query"] == 1
    assert counts["conflicting_projections_within_query"] == 1


def test_zero_positive_remains_in_assignment_and_fails_otherwise_eligible_panel():
    queries = {}
    for split in ("dev", "holdout"):
        for n in range(100):
            q = f"{split}-{n}"
            queries[q] = pilot.Query(q, component=q, split=split, positive={q}, exposed=n < 30)
    assert pilot.plan(queries)["passed"]
    queries["dev-0"].positive.clear()
    plan = pilot.plan(queries)
    assert not plan["passed"] and plan["failed"] == ["dev: missing positives"]
    assert plan["dev"]["ineligible"]["exposed"] == 1
    assert plan["dev"]["queries"] == 100
    lines = [f"{q}\t{q}\t{queries[q].split}\t{int(queries[q].exposed)}" for q in sorted(queries)]
    assert plan["assignment"] == hashlib.sha256("\n".join(lines).encode()).hexdigest()


def test_rejects_wrong_input_before_parquet_read(tmp_path):
    (tmp_path / "ru-corpus.parquet").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="hash"):
        pilot.preflight(tmp_path)
