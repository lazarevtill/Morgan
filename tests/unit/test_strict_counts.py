"""Small packing fixtures and constructed observations, never the study splits."""

import pytest

from tests.benchmarks import strict_counts as study


@pytest.mark.parametrize("family", study.FAMILIES)
async def test_retrieved_prefix_overlap(family):
    text, history, closure, _, _ = await study.fixture(123, family, 0)
    for prior in ([], history):
        row, _ = await study.trial(closure, prior, text, 4096)
        repeated = family in ("single", "pair")
        assert row[0] == (
            ("012245" if prior else "01134") if repeated else ("012345" if prior else "01234")
        )


def synthetic(gain):
    before, after = [], []
    for i in range(960):
        if i % 10 == 0 and i // 10 < gain:
            # Only the last whole group fits. The second prefix is an identical request.
            plan = ["01134", [1000, 20000, 20000, 15000, 1500]]
            before.append([*plan, "0113", "0"])
            after.append([*plan, "0134", "4"])
        else:
            n = 5 + (i // 5) % 2
            refusal = ["012345"[:n], [1000] + [20000] * (n - 1), "0123", "0"]
            before.append(refusal)
            after.append(refusal)
    return before, after


def test_paired_project_threshold_and_stratification():
    result = study.compare_rows(*synthetic(48))
    # Every project in each of the first two families contributes exactly one win.
    assert result["ci95_of_960"] == [48, 48]
    assert result["passed"] and result["recovered"] == 48 and result["calls_saved"] == 0
    assert not study.compare_rows(*synthetic(47))["passed"]


def test_not_enough_to_beat_main_when_fallback_does_better():
    before, after = synthetic(48)
    before[1] = after[1] = ["01234", [1000, 9000, 8000, 7000, 1500], "0123", "0"]
    result = study.compare_rows(before, after)
    assert result["candidate"]["all"]["fallback"] == 49
    assert result["guards"] and not result["passed"]


def test_fallback_calls_include_base_and_nonreference_admissions():
    rows, _ = synthetic(0)
    rows[1] = ["01234", [1000, 9000, 8000, 2900, 2100], "0123", "3"]
    rows[2] = ["01234", [1000, 4000, 3500, 3000, 2100], "01", "1"]
    rows[3] = ["01234", [1000, 9000, 3900, 8100, 2100], "012", "2"]
    results = study.observations(rows, baseline=True)[:4]
    assert [r["fallback"] for r in results] == [0, 0, 1, 1]
    assert [r["fallback_admissions"] for r in results] == [0, 1, 1, 1]
    assert [r["fallback_calls"] for r in results] == [4, 4, 2, 3]


def test_rejects_infeasible_admission_and_unscheduled_probe():
    _, rows = synthetic(48)
    rows[1][3] = "3"
    with pytest.raises(AssertionError):
        study.observations(rows)
    rows[1][3] = "0"
    rows[1][2] = "0124"
    with pytest.raises(AssertionError):
        study.observations(rows)


def test_rejects_extra_call_for_an_incumbent_success():
    before, after = synthetic(48)
    before[1] = ["01134", [1000, 5000, 5000, 3000, 2000], "0113", "3"]
    after[1] = [*before[1][:2], "013", "3"]
    result = study.compare_rows(before, after)
    assert result["passed"] and result["calls_saved"] == 1
    after[1] = [*before[1][:2], "0134", "4"]
    with pytest.raises(AssertionError):
        study.compare_rows(before, after)
