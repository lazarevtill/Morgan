"""Shape and scoring controls for the named decision benchmark."""

import pytest

from tests.benchmarks import decision_dev
from tests.benchmarks import decision_lookup as bench


def test_full_shape_without_ranking():
    cases = decision_dev.families()
    bench.validate(cases)
    assert bench.digest(cases) == bench.digest(decision_dev.families())


@pytest.mark.asyncio
async def test_independent_crowd_fixture_and_unchanged_controls():
    old = (
        "---\ndecision: DOC-42\nstatus: superseded\neffective: 2019-05-01\n"
        "---\n# Title\nExplanation.\n"
    )
    new = (
        "---\ndecision: DOC-43\nstatus: accepted\neffective: 2020-05-01\n"
        "supersedes: DOC-42\n---\n# Next\nMore.\n"
    )
    references = "".join(f"# P{i}\nSee DOC-42.\n" for i in range(25))
    case = {
        "key": "DOC-42",
        "query": " doc-42 ",
        "owner": "policy.md",
        "kind": "crowd",
        "files": [("refs.md", references), ("policy.md", old), ("next.md", new)],
    }
    row = await bench.observe_family(case, False)
    assert len(row["modes"]["reverse"]["order"]) == 20
    assert len(row["modes"]["hybrid"]["order"]) == 27
    assert not row["labels"]["titled"]
    assert len(await bench.controls()) == 27


def test_client_cutoff_and_stable_promotion():
    prior = list(range(20))
    owner = [20, 21]
    assert bench.promote(prior, owner) == prior
    assert bench.promote(prior, owner, [21, 20]) == [21, *range(19)]
    assert bench.promote([1, 20, 21], owner, [21, 20]) == [20, 1, 21]


def test_substantive_loss_is_a_separate_veto():
    raw = {"A": [(2, 2)] * 48, "client": [(1, 1)] * 48, "C": [(1, 1)] * 48}
    result = bench.evaluate(raw)
    assert result["passed"] and result["client_ties"]
    assert result["ci95"] == [1, 1]
    raw["C"] = [(1, 0)] * 48
    assert not bench.evaluate(raw)["passed"]
