"""Reviewed decision metadata: strict where it exists, and never guessed where it does not."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from typing import Any

import pytest

from morgan_brain.slack_team import _render_results
from morgan_brain.team_decisions import DecisionLog, read_decision
from morgan_brain.team_handbook import Chunk, HandbookIndex


def page(**fields: str) -> str:
    return "---\n" + "".join(f"{k}: {v}\n" for k, v in fields.items()) + "---\n# Title\nBody\n"


def adr(name: str, effective: str, *supersedes: str, status: str = "accepted") -> Any:
    return read_decision(
        page(decision=name, status=status, effective=effective, supersedes=", ".join(supersedes))
    )


@pytest.mark.parametrize(
    "text",
    ["# Title\n", "---\ntitle: A page\ntags:\n  - x\n---\n# T\n", "---\n", "---\nno end\n", ""],
)
def test_other_front_matter_is_left_alone(text: str) -> None:
    assert read_decision(text) is None


def test_a_decision_is_read() -> None:
    found = read_decision(
        "---\r\ndecision: ADR-3\r\nstatus: accepted\r\neffective: 2026-05-01\r\n"
        "supersedes: [ADR-1, ADR-2]\r\n---\r\n"
    )
    assert found is not None
    assert (found.id, found.effective) == ("ADR-3", date(2026, 5, 1))
    assert found.supersedes == ("ADR-1", "ADR-2")


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "accepted"},
        {"status": "agreed", "effective": "2026-05-01"},
        {"status": "accepted", "effective": "May 2026"},
        {"status": "accepted", "effective": "20260501"},
        {"status": "accepted", "effective": "2026-02-30"},
        {"status": "accepted", "effective": "2026-05-01", "supercedes": "ADR-1"},
        {"status": "accepted", "effective": "2026-05-01", "supersedes": "ADR-1, ADR-1"},
        {"status": "accepted", "effective": "2026-05-01", "supersedes": "see below"},
    ],
)
def test_wrong_decision_metadata_is_refused(fields: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        read_decision(page(decision="ADR-3", **fields))


@pytest.mark.parametrize(
    "decisions",
    [
        [adr("A", "2026-01-01"), adr("A", "2026-02-01")],
        [adr("A", "2026-01-01", "B"), adr("B", "2026-01-01", "A")],
        [adr("A", "2026-03-01"), adr("B", "2026-02-01", "A")],
    ],
)
def test_contradicting_decisions_are_refused(decisions: list[Any]) -> None:
    with pytest.raises(ValueError):
        DecisionLog(decisions)


def test_force_is_derived_from_dates_and_unknown_ends_are_not_guessed() -> None:
    first = adr("A", "2026-01-10", status="superseded")
    second = adr("B", "2026-03-10", "A")
    lost = adr("C", "2026-01-10", status="superseded")  # Its successor is not in the snapshot.
    draft = adr("D", "2026-01-10", "B", status="proposed")
    log = DecisionLog([first, second, lost, draft])
    cases = {
        (first, date(2026, 1, 9)): "not_in_force",
        (first, date(2026, 3, 9)): None,
        (first, date(2026, 3, 10)): "not_in_force",
        (second, date(2026, 3, 9)): "not_in_force",
        (second, date(2026, 12, 1)): None,
        (lost, date(2026, 2, 1)): "end_unknown",
        (draft, date(2026, 12, 1)): "not_in_force",
    }
    assert {case: log.withheld(*case) for case in cases} == cases


class _Same:
    """No meaning: every text gets one vector, so the words decide."""

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    async def embed(self, text: str) -> list[float]:
        return [1.0, 0.0]


def index() -> HandbookIndex:
    def section(name: str, text: str, decision: Any) -> list[Chunk]:
        path = f"{name}.md"
        return [
            Chunk("guide", "c", path, "", 1, 3, f"decision: {name}", decision),
            Chunk("guide", "c", path, f"{name} title", 4, 9, text, decision),
        ]

    return HandbookIndex(
        (
            *section("ADR-1", "timeout timeout OPS-7", adr("ADR-1", "2026-01-01")),
            *section("ADR-2", "timeout, second", adr("ADR-2", "2026-02-01", "ADR-1")),
            *section("ADR-3", "limit is ten", adr("ADR-3", "2026-03-01", "ADR-2")),
            *section("ADR-4", "from next age", adr("ADR-4", "2999-01-01", "ADR-3")),
            Chunk("guide", "c", "Plain.md", "", 1, 1, "timeout " + "filler " * 20),
        ),
        _Same(),
    )


def search(query: str, **extra: Any) -> dict[str, Any]:
    return asyncio.run(index().search(query, **{"limit": 20} | extra))


def paths(found: dict[str, Any]) -> list[str]:
    return [match["path"] for match in found["matches"]]


def test_a_replaced_decision_comes_after_its_successors() -> None:
    found = search("timeout")  # ADR-3 shares no word with the question.
    assert paths(found) == ["ADR-3.md", "ADR-2.md", "ADR-1.md", "Plain.md"]
    assert found["matches"][0]["heading"] == "ADR-3 title"
    assert found["matches"][2]["superseded_by"] == [
        {"decision": "ADR-2", "effective": "2026-02-01"}
    ]
    assert found["matches"][0]["superseded_by"] == []  # Its successor is not in effect yet.
    assert "decision" not in found["matches"][3]
    assert paths(search("timeout", limit=1)) == ["ADR-3.md"]


@pytest.mark.parametrize("same_day", [False, True])
async def test_replacement_can_supersede_both_a_decision_and_its_successor(same_day: bool) -> None:
    a = adr("A", "2025-01-01")
    b = adr("B", "2025-01-01" if same_day else "2025-02-01", "A")
    c = adr("C", "2025-01-01" if same_day else "2025-03-01", "A", "B")
    book = HandbookIndex(
        (
            Chunk("guide", "c", "a.md", "Original", 1, 2, "timeout", a),
            Chunk("guide", "c", "c.md", "Current", 1, 2, "today", c),
            Chunk("guide", "c", "b.md", "Middle", 1, 2, "yesterday", b),
        ),
        _Same(),
    )
    assert paths(await book.search("timeout", 1)) == ["c.md"]
    assert paths(await book.search("timeout", 8)) == ["c.md", "a.md"]
    assert book.log.newer(a, date(2025, 3, 1)) == [c, b]


async def test_each_matched_branch_keeps_its_own_replacement_ahead_of_the_match() -> None:
    a = adr("A", "2025-01-01")
    b = adr("B", "2025-02-01", "A")
    c = adr("C", "2025-03-01", "B")
    d = adr("D", "2025-04-01", "A")
    book = HandbookIndex(
        (
            Chunk("guide", "c", "a.md", "Original", 1, 2, "timeout timeout delay", a),
            Chunk("guide", "c", "b.md", "Opening", 1, 2, "details", b),
            Chunk("guide", "c", "b.md", "Retries", 3, 4, "limits on timeout", b),
            Chunk("guide", "c", "c.md", "Current", 1, 2, "updated", c),
            Chunk("guide", "c", "d.md", "Latest", 1, 2, "other branch", d),
        ),
        _Same(),
    )
    assert paths(await book.search("delay", 8)) == ["d.md", "a.md"]
    result = await book.search("timeout", 8)
    assert paths(result) == ["d.md", "c.md", "b.md", "a.md"]
    matches = result["matches"]
    assert isinstance(matches, list) and matches[2]["heading"] == "Retries"


def test_a_question_naming_the_old_decision_or_its_incident_gets_it_first() -> None:
    assert paths(search("timeout in adr-1"))[0] == "ADR-1.md"
    assert paths(search("timeout after OPS-7"))[0] == "ADR-1.md"
    assert paths(search("OPS-7")) == ["ADR-1.md"]


async def test_named_intermediate_keeps_its_matching_section_ahead_of_its_replacement() -> None:
    old = adr("ORCHID", "2025-01-01")
    middle = adr("BEECH", "2025-01-02", "ORCHID")
    latest = adr("CEDAR", "2025-01-03", "ORCHID", "BEECH")
    chunks = (
        Chunk("g", "c", "a.md", "ORCHID", 1, 2, "timeout retry procedure", old),
        Chunk("g", "c", "c.md", "CEDAR", 1, 2, "Current rules", latest),
        Chunk("g", "c", "b.md", "Opening", 1, 2, "Introduction", middle),
        Chunk("g", "c", "b.md", "BEECH", 3, 4, "Intermediate rules", middle),
    )
    book = HandbookIndex(chunks, _Same())
    query = "timeout retry in Beech"
    result = await book.search(query, 8)
    assert paths(result) == ["b.md", "c.md", "a.md"]
    matches = result["matches"]
    assert isinstance(matches, list) and matches[0]["first_line"] == 3
    assert paths(await book.search(query, 1)) == ["b.md"]
    assert paths(await book.search(query + " and Cedar", 1)) == ["c.md"]
    assert paths(await book.search("timeout retry Beech-like", 1)) == ["c.md"]

    unmatched = HandbookIndex(chunks[:-1], _Same())
    assert paths(await unmatched.search(query, 8)) == ["c.md", "a.md"]
    alias = Chunk("g", "c", "d.md", "Other", 1, 2, "notes", adr("beech", "2024-01-01"))
    ambiguous = HandbookIndex((*chunks, alias), _Same())
    assert paths(await ambiguous.search(query, 1)) == ["c.md"]
    article = Chunk("g", "c", "e.md", "A", 1, 2, "other notes", adr("A", "2024-01-01"))
    unrelated = HandbookIndex((*chunks, article), _Same())
    assert paths(await unrelated.search("timeout retry in a", 8)) == ["c.md", "a.md", "e.md"]
    combined = "a timeout retry in Beech"
    hits = [paths(await unrelated.search(combined, limit)) for limit in (1, 8)]
    assert hits == [["b.md"], ["b.md", "c.md", "a.md", "e.md"]]


def test_a_past_question_gets_only_what_was_provably_in_force() -> None:
    found = search("timeout", as_of=datetime(2026, 2, 15, tzinfo=UTC))
    assert paths(found) == ["ADR-2.md"]
    assert found["as_of"] == "2026-02-15T00:00:00+00:00"
    assert found["withheld_documents"] == {
        "no_decision_metadata": 1,
        "not_in_force": 3,
        "end_unknown": 0,
    }


def test_the_newest_decisions_are_listed_by_effective_date() -> None:
    listed: Any = index().decisions(2)
    assert [row["decision"] for row in listed["decisions"]] == ["ADR-3", "ADR-2"]
    assert listed["not_listed"] == {"not_adopted": 0, "not_yet_effective": 1}
    row = listed["decisions"][0]
    assert (row["title"], row["supersedes"]) == ("ADR-3 title", ["ADR-2"])
    assert (row["first_line"], row["last_line"], row["truncated"]) == (1, 9, False)
    assert row["text"].endswith("limit is ten")


def test_slack_names_the_decision_and_what_replaced_it() -> None:
    shown = _render_results({"memories": [], "handbook": search("timeout", limit=3)})
    assert "Decision ADR-3 · accepted · effective 2026-03-01" in shown[1]
    assert "WARNING: superseded by ADR-2" in shown[3]
