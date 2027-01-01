"""Reviewed decision metadata of handbook documents: which one was in force, and when.

A document takes part only when its Markdown opens with a ``---`` block naming a ``decision``.
Nothing is inferred from its text or from Git history.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from graphlib import CycleError, TopologicalSorter

_FIELD = re.compile(r"([A-Za-z][A-Za-z0-9_-]*):[ \t]*(.*?)[ \t]*")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_KEYS = frozenset({"decision", "status", "effective", "supersedes"})
#: The decision took effect on its date, whatever became of it later.
_ADOPTED = frozenset({"accepted", "superseded", "deprecated"})
_STATUSES = _ADOPTED | {"proposed", "rejected"}


@dataclass(frozen=True)
class Decision:
    id: str
    status: str
    effective: date | None
    supersedes: tuple[str, ...] = ()

    @property
    def adopted_on(self) -> date | None:
        return self.effective if self.status in _ADOPTED else None


def utc_date(at: datetime) -> date:
    """A decision takes effect at 00:00 UTC of its date."""
    return at.astimezone(UTC).date()


def _front_matter(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        return []
    return [line for line in lines[1 : lines.index("---", 1)] if line.strip()]


def _ids(value: str) -> tuple[str, ...]:
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    ids = tuple(item.strip() for item in value.split(",")) if value.strip() else ()
    if not all(_ID.fullmatch(item) for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Decision metadata needs plain, distinct decision IDs")
    return ids


def read_decision(text: str) -> Decision | None:
    """The document's decision, or ``None`` when its front matter names none.

    A block that names one is strict: a misspelled field would leave a replaced decision current.
    """
    lines = _front_matter(text)
    if not any(line.startswith("decision:") for line in lines):
        return None
    fields: dict[str, str] = {}
    for line in lines:
        match = _FIELD.fullmatch(line)
        if match is None or match[1] not in _KEYS or match[1] in fields:
            raise ValueError("Decision metadata has an unknown, repeated or malformed field")
        fields[match[1]] = match[2]
    return _decision(fields)


def _decision(fields: dict[str, str]) -> Decision:
    status = fields.get("status", "")
    if not _ID.fullmatch(fields["decision"]) or status not in _STATUSES:
        raise ValueError("Decision metadata needs an ID and a known status")
    value = fields.get("effective", "")
    if (value and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)) or (
        not value and status in _ADOPTED
    ):
        raise ValueError("An adopted decision needs an effective date, YYYY-MM-DD")
    return Decision(
        fields["decision"],
        status,
        date.fromisoformat(value) if value else None,
        _ids(fields.get("supersedes", "")),
    )


class DecisionLog:
    """The decisions of one space and which of them replaced which."""

    def __init__(self, decisions: Iterable[Decision]) -> None:
        self._known: dict[str, Decision] = {}
        for decision in decisions:
            if decision.id in self._known:
                raise ValueError("Two handbook documents name the same decision")
            self._known[decision.id] = decision
        try:
            order = TopologicalSorter({d.id: d.supersedes for d in self._known.values()})
            self._order = {name: rank for rank, name in enumerate(order.static_order())}
        except CycleError:
            raise ValueError("Decisions supersede each other in a circle") from None
        self._successors: dict[str, list[tuple[date, Decision]]] = {}
        for decision in self._known.values():
            self._link(decision)

    def _link(self, decision: Decision) -> None:
        if (adopted := decision.adopted_on) is None:
            return
        for name in decision.supersedes:
            replaced = self._known.get(name)
            if replaced and replaced.effective and replaced.effective > adopted:
                raise ValueError("A decision cannot take effect before the one it supersedes")
            self._successors.setdefault(name, []).append((adopted, decision))

    @property
    def unlisted(self) -> list[str]:
        """Superseded IDs with no document here: an unlisted file, or a misspelled ID."""
        named = {name for d in self._known.values() for name in d.supersedes}
        return sorted(named - self._known.keys())

    def superseded_by(self, decision: Decision, on: date) -> list[Decision]:
        return [new for adopted, new in self._successors.get(decision.id, []) if adopted <= on]

    def newer(self, decision: Decision, on: date) -> list[Decision]:
        """Everything that replaced it by *on*, directly or in steps, the latest first."""
        found = [decision]
        for current in found:  # Grows while it is walked.
            found += [new for new in self.superseded_by(current, on) if new not in found]
        return sorted(found[1:], key=lambda d: (d.adopted_on, self._order[d.id]), reverse=True)

    def withheld(self, decision: Decision, on: date) -> str | None:
        """Why the metadata does not prove *decision* in force on that date; ``None``: it does."""
        adopted = decision.adopted_on
        if adopted is None or adopted > on or self.superseded_by(decision, on):
            return "not_in_force"
        ended = decision.status == "deprecated" or (
            decision.status == "superseded" and decision.id not in self._successors
        )
        return "end_unknown" if ended else None

    def describe(self, decision: Decision, today: date) -> dict[str, object]:
        return {
            "decision": decision.id,
            "status": decision.status,
            "effective": decision.effective.isoformat() if decision.effective else None,
            "superseded_by": [
                {"decision": new.id, "effective": new.effective.isoformat()}
                for new in self.superseded_by(decision, today)
                if new.effective
            ],
        }

    def newest(self, today: date) -> tuple[list[Decision], dict[str, int]]:
        """Decisions already in effect, the latest first, and how many others there are."""
        dated = [(d.adopted_on, self._order[d.id], d) for d in self._known.values()]
        taken = [(on, rank, d) for on, rank, d in dated if on is not None and on <= today]
        taken.sort(key=lambda item: item[:2], reverse=True)
        not_adopted = sum(on is None for on, _, _ in dated)
        return [d for _, _, d in taken], {
            "not_adopted": not_adopted,
            "not_yet_effective": len(dated) - len(taken) - not_adopted,
        }
