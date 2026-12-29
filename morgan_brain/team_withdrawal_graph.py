"""Bounded declared dependency closure, internal only; never applies disclosure policy.

Inputs must be a complete, coherent inventory of raw events and facts in the
verified team space incarnation. The caller must establish that condition
against persisted storage; a count and a digest alone cannot prove it.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Literal

from pydantic import ValidationError

from morgan_brain.models import Memory, MemoryKind, MemorySource, TemporalFact
from morgan_brain.surfaces.team_config import SLUG, decode
from morgan_brain.team_artifacts import PREFIX, TeamArtifact
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

MAX_RECORDS = 50_000
MAX_LINKS = 300_000
MAX_ARTIFACT_BYTES = 64_000
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


@dataclass(frozen=True)
class DependencyInventory:
    """Caller-declared snapshot and counts; not an authenticated storage handle."""

    scope: WithdrawalScope
    project: str
    events: Sequence[Memory]
    facts: Sequence[TemporalFact]
    event_count: int
    fact_count: int


@dataclass(frozen=True)
class _Node:
    record_id: str
    kind: Literal["event", "fact"]
    parents: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    family: str | None = None
    successor: str | None = None


@dataclass(frozen=True)
class WithdrawalClosure:
    """Private preview: declaration digest, requested ids and conservative closure."""

    scope: WithdrawalScope
    project: str
    inventory_sha256: str
    requested_ids: tuple[str, ...]
    affected_ids: tuple[str, ...]
    preview_sha256: str


def validated_ids(values: Sequence[str], limit: int) -> tuple[str, ...]:
    if (
        not isinstance(values, (list, tuple))
        or len(values) > limit
        or any(not isinstance(value, str) or not _ID.fullmatch(value) for value in values)
        or len(set(values)) != len(values)
    ):
        raise WithdrawalConflict("Invalid or over-limit dependency identities.")
    return tuple(sorted(values))


def _valid_row(row: Memory | TemporalFact, project: str) -> None:
    if (
        row.user_id != "team"
        or not isinstance(row.id, str)
        or not _ID.fullmatch(row.id)
        or row.project != project
    ):
        raise WithdrawalConflict("Invalid or foreign dependency record.")


def _artifact_sources(text: str) -> tuple[str, ...]:
    if not isinstance(text, str):
        raise WithdrawalConflict("Invalid event content declaration.")
    if not text.startswith(PREFIX):
        if text.startswith("morgan-artifact-"):
            raise WithdrawalConflict("Unknown artifact dependency declaration.")
        return ()
    if len(text) > MAX_ARTIFACT_BYTES:
        raise WithdrawalConflict("Artifact declaration exceeds the inventory limit.")
    # All structured publications currently use the prefix. Reject ambiguous
    # JSON before reading the existing typed contract; do not interpret prose.
    try:
        payload = text[len(PREFIX) :].encode("utf-8")
        if len(payload) > MAX_ARTIFACT_BYTES:
            raise WithdrawalConflict("Artifact declaration exceeds the inventory limit.")
        artifact = TeamArtifact.model_validate(decode(payload))
    except (ValueError, TypeError, RecursionError):
        raise WithdrawalConflict("Invalid artifact dependency declaration.") from None
    return validated_ids(artifact.source_ids, 16)


def _event_node(event: Memory, project: str) -> _Node:
    _valid_row(event, project)
    if (
        event.kind is not MemoryKind.EPISODIC
        or event.revision_truncated
        or event.support_event_ids
        or event.superseded_by is not None
    ):
        # Episodic store does not persist support_event_ids; a projected fact
        # or unknown event lineage is not a complete raw source record.
        raise WithdrawalConflict("Unsupported or truncated event dependency declaration.")
    parents = validated_ids(event.revises_event_ids, 8)
    root = event.revision_root_id
    if parents:
        if not isinstance(root, str) or not _ID.fullmatch(root):
            raise WithdrawalConflict("Revision family identity unavailable.")
    elif root not in (None, event.id):
        raise WithdrawalConflict("Revision family identity differs.")
    return _Node(event.id, "event", parents, _artifact_sources(event.content), root or event.id)


def _fact_node(fact: TemporalFact, project: str) -> _Node:
    _valid_row(fact, project)
    support = validated_ids(fact.support_event_ids, 32)
    if not support and fact.source not in (MemorySource.USER_STATED, MemorySource.TOOL_OBSERVED):
        raise WithdrawalConflict("Fact support declaration unavailable.")
    successor = fact.superseded_by
    if successor is not None and (not isinstance(successor, str) or not _ID.fullmatch(successor)):
        raise WithdrawalConflict("Invalid fact successor identity.")
    return _Node(fact.id, "fact", sources=support, successor=successor)


def _count_matches(value: int, size: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == size


def _inventory_nodes(inventory: DependencyInventory) -> dict[str, _Node]:
    if not isinstance(inventory.project, str) or not SLUG.fullmatch(inventory.project):
        raise WithdrawalConflict("Invalid inventory project.")
    if (
        not _count_matches(inventory.event_count, len(inventory.events))
        or not _count_matches(inventory.fact_count, len(inventory.facts))
        or len(inventory.events) + len(inventory.facts) > MAX_RECORDS
    ):
        raise WithdrawalConflict("Incomplete or over-limit dependency inventory.")
    if any(not isinstance(row, Memory) for row in inventory.events) or any(
        not isinstance(row, TemporalFact) for row in inventory.facts
    ):
        raise WithdrawalConflict("Unknown inventory record type.")
    events = [_event_node(row, inventory.project) for row in inventory.events]
    facts = [_fact_node(row, inventory.project) for row in inventory.facts]
    nodes = {node.record_id: node for node in (*events, *facts)}
    if len(nodes) != inventory.event_count + inventory.fact_count:
        raise WithdrawalConflict("Ambiguous dependency identity.")
    return nodes


def _require_kind(nodes: dict[str, _Node], identity: str, kind: str) -> _Node:
    node = nodes.get(identity)
    if node is None or node.kind != kind:
        raise WithdrawalConflict("Required dependency missing or wrong kind.")
    return node


@dataclass
class _Graph:
    outgoing: dict[str, set[str]]
    families: dict[str, set[str]]


def _graph(nodes: dict[str, _Node]) -> _Graph:
    """Validate all declared edges. Closure uses directed dependencies plus family links."""
    directed: dict[str, set[str]] = {identity: set() for identity in nodes}
    families: dict[str, set[str]] = defaultdict(set)
    count = 0
    for node in nodes.values():
        # Directed edges run source -> dependant. Revision/supersession links
        # also join the conservative family used by withdrawal, in both directions.
        for parent_id in node.parents:
            parent = _require_kind(nodes, parent_id, "event")
            if parent.family != node.family:
                raise WithdrawalConflict("Revision family boundary differs.")
            directed[parent_id].add(node.record_id)
            count += 1
        if node.kind == "event":
            if node.family is None:
                raise WithdrawalConflict("Revision family identity unavailable.")
            root = _require_kind(nodes, node.family, "event")
            if root.parents or root.family != root.record_id:
                raise WithdrawalConflict("Revision root is not an original event.")
            families[node.family].add(node.record_id)
        else:
            for source in node.sources:
                _require_kind(nodes, source, "event")
        for source in node.sources:
            if source not in nodes:
                raise WithdrawalConflict("Required dependency missing.")
            directed[source].add(node.record_id)
            count += 1
        if node.successor is not None:
            _require_kind(nodes, node.successor, "fact")
            directed[node.record_id].add(node.successor)
            count += 1
        if count > MAX_LINKS:
            raise WithdrawalConflict("Dependency link limit exceeded.")
    _acyclic(directed)
    return _Graph(directed, families)


def _acyclic(edges: dict[str, set[str]]) -> None:
    incoming = dict.fromkeys(edges, 0)
    for targets in edges.values():
        for target in targets:
            incoming[target] += 1
    pending = deque(identity for identity, degree in incoming.items() if degree == 0)
    visited = 0
    while pending:
        visited += 1
        for target in edges[pending.popleft()]:
            incoming[target] -= 1
            if incoming[target] == 0:
                pending.append(target)
    if visited != len(edges):
        raise WithdrawalConflict("Cyclic dependency declaration.")


def _affected(
    nodes: dict[str, _Node], graph: _Graph, requested: tuple[str, ...]
) -> tuple[str, ...]:
    # A superseded fact belongs to the same linked family as its successor.
    predecessors: dict[str, set[str]] = defaultdict(set)
    for node in nodes.values():
        if node.successor is not None:
            predecessors[node.successor].add(node.record_id)
    pending = deque(requested)
    visited = set(requested)
    seen_families: set[str] = set()
    while pending:
        identity = pending.popleft()
        node = nodes[identity]
        neighbours = set(graph.outgoing[identity]) | predecessors.get(identity, set())
        if node.family is not None and node.family not in seen_families:
            neighbours.update(graph.families[node.family])
            seen_families.add(node.family)
        more = neighbours - visited
        visited.update(more)
        pending.extend(more)
    return tuple(sorted(visited))


def _hash(value: object, domain: bytes) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return sha256(domain + b"\0" + raw).hexdigest()


def review_closure(
    inventory: DependencyInventory, requested_ids: Sequence[str]
) -> WithdrawalClosure:
    """Conservative declared closure over a caller-verified complete source snapshot."""
    if not requested_ids:
        raise WithdrawalConflict("Requested dependency record unavailable.")
    return review_policy_inventory(inventory, requested_ids)


def review_policy_inventory(
    inventory: DependencyInventory, requested_ids: Sequence[str]
) -> WithdrawalClosure:
    """Validate complete inventory even when the retained authority has no decisions."""
    try:
        scope = WithdrawalScope.model_validate(inventory.scope)
    except ValidationError:
        raise WithdrawalConflict("Invalid inventory scope.") from None
    nodes = _inventory_nodes(inventory)
    graph = _graph(nodes)
    requested = validated_ids(requested_ids, MAX_RECORDS)
    if any(identity not in nodes for identity in requested):
        raise WithdrawalConflict("Requested dependency record unavailable.")
    affected = _affected(nodes, graph, requested)
    binding = [scope.model_dump(mode="json"), inventory.project]
    digest = _hash(
        [binding, [asdict(nodes[i]) for i in sorted(nodes)]], b"morgan.withdrawal.graph.v1"
    )
    preview = _hash([binding, digest, requested, affected], b"morgan.withdrawal.preview.v1")
    return WithdrawalClosure(scope, inventory.project, digest, requested, affected, preview)
