"""Private local guarded exact read: not a team serving surface or delivery lease.

No HTTP route, MCP tool, CLI, runtime configuration or normal memory path calls
this module. It demonstrates one content read through MemoryGate on an authority-
fenced, complete source snapshot; wider publication/restore/serving gates remain.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from morgan_brain.memory.evidence import ScopedEvidenceReader
from morgan_brain.memory.gate import EvidenceResult, MemoryGate
from morgan_brain.memory.store.episodic import EpisodicStore
from morgan_brain.memory.store.temporal import SqliteTemporalStore
from morgan_brain.memory.store.transactions import read_transaction
from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_withdrawal import (
    WithdrawalAnchor,
    WithdrawalAuthority,
    WithdrawalConflict,
    WithdrawalState,
)
from morgan_brain.team_withdrawal_graph import (
    DependencyInventory,
    review_policy_inventory,
    validated_ids,
)
from morgan_brain.team_withdrawal_inventory import _inventory, _open_source, _verified_path


@dataclass(frozen=True)
class LocalExactRead:
    space: str
    ids: tuple[str, ...]
    as_of: datetime | None = None


def _allowed(
    inventory: DependencyInventory, selected: tuple[str, ...], state: WithdrawalState
) -> frozenset[str]:
    closure = review_policy_inventory(inventory, tuple(sorted(state.record_ids)))
    hidden = frozenset(closure.affected_ids)
    present = {row.id for row in inventory.events} | {row.id for row in inventory.facts}
    if any(identity in hidden or identity not in present for identity in selected):
        # Never distinguish a hidden, missing, or foreign requested ID.
        raise WithdrawalConflict("Exact evidence unavailable.")
    return hidden


async def _materialize(
    conn: sqlite3.Connection, request: LocalExactRead, selected: tuple[str, ...]
) -> EvidenceResult:
    # Same gate and scoped source reader used by the team exact-evidence path.
    reader = ScopedEvidenceReader(
        EpisodicStore(conn, initialize=False),
        SqliteTemporalStore(conn=conn, initialize=False),
        conn=conn,
    )
    gate = MemoryGate(evidence_reader=reader)
    return await gate.evidence(
        user_id="team",
        project=request.space,
        evidence_ids=list(selected),
        effective_at=request.as_of,
    )


def _validate_result(
    result: EvidenceResult, selected: tuple[str, ...], hidden: frozenset[str], space: str
) -> None:
    if (
        result.user_id != "team"
        or result.project != space
        or tuple(result.requested_ids) != selected
        or result.missing_ids
        or len(result.records) != len(selected)
    ):
        raise WithdrawalConflict("Exact evidence unavailable.")
    if {row.id for row in result.records} != set(selected):
        raise WithdrawalConflict("Exact evidence unavailable.")
    # Defense in depth: even an allowed record must not expose a withheld ID
    # through existing revision/fact metadata.
    for row in result.records:
        if row.user_id != "team" or row.project != space:
            raise WithdrawalConflict("Exact evidence unavailable.")
        references = {
            row.id,
            row.revision_root_id,
            row.superseded_by,
            *row.revises_event_ids,
            *row.eligible_leaf_ids,
            *row.support_event_ids,
        }
        if references & hidden:
            raise WithdrawalConflict("Exact evidence unavailable.")


def _same_file(before: tuple[int, int], path: Path) -> None:
    info = path.stat()
    if before != (info.st_dev, info.st_ino):
        raise WithdrawalConflict("Exact source changed during fenced read.")


async def _one_source(
    path: Path, request: LocalExactRead, selected: tuple[str, ...], state: WithdrawalState
) -> EvidenceResult:
    with _open_source(path) as conn:
        before = conn.execute("PRAGMA data_version").fetchone()[0]
        with read_transaction(conn):
            inventory = await _inventory(conn, request.space, state.anchor)
            hidden = _allowed(inventory, selected, state)
            result = await _materialize(conn, request, selected)
            _validate_result(result, selected, hidden, request.space)
        # This connection-local counter changes on another connection's commit,
        # including writes/backup restoration in place. It cannot be a durable
        # restore generation or guard a later response serialization.
        if conn.execute("PRAGMA data_version").fetchone()[0] != before:
            raise WithdrawalConflict("Exact source changed during fenced read.")
        return result


async def local_exact_read(
    storage: TeamStorage,
    request: LocalExactRead,
    authority: WithdrawalAuthority,
    expected: WithdrawalAnchor,
) -> EvidenceResult:
    """Read only in private local scope; never treat the result as an external permit.

    Holds the authority's writer fence across the actual source snapshot and
    gate read. The caller must already be the trusted local operator. No model
    or ordinary token is consulted. Refusal is all-or-nothing.
    """
    selected = validated_ids(request.ids, 32)
    if not selected or (request.as_of is not None and request.as_of.utcoffset() is None):
        raise WithdrawalConflict("Exact evidence unavailable.")
    try:
        with authority.hold(expected=expected) as state:
            path = _verified_path(storage, request.space, expected)
            info = path.stat()
            before = (info.st_dev, info.st_ino)
            result = await _one_source(path, request, selected, state)
            _same_file(before, _verified_path(storage, request.space, expected))
            return result
    except WithdrawalConflict:
        raise
    except (OSError, sqlite3.Error, ValidationError, ValueError, TypeError, RecursionError):
        raise WithdrawalConflict("Exact evidence unavailable.") from None
