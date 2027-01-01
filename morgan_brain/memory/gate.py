"""MemoryGate — the single choke point for all memory reads and writes.

Every store/recall/forget passes through here. It enforces user- and project-scope (the
basis of multi-tenant readiness) and is the one place to add redaction, consent, and audit
later. The module refuses selected credential shapes before new content is embedded or
written; see ``credentials`` for its deliberately narrow scope. No caller holds the
``MemoryModule`` directly.
"""

from __future__ import annotations

import json
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from morgan_brain.memory.checkpoints import (
    CHECKPOINT_PREDICATE,
    MAX_CHECKPOINT_BYTES,
    Checkpoint,
    CheckpointContext,
    CheckpointResult,
    checkpoint_subject,
)
from morgan_brain.memory.continuation_context import assemble, validate_request
from morgan_brain.memory.knowledge.basis import ConsolidationBasis, ConsolidationInput
from morgan_brain.memory.migrations import DatabaseNeedsMigration
from morgan_brain.memory.store.history import SessionHistoryStore
from morgan_brain.memory.store.projects import Project
from morgan_brain.models import (
    PERSONAL_PROJECT,
    Memory,
    MemoryQuery,
    MemorySource,
    Message,
    TemporalFact,
)

if TYPE_CHECKING:
    from morgan_brain.memory.evidence import ScopedEvidenceReader
    from morgan_brain.memory.module import MemoryModule


class ChangedSinceSnapshot(Exception):
    """``forget`` erased nothing: another process wrote after the snapshot that is its undo."""

    def __init__(self) -> None:
        super().__init__(
            "nothing was erased: another process wrote to the database after the snapshot was "
            "taken, so the snapshot would not bring that write back; run the command again"
        )


@dataclass
class ForgetReport:
    """What a single ``forget()`` call erased.

    ``history`` is ``0`` for two different reasons that used to be indistinguishable: the
    table exists and genuinely had nothing under this project, or it was never created on
    this connection. ``tables_skipped`` names every table that was absent (and therefore not
    touched) so a caller can print "not tracked here" instead of a false "0 erased".
    """

    memories: int = 0
    facts: int = 0
    history: int = 0
    tables_skipped: list[str] = field(default_factory=list)
    #: The projects erased: one, or every project the owner had a row in.
    projects: list[str] = field(default_factory=list)


#: Why a recall returned what it did. ``empty``: nothing in scope came back, not even a fact
#: (abstained). ``declined``: the relevance floor judged that nothing stood out above the
#: background (abstained). ``too_few_to_judge``: fewer than ``floor.MIN_RESULTS_TO_JUDGE``
#: vector hits, returned unjudged. ``no_floor``: returned, and no floor is configured.
#: ``keyword_only``: returned on words alone, because the caller asked for that. ``None`` on the
#: outcome: the floor judged the query and it answered.
RecallReason = Literal["empty", "declined", "too_few_to_judge", "no_floor", "keyword_only"]


@dataclass(frozen=True)
class RecallOutcome:
    """What one ``recall()`` returned, and why.

    An empty list used to stand for four situations the caller could not tell apart --
    nothing stored, the floor declining, too few results to judge, no floor configured -- and
    the owner cannot act on one without knowing which it is. ``reason`` is the same string the
    ``recall.done`` log line carries.
    """

    memories: list[Memory]
    abstained: bool
    reason: RecallReason | None


@dataclass(frozen=True)
class EvidenceResult:
    """Bounded exact-ID evidence; linked roots can be requested in a subsequent read."""

    user_id: str
    project: str
    requested_ids: list[str]
    records: list[Memory]
    missing_ids: list[str]
    schema_version: Literal["morgan.evidence.v1"] = "morgan.evidence.v1"


class MemoryGate:
    """*read_only_reason*, when given, refuses every write -- ``store``, ``upsert_fact``,
    ``close_fact``, ``set_confidence``, ``forget`` -- with ``DatabaseNeedsMigration`` carrying
    it: the database behind the gate waits for a heavy migration step (``memory.migrations``).
    Reads are unaffected, because they work on the schema the database already has.
    """

    def __init__(
        self,
        store: MemoryModule | None = None,
        read_only_reason: str | None = None,
        *,
        evidence_reader: ScopedEvidenceReader | None = None,
    ) -> None:
        if store is None and evidence_reader is None:
            raise ValueError("MemoryGate requires a memory module or an evidence reader")
        self._module = store
        self._evidence_reader = evidence_reader
        self._read_only_reason = read_only_reason

    @property
    def _store(self) -> MemoryModule:
        if self._module is None:
            raise RuntimeError("This memory context supports evidence reads only")
        return self._module

    @property
    def read_only_reason(self) -> str | None:
        """Why writes are refused, or ``None`` when they are not."""
        return self._read_only_reason

    async def store(
        self,
        memory: Memory,
        *,
        expected_generation: int | None = None,
        evidence_basis: list[Memory] | None = None,
    ) -> str:
        self.require_writable()
        self._require_scope(memory.user_id)
        # A plain store also works with an adapter that predates both options.
        if expected_generation is None and not evidence_basis:
            return await self._store.store(memory)
        return await self._store.store(
            memory, expected_generation=expected_generation, evidence_basis=evidence_basis
        )

    def capture_erasure_generation(self) -> int:
        self.require_writable()
        return self._store.capture_erasure_generation()

    async def store_turn(
        self,
        memories: list[Memory],
        *,
        history: SessionHistoryStore,
        history_entries: list[tuple[str, str, Message]],
        expected_generation: int,
        evidence_basis: list[Memory] | None = None,
    ) -> None:
        self.require_writable()
        for memory in memories:
            self._require_scope(memory.user_id, memory.project)
        await self._store.store_turn(
            memories,
            history=history,
            history_entries=history_entries,
            expected_generation=expected_generation,
            evidence_basis=evidence_basis,
        )

    async def get(self, memory_id: str, *, user_id: str) -> Memory | None:
        """One memory by id, or ``None`` if this owner has no such memory.

        A read like any other, so it comes through the gate: a caller that reached into the
        episodic store directly would be a caller whose scope nobody checked.
        """
        self._require_scope(user_id)
        return await self._store.get(memory_id, user_id=user_id)

    async def recall(self, query: MemoryQuery) -> RecallOutcome:
        self._require_scope(query.user_id)
        if query.top_k < 0:
            raise ValueError("top_k must be 0 or greater")
        return await self._store.recall(query)

    async def evidence(
        self,
        *,
        user_id: str,
        project: str,
        evidence_ids: list[str],
        effective_at: datetime | None = None,
    ) -> EvidenceResult:
        """Read at most 32 identities in one named context, without model calls.

        Unavailable IDs deliberately do not distinguish absence from another scope.
        Caller-supplied ownership is an attribution boundary, not authentication.
        """
        self._require_scope(user_id, project)
        if effective_at is not None and effective_at.utcoffset() is None:
            raise ValueError("effective_at must include a timezone")
        if not project.strip():
            raise ValueError("evidence requires a named project")
        if not 1 <= len(evidence_ids) <= 32 or any(
            not isinstance(identity, str) or not identity.strip() or len(identity) > 256
            for identity in evidence_ids
        ):
            raise ValueError("evidence requires 1 to 32 nonempty IDs of at most 256 characters")
        reader = self._evidence_reader if self._evidence_reader is not None else self._store
        return await reader.evidence(
            user_id=user_id,
            project=project,
            evidence_ids=list(dict.fromkeys(evidence_ids)),
            effective_at=effective_at,
        )

    async def inspect_context(
        self,
        *,
        user_id: str,
        project: str,
        evidence_ids: list[str],
        selections: list[dict[str, Any]] | None = None,
        effective_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect explicit sources and exact caller selections; never authorize an action."""
        proposed = selections if selections is not None else []
        cutoff = validate_request(user_id, project, evidence_ids, proposed, effective_at)
        requested = list(evidence_ids)
        proposed = [dict(item) for item in proposed]
        result = await self.evidence(
            user_id=user_id, project=project, evidence_ids=requested, effective_at=cutoff
        )
        return assemble(
            result,
            user_id=user_id,
            project=project,
            selections=proposed,
            cutoff=cutoff,
        )

    async def check_embedding_space(self) -> None:
        """Re-check the active embedding space now, rather than trusting the check a process
        made on its first embedding call.

        The import canary calls this every ``MORGAN_IMPORT_CANARY_EVERY`` memories
        and once more at the end, so a model that starts answering wrong mid-import is caught
        within one stretch instead of at the end. Not user- or project-scoped -- the embedding
        space is a property of the database, not of any one owner's data -- and not a write:
        it reads the recorded fingerprint and sends its own small embedding request, but
        stores nothing. Raises ``EmbeddingSpaceMismatch`` like any other embedding-space
        failure; a no-op on an embedder that does none of this checking (the hash backend).
        """
        await self._store.check_embedding_space()

    def newest_consolidation_sources(self, *, user_id: str, project: str) -> list[str]:
        """The IDs of the newest sources ``capture_consolidation_basis`` accepts."""
        self._require_scope(user_id, project)
        return self._store.newest_consolidation_sources(user_id=user_id, project=project)

    async def capture_consolidation_basis(
        self, *, user_id: str, project: str, event_ids: list[str], generation: int
    ) -> ConsolidationInput:
        self.require_writable()
        self._require_scope(user_id, project)
        return await self._store.capture_consolidation_basis(
            user_id=user_id, project=project, event_ids=event_ids, generation=generation
        )

    async def check_consolidation_basis(
        self, basis: ConsolidationBasis, *, effective_at: datetime | None = None
    ) -> datetime:
        self.require_writable()
        self._require_scope(basis.user_id, basis.project)
        return await self._store.check_consolidation_basis(basis, effective_at=effective_at)

    async def upsert_fact(self, fact: TemporalFact, *, now: datetime | None = None) -> str:
        self.require_writable()
        self._require_scope(fact.user_id)
        return await self._store.upsert_fact(fact, now=now)

    async def put_checkpoint(
        self,
        state: Checkpoint,
        *,
        checkpoint_id: str,
        context: CheckpointContext,
        support_event_ids: list[str],
        expected_fact_id: str | None = None,
    ) -> str:
        """Persist an agent-inferred summary; absence of expected ID means create-only.

        This performs no embedding or model call. Planned steps grant no permissions.
        An explicit retry against the returned fact ID is required for updates.
        """
        self.require_writable()
        self._require_scope(context.user_id, context.project)
        fact = TemporalFact(
            user_id=context.user_id,
            project=context.project,
            subject=checkpoint_subject(checkpoint_id),
            predicate=CHECKPOINT_PREDICATE,
            object=state.encode(support_event_ids),
            source=MemorySource.AGENT_INFERRED,
            author_id=context.author_id,
            scope=context.scope,
            support_event_ids=list(dict.fromkeys(support_event_ids)),
        )
        return await self._store.put_checkpoint_fact(fact, expected_fact_id=expected_fact_id)

    async def get_checkpoint(
        self, checkpoint_id: str, *, user_id: str, project: str = PERSONAL_PROJECT
    ) -> CheckpointResult | None:
        """Resolve compact state or a diagnostic with exact historical evidence retained."""
        self._require_scope(user_id, project)
        fact = await self._store.checkpoint_fact(
            user_id=user_id, project=project, subject=checkpoint_subject(checkpoint_id)
        )
        if fact is None:
            return None
        if len(fact.object.encode("utf-8")) > MAX_CHECKPOINT_BYTES:
            return CheckpointResult(fact=fact, eligibility="invalid_state")
        try:
            raw = json.loads(fact.object)
        except (ValueError, RecursionError):
            return CheckpointResult(fact=fact, eligibility="invalid_state")
        if isinstance(raw, dict) and raw.get("version") != "morgan.checkpoint.v1":
            return CheckpointResult(fact=fact, eligibility="unsupported_version")
        if fact.support_state not in ("current", "unsupported"):
            return CheckpointResult(fact=fact, eligibility="needs_rebuild")
        try:
            state = Checkpoint.model_validate(raw)
            state.encode(fact.support_event_ids)
        except (ValidationError, ValueError):
            return CheckpointResult(fact=fact, eligibility="invalid_state")
        eligibility: Literal["current", "unsupported"] = (
            "current" if fact.support_state == "current" else "unsupported"
        )
        return CheckpointResult(fact=fact, state=state, eligibility=eligibility)

    async def record_project(
        self,
        *,
        user_id: str,
        project: str,
        classification: str,
        remote: str | None,
        root: str | None,
    ) -> bool:
        """Record what repository *project* is: its classification, remote and root.

        A write like any other -- refused with the rest while a heavy migration step waits --
        and the one gate method that carries the owner's remote URL and checkout path, which
        is why it comes through here rather than reaching into the store. It returns whether a
        row was updated: a project with no row (nothing was written under it, or another
        process forgot it) is left without one.

        *user_id* scopes the caller, not the row: ``projects`` has no owner column, because a
        repository's classification is the same for everyone with data in it.
        """
        self.require_writable()
        self._require_scope(user_id, project)
        return await self._store.record_project(
            project, classification=classification, remote=remote, root=root
        )

    async def current_facts(
        self,
        *,
        user_id: str,
        subject: str | None = None,
        project: str | None = PERSONAL_PROJECT,
        all_projects: bool = False,
        effective_at: datetime | None = None,
    ) -> list[TemporalFact]:
        self._require_scope(user_id, None if all_projects else project)
        return await self._store.current_facts(
            user_id=user_id,
            subject=subject,
            project=project,
            all_projects=all_projects,
            effective_at=effective_at,
        )

    async def close_fact(
        self, fact_id: str, *, user_id: str, project: str, now: datetime | None = None
    ) -> None:
        self.require_writable()
        self._require_scope(user_id, project)
        await self._store.close_fact(fact_id, user_id=user_id, project=project, now=now)

    async def set_confidence(
        self, fact_id: str, *, user_id: str, project: str, value: float
    ) -> None:
        self.require_writable()
        self._require_scope(user_id, project)
        await self._store.set_confidence(fact_id, user_id=user_id, project=project, value=value)

    async def distinct_projects(self, user_id: str) -> list[str]:
        self._require_scope(user_id)
        return await self._store.distinct_projects(user_id)

    def recorded_project(self, *, user_id: str, project: str) -> Project | None:
        """What is recorded about *project*'s repository, or ``None`` when nothing was ever
        written under it. Like ``record_project``, *user_id* scopes the caller, not the row."""
        self._require_scope(user_id, project)
        return self._store.recorded_project(project)

    async def consolidate_enabled(self, *, user_id: str, project: str) -> bool:
        """Whether ``consolidate --all-projects`` reaches *project*: ``False`` only when its
        ``projects`` row turns consolidation off.

        A read like any other, so it comes through the gate rather than into the store. A
        project with no row -- the seed never reached it, or the database predates the switch
        -- is consolidated. Like ``record_project``, *user_id* scopes the caller, not the row.
        """
        self._require_scope(user_id, project)
        return await self._store.consolidate_enabled(project)

    def write_transaction(self) -> AbstractContextManager[None]:
        """Make every gate call inside the block one atomic write, under the write lock.

        For a caller whose writes depend on what it reads through the gate: the reads see
        what other processes committed before the block, and nothing else can write until
        the block ends. Nothing inside may await real I/O. ``forget`` is the exception: it
        vacuums once its erasure commits, so it refuses to run inside the block.
        """
        return self._store.write_transaction()

    async def forget(
        self,
        *,
        user_id: str,
        project: str,
        all_projects: bool = False,
        unchanged_since: int | None = None,
    ) -> ForgetReport:
        """Erase *project*, or with *all_projects* every project of *user_id*, in one
        transaction. *unchanged_since*, a ``data_version()`` read before a snapshot, refuses
        with ``ChangedSinceSnapshot`` when another process has written since."""
        self.require_writable()
        self._require_scope(user_id, project)
        return await self._store.forget(
            user_id=user_id,
            project=project,
            all_projects=all_projects,
            unchanged_since=unchanged_since,
        )

    def data_version(self) -> int:
        """A number that changes when another connection commits to the database."""
        return self._store.data_version()

    def require_writable(self) -> None:
        """Raise ``DatabaseNeedsMigration`` if writes are refused; every write method does.

        Public for a command whose write comes after costly work -- a model call, an embedding,
        a history row written outside the gate: it refuses first, and nothing else happens.
        """
        if self._read_only_reason is not None:
            raise DatabaseNeedsMigration(self._read_only_reason)

    @staticmethod
    def _require_scope(user_id: str, project: str | None = None) -> None:
        if not user_id:
            raise PermissionError("memory access requires a user_id")
        if project is not None and not project:
            raise PermissionError("memory access requires a project")
