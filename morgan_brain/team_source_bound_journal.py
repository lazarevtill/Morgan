"""Private source-bound preparation and append; not withdrawal enforcement.

Requires independently verified offline stop/drain and a cooperative local
operator. Serializes normal SQLite source writers only, never serving readers,
delivery, filesystem replacement or multiple durable stores atomically.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_withdrawal_checkpoint import (
    JournalObservation,
    Receipt,
    RetainedCheckpoint,
    ReviewedIntent,
)
from morgan_brain.team_withdrawal_graph import WithdrawalClosure, validated_ids
from morgan_brain.team_withdrawal_inventory import SourceObservation, _reserved_source
from morgan_brain.team_withdrawal_journal import PrivateWithdrawalJournal
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope


def _refuse() -> WithdrawalConflict:
    return WithdrawalConflict("Reviewed source-bound withdrawal unavailable or changed.")


@dataclass(frozen=True)
class SourceBoundPreview:
    """Private exact metadata, not an authenticated review or durable source lease."""

    source: SourceObservation
    intent: ReviewedIntent
    file_identity: tuple[int, int]


class SourceBoundJournal:
    """One independently known source scope and its existing journal/checkpoint."""

    def __init__(
        self,
        storage: TeamStorage,
        space: str,
        scope: WithdrawalScope,
        journal: PrivateWithdrawalJournal,
        checkpoint: RetainedCheckpoint,
    ) -> None:
        try:
            self._scope = WithdrawalScope.model_validate(scope)
        except ValidationError:
            raise _refuse() from None
        self._storage = storage
        self._space = space
        self._journal = journal
        self._checkpoint = checkpoint

    def _actual_journal(self) -> JournalObservation:
        observed = self._journal.observe()
        if observed.scope != self._scope:
            raise _refuse()
        return observed

    async def preview(self, *, receipt_id: str, record_id: str) -> SourceBoundPreview:
        validated_ids([receipt_id], 1)
        validated_ids([record_id], 1)
        async with _reserved_source(
            self._storage, self._space, self._scope, requested=[record_id]
        ) as (source, identity):
            observed = self._actual_journal()
            self._checkpoint.verify(self._scope, observed=observed)
            intent = self._journal.plan(
                receipt_id=receipt_id,
                record_id=record_id,
                declaration_sha256=source.closure.preview_sha256,
                content_sha256=source.content_sha256,
            )
            if intent.scope != self._scope or intent.prior != observed.anchor:
                raise _refuse()
            return SourceBoundPreview(source, intent, identity)

    def _intent(self, preview: SourceBoundPreview) -> ReviewedIntent:
        if (
            not isinstance(preview, SourceBoundPreview)
            or not isinstance(preview.source, SourceObservation)
            or not isinstance(preview.source.closure, WithdrawalClosure)
        ):
            raise _refuse()
        try:
            intent = ReviewedIntent.model_validate(preview.intent)
        except (ValidationError, ValueError, TypeError, RecursionError):
            raise _refuse() from None
        closure = preview.source.closure
        if (
            intent.scope != self._scope
            or closure.scope != self._scope
            or closure.project != self._space
            or closure.requested_ids != (intent.record_id,)
        ):
            raise _refuse()
        if (
            intent.declaration_sha256 != closure.preview_sha256
            or intent.content_sha256 != preview.source.content_sha256
        ):
            raise _refuse()
        return intent

    @staticmethod
    def _match(
        preview: SourceBoundPreview, source: SourceObservation, identity: tuple[int, int]
    ) -> None:
        if preview.source != source or preview.file_identity != identity:
            raise _refuse()

    def _require_pending(self, intent: ReviewedIntent) -> None:
        entry = self._checkpoint.inspect(self._scope)
        if (
            entry.retired
            or entry.current != intent.prior
            or entry.pending is None
            or entry.pending.phase != "prepared"
            or entry.pending.intent != intent
        ):
            raise _refuse()

    async def prepare(self, preview: SourceBoundPreview) -> Receipt:
        """Revalidate and retain only the exact current prior and source under reservation."""
        intent = self._intent(preview)
        async with _reserved_source(
            self._storage, self._space, self._scope, requested=[intent.record_id]
        ) as (source, identity):
            self._match(preview, source, identity)
            observed = self._actual_journal()
            if observed.anchor == intent.prior:
                # Recompute next against the actual journal, not a supplied anchor.
                planned = self._journal.plan(
                    receipt_id=intent.receipt_id,
                    record_id=intent.record_id,
                    declaration_sha256=source.closure.preview_sha256,
                    content_sha256=source.content_sha256,
                )
                if planned != intent:
                    raise _refuse()
            elif observed.anchor == intent.next_anchor:
                # Only reconcile the exact already-retained prepared intent.
                # The actual chain and checkpoint lookup bind the replay;
                # never plan a new receipt from the committed anchor.
                self._require_pending(intent)
                if self._journal._verify_committed(intent) != observed:
                    raise _refuse()
            else:
                raise _refuse()
            receipt = self._checkpoint.prepare(intent, observed=observed)
            if receipt.phase != "prepared":
                raise _refuse()
            return receipt

    async def append(self, preview: SourceBoundPreview) -> JournalObservation:
        """Revalidate immediately before commit, keeping the writer reservation through it."""
        intent = self._intent(preview)
        async with _reserved_source(
            self._storage, self._space, self._scope, requested=[intent.record_id]
        ) as (source, identity):
            self._match(preview, source, identity)
            observed = self._actual_journal()
            if observed.anchor not in (intent.prior, intent.next_anchor):
                raise _refuse()
            self._require_pending(intent)
            # append itself verifies the exact pending intent and deterministic
            # journal chain again inside its separate write transaction.
            return self._journal.append(intent, self._checkpoint)
