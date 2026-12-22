"""The shape of every command's result.

One payload per command, built once and used twice: serialised directly under
``--json``, which is a contract other programs parse, and handed to ``render`` for
the human form. Keeping the two readings of the same dictionary together is what
stops them drifting apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from morgan_brain.memory.gate import ForgetReport, RecallOutcome
from morgan_brain.memory.migrations import Step
from morgan_brain.memory.snapshot import RestoreResult, SnapshotResult
from morgan_brain.memory.store.spaces import EmbeddingSpace
from morgan_brain.models import Memory, TemporalFact


def memory_to_dict(m: Memory) -> dict[str, Any]:
    return {
        "id": m.id,
        "project": m.project,
        "kind": m.kind.value,
        "content": m.content,
        "source": m.source.value,
        "status": m.status.value,
        "instruction_like": m.instruction_like,
        "author_id": m.author_id,
        "importance": m.importance,
        "confidence": m.confidence,
        "created_at": m.created_at.isoformat() if m.created_at else None,
        "recorded_at": m.recorded_at.isoformat() if m.recorded_at else None,
        "effective_at": m.created_at.isoformat() if m.created_at else None,
        "revises_event_ids": list(m.revises_event_ids),
        "revision_root_id": m.revision_root_id,
        "revision_state": m.revision_state,
        "eligible_leaf_ids": list(m.eligible_leaf_ids),
        "eligible_leaf_count": m.eligible_leaf_count,
        "revision_truncated": m.revision_truncated,
        "support_state": m.support_state,
        "origin_kind": m.origin_kind.value,
        "scope": m.scope.value,
        "support_event_ids": m.support_event_ids,
        "valid_from": m.valid_from.isoformat() if m.valid_from else None,
        "valid_to": m.valid_to.isoformat() if m.valid_to else None,
        "superseded_by": m.superseded_by,
        "last_confirmed": m.last_confirmed.isoformat() if m.last_confirmed else None,
    }


def recall_result(outcome: RecallOutcome, *, project: str, all_projects: bool) -> dict[str, Any]:
    """What recall found, and whether it abstained and why: an empty ``results`` is either
    ``empty`` (nothing in scope) or ``declined`` (the floor judged nothing stood out)."""
    return {
        "project": project,
        "all_projects": all_projects,
        "abstained": outcome.abstained,
        "reason": outcome.reason,
        "results": [memory_to_dict(m) for m in outcome.memories],
    }


#: What one record's text may take in an agent's context; ``evidence`` returns all of it.
_COMPACT_CHARS = 800
#: Every compact record carries these, so an absent author or date is seen to be absent.
_COMPACT_ALWAYS = (
    "id",
    "project",
    "kind",
    "content",
    "source",
    "author_id",
    "effective_at",
    "recorded_at",
)
#: Carried only when they say something: a conflict, a support state, an unusual status.
_COMPACT_WHEN_SET = (
    "instruction_like",
    "revises_event_ids",
    "revision_state",
    "support_state",
    "support_event_ids",
    "valid_from",
    "valid_to",
    "confidence",
)
_COMPACT_CONFLICT = ("eligible_leaf_ids", "eligible_leaf_count", "revision_truncated")


def _cut(record: dict[str, Any], key: str) -> dict[str, Any]:
    """*record* with a long *key* visibly cut: ``truncated`` is present only when it was."""
    text = record[key]
    if len(text) <= _COMPACT_CHARS:
        return record
    return {**record, key: text[:_COMPACT_CHARS], "truncated": True}


def compact_record(record: dict[str, Any]) -> dict[str, Any]:
    """One recalled record for an agent's context, from its full ``memory_to_dict`` form."""
    compact = {key: record[key] for key in _COMPACT_ALWAYS}
    compact |= {key: record[key] for key in _COMPACT_WHEN_SET if record[key]}
    if record["revision_state"] == "conflicted":
        compact |= {key: record[key] for key in _COMPACT_CONFLICT}
    return _cut(compact, "content")


def compact_facts(result: dict[str, Any], *, limit: int) -> dict[str, Any]:
    """A ``facts`` result bounded to the *limit* most recently recorded, with a count of the
    rest."""
    newest = sorted(result["facts"], key=lambda f: f["recorded_at"] or "", reverse=True)
    kept = [
        _cut({key: value for key, value in fact.items() if value not in (None, [])}, "object")
        for fact in newest[:limit]
    ]
    return {**result, "facts": kept, "remaining": len(newest) - len(kept)}


def fact_to_dict(f: TemporalFact) -> dict[str, Any]:
    return {
        "id": f.id,
        "project": f.project,
        "subject": f.subject,
        "predicate": f.predicate,
        "object": f.object,
        "confidence": f.confidence,
        "source": f.source.value,
        "author_id": f.author_id,
        "scope": f.scope.value,
        "recorded_at": f.recorded_at.isoformat() if f.recorded_at else None,
        "support_event_ids": list(f.support_event_ids),
        "support_state": f.support_state,
        "valid_from": f.valid_from.isoformat() if f.valid_from else None,
        "valid_to": f.valid_to.isoformat() if f.valid_to else None,
        "superseded_by": f.superseded_by,
        "last_confirmed": f.last_confirmed.isoformat() if f.last_confirmed else None,
    }


def snapshot_to_dict(result: SnapshotResult) -> dict[str, Any]:
    return {
        "path": str(result.path),
        "bytes": result.bytes,
        "user_version": result.user_version,
        "counts": dict(result.counts),
    }


def restore_to_dict(result: RestoreResult) -> dict[str, Any]:
    return {
        "before": dict(result.before),
        "after": dict(result.after),
        "safety_snapshot": str(result.safety.path),
    }


def _step_to_dict(step: Step) -> dict[str, Any]:
    return {"number": step.number, "name": step.name, "heavy": step.heavy}


def migration_plan_to_dict(
    *, database: str, dry_run: bool, user_version: int, code_version: int, pending: Sequence[Step]
) -> dict[str, Any]:
    """What ``morgan migrate`` would run: under ``--dry-run``, or when nothing is pending."""
    return {
        "database": database,
        "dry_run": dry_run,
        "user_version": user_version,
        "code_version": code_version,
        "pending": [_step_to_dict(s) for s in pending],
    }


def migration_status_to_dict(
    *, user_version: int, code_version: int, pending: Sequence[Step]
) -> dict[str, Any]:
    """Where a database stands against this code's steps, as ``morgan doctor`` reads it --
    doctor runs none of them."""
    return {
        "user_version": user_version,
        "code_version": code_version,
        "pending": [_step_to_dict(s) for s in pending],
    }


def migration_to_dict(
    *,
    database: str,
    snapshot: SnapshotResult,
    from_version: int,
    user_version: int,
    code_version: int,
    applied: Sequence[tuple[Step, dict[str, int]]],
    after: dict[str, int],
    quick_check: str,
) -> dict[str, Any]:
    """What ``morgan migrate`` ran. ``before`` is counted off the snapshot and ``after`` off the
    migrated database, so equal counts say no row was lost on the way."""
    return {
        "database": database,
        "dry_run": False,
        "snapshot": str(snapshot.path),
        "from_version": from_version,
        "user_version": user_version,
        "code_version": code_version,
        "steps": [{**_step_to_dict(s), "counts": dict(counts)} for s, counts in applied],
        "before": dict(snapshot.counts),
        "after": dict(after),
        "quick_check": quick_check,
    }


def embedding_space_to_dict(
    space: EmbeddingSpace,
    *,
    fingerprint: str,
    reason: str | None = None,
    strings_digest: str | None = None,
) -> dict[str, Any]:
    """The active space. From ``morgan migrate``, *fingerprint* is ``recorded`` (this run
    recorded it), ``matches`` (it was recorded before and the model still answers it) or
    ``unverified`` (the embedding server did not answer; *reason* says how). From ``morgan
    doctor``, which never records, it is what the comparison found, and *strings_digest* is
    the sha256 of the five strings the fingerprint is made of."""
    shaped: dict[str, Any] = {
        "id": space.id,
        "model": space.model,
        "dims": space.dims,
        "fingerprint": fingerprint,
    }
    if reason is not None:
        shaped["reason"] = reason
    if strings_digest is not None:
        shaped["strings_digest"] = strings_digest
    return shaped


def merge_forget_reports(reports: list[ForgetReport]) -> ForgetReport:
    """Sum ``--all-projects`` reports into one. ``tables_skipped`` is deduplicated: the same
    optional table is either present or absent for the whole database, not per project."""
    merged = ForgetReport()
    skipped: set[str] = set()
    for r in reports:
        merged.memories += r.memories
        merged.facts += r.facts
        merged.history += r.history
        skipped.update(r.tables_skipped)
    merged.tables_skipped = sorted(skipped)
    return merged


def forget_result(report: ForgetReport, *, project: str, all_projects: bool) -> dict[str, Any]:
    """The one output that must not lie: a skipped table prints as "not present", never as
    a silent 0."""
    warnings: list[str] = []
    if report.tables_skipped:
        warnings.append(
            "not present in this database, so nothing was erased from (not an error): "
            + ", ".join(report.tables_skipped)
        )
    return {
        "project": project,
        "all_projects": all_projects,
        "memories": report.memories,
        "facts": report.facts,
        "history": report.history,
        "tables_skipped": list(report.tables_skipped),
        "warnings": warnings,
    }
