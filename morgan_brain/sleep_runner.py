"""Explicit local sleep pass. No scheduler, automatic ingestion or delivery."""

from __future__ import annotations

import hashlib
import json
import secrets
from collections import Counter
from dataclasses import dataclass
from sqlite3 import Connection

from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.knowledge.consolidation import (
    ConsolidationOutcome,
    MemoryConsolidator,
)
from morgan_brain.models import MemoryKind, MemorySource

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS sleep_step_claim (
        owner TEXT, project TEXT, run_id TEXT, salt TEXT, manifest TEXT,
        enqueued INTEGER, rejected INTEGER, duplicates INTEGER, state TEXT,
        PRIMARY KEY(owner,project,run_id))""",
    """CREATE TRIGGER IF NOT EXISTS sleep_step_erase AFTER DELETE ON memories
        BEGIN UPDATE sleep_step_claim SET salt='',manifest='',state='redacted',
            enqueued=0,rejected=0,duplicates=0
            WHERE owner=OLD.user_id AND project=OLD.project;
        END""",
    """CREATE TABLE IF NOT EXISTS sleep_scope (
        owner TEXT, project TEXT, cursor INTEGER NOT NULL DEFAULT 0,
        generation INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(owner,project))""",
    """CREATE TABLE IF NOT EXISTS sleep_queue (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL, project TEXT NOT NULL,
        event TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'new', UNIQUE(owner,project,event))""",
    """CREATE TABLE IF NOT EXISTS sleep_plan (
        owner TEXT, project TEXT, run_id TEXT, cursor INTEGER,
        generation INTEGER, hi INTEGER, cap INTEGER,
        PRIMARY KEY(owner,project,run_id))""",
    """CREATE TABLE IF NOT EXISTS sleep_run (
        owner TEXT, project TEXT, run_id TEXT, shown INTEGER, saved INTEGER,
        deferred INTEGER, pending INTEGER, excluded INTEGER, no_change INTEGER,
        redacted INTEGER DEFAULT 0,
        PRIMARY KEY(owner,project,run_id))""",
    """CREATE TABLE IF NOT EXISTS sleep_coverage (
        owner TEXT, project TEXT, run_id TEXT, seq INTEGER, status TEXT,
        PRIMARY KEY(owner,project,run_id,seq))""",
    """CREATE TRIGGER IF NOT EXISTS sleep_coverage_erase AFTER DELETE ON memories
        BEGIN DELETE FROM sleep_coverage
            WHERE owner=OLD.user_id AND project=OLD.project;
        END""",
    """CREATE TRIGGER IF NOT EXISTS sleep_queue_erase AFTER DELETE ON memories
        BEGIN DELETE FROM sleep_queue
          WHERE owner=OLD.user_id AND project=OLD.project AND event=OLD.id;
          UPDATE sleep_run SET shown=0,saved=0,deferred=0,pending=0,excluded=0,no_change=0,
            redacted=1
            WHERE owner=OLD.user_id AND project=OLD.project;
          UPDATE sleep_scope SET generation=generation+1
            WHERE owner=OLD.user_id AND project=OLD.project;
        END""",
)


_PENDING = frozenset({"unrepresented", "protected", "no_match"})


def _disposition(statuses: set[str]) -> str:
    for status in ("protected", "no_match", "applied", "duplicate", "noop"):
        if status in statuses:
            return {"applied": "saved", "noop": "no_change"}.get(status, status)
    return "unrepresented"


@dataclass(frozen=True)
class SleepPreview:
    """Previously committed run accounting; carries no facts or source IDs."""

    shown: int
    saved: int
    deferred: int
    pending: int
    excluded: int
    no_change: int
    redacted: bool = False
    source_outcomes: dict[str, int] | None = None


class StaleSleepRun(RuntimeError):
    """Another run advanced the scoped generation before this run could commit."""


class SleepStepConflict(RuntimeError):
    """A run ID already belongs to another manifest or entry point."""


class SleepBacklogOverLimit(RuntimeError):
    """Runnable scoped backlog exceeds the v1 manifest capacity."""


class SleepBacklogUnclaimed(RuntimeError):
    """A bounded manifest omits previously queued work in the same scope."""


class SleepStepBusy(RuntimeError):
    """Another step owns this queue."""


@dataclass(frozen=True)
class SleepClaim:
    enqueued: int
    rejected: int
    duplicates: int
    redacted: bool
    abandoned: bool = False


class SleepRunner:
    """Caller must pass the very connection underlying the trusted scoped gate."""

    def __init__(
        self, conn: Connection, gate: MemoryGate, consolidator: MemoryConsolidator | None
    ) -> None:
        self._conn = conn
        self._gate = gate
        self._consolidator = consolidator

    async def _records(self, user_id: str, project: str, event_ids: list[str]) -> set[str]:
        if not user_id.strip() or not project.strip():
            raise ValueError("sleep mode requires an owner and named project")
        allowed: set[str] = set()
        for start in range(0, len(event_ids), 32):
            evidence = await self._gate.evidence(
                user_id=user_id, project=project, evidence_ids=event_ids[start : start + 32]
            )
            allowed.update(
                m.id
                for m in evidence.records
                if m.kind is MemoryKind.EPISODIC
                and m.revision_state == "active"
                and m.source in (MemorySource.USER_STATED, MemorySource.TOOL_OBSERVED)
            )
        return allowed

    def _init(self) -> None:
        self._gate.require_writable()
        self._require_transaction()
        for statement in _SCHEMA:
            self._conn.execute(statement)

    def _require_transaction(self) -> None:
        if not self._conn.in_transaction:
            raise RuntimeError("sleep runner requires the gate's active database transaction")

    async def enqueue(self, user_id: str, project: str, event_ids: list[str]) -> int:
        """Queue only exact currently admissible IDs from one owner and project."""
        if len(event_ids) > 500:
            raise ValueError("at most 500 event IDs can be enqueued at once")
        with self._gate.write_transaction():
            allowed = await self._records(user_id, project, event_ids)
            if not allowed:
                return 0
            self._init()
            self._guard_step(user_id, project)
            before = self._conn.total_changes
            self._conn.executemany(
                "INSERT OR IGNORE INTO sleep_queue(owner,project,event) VALUES (?,?,?)",
                (
                    (user_id, project, event)
                    for event in dict.fromkeys(event_ids)
                    if event in allowed
                ),
            )
            return self._conn.total_changes - before

    def _guard_step(self, user_id: str, project: str, run_id: str | None = None) -> None:
        other = self._conn.execute(
            "SELECT run_id FROM sleep_step_claim WHERE owner=? AND project=? AND state='pending'",
            (user_id, project),
        ).fetchone()
        if other is not None and other[0] != run_id:
            raise SleepStepBusy("another step owns this queue")

    async def claim_step(
        self, user_id: str, project: str, run_id: str, *, cap: int, event_ids: list[str]
    ) -> SleepClaim:
        """Atomically claim and enqueue a manifest before any model call."""
        scope = (user_id, project)
        encoded = json.dumps([cap, sorted(event_ids)], separators=(",", ":")).encode()
        with self._gate.write_transaction():
            await self._gate.evidence(
                user_id=user_id, project=project, evidence_ids=["sleep-scope"]
            )
            self._init()
            row = self._conn.execute(
                """SELECT salt,manifest,enqueued,rejected,duplicates,state
                FROM sleep_step_claim WHERE owner=? AND project=? AND run_id=?""",
                (*scope, run_id),
            ).fetchone()
            if row is not None:
                salt, manifest, added, rejected, duplicates, state = row
                if state == "abandoned":
                    return SleepClaim(0, 0, 0, False, True)
                if state == "redacted":
                    return SleepClaim(0, 0, 0, True)
                if hashlib.sha256(bytes.fromhex(salt) + encoded).hexdigest() != manifest:
                    raise SleepStepConflict("run ID already has an immutable manifest")
                return SleepClaim(added, rejected, duplicates, False)
            self._guard_step(*scope)
            if (
                self._preview(*scope, run_id) is not None
                or self._conn.execute(
                    "SELECT 1 FROM sleep_plan WHERE owner=? AND project=? AND run_id=?",
                    (*scope, run_id),
                ).fetchone()
            ):
                raise SleepStepConflict("run ID belongs to a different entry point")
            authorized = set(event_ids)
            queued = self._conn.execute(
                "SELECT event FROM sleep_queue WHERE owner=? AND project=? "
                "AND status IN ('new','deferred') LIMIT 501",
                scope,
            ).fetchall()
            if len(queued) > 500:
                raise SleepBacklogOverLimit("scoped runnable backlog exceeds manifest capacity")
            if any(row[0] not in authorized for row in queued):
                raise SleepBacklogUnclaimed("manifest does not include all runnable scoped work")
            allowed = await self._records(*scope, event_ids)
            before = self._conn.total_changes
            self._conn.executemany(
                "INSERT OR IGNORE INTO sleep_queue(owner,project,event) VALUES (?,?,?)",
                ((*scope, event) for event in sorted(event_ids) if event in allowed),
            )
            added = self._conn.total_changes - before
            rejected = len(event_ids) - len(allowed)
            duplicates = len(allowed) - added
            salt = secrets.token_bytes(16)
            self._conn.execute(
                "INSERT INTO sleep_step_claim VALUES (?,?,?,?,?,?,?,?,'pending')",
                (
                    *scope,
                    run_id,
                    salt.hex(),
                    hashlib.sha256(salt + encoded).hexdigest(),
                    added,
                    rejected,
                    duplicates,
                ),
            )
            return SleepClaim(added, rejected, duplicates, False)

    async def abandon_step(self, user_id: str, project: str, run_id: str) -> bool:
        """Explicit trusted-operator recovery; keep queued IDs, fence any in-flight write."""
        scope = (user_id, project)
        with self._gate.write_transaction():
            await self._gate.evidence(
                user_id=user_id, project=project, evidence_ids=["sleep-scope"]
            )
            self._gate.require_writable()
            self._require_transaction()
            if not self._has_step_claims():
                return False
            changed = self._conn.execute(
                """UPDATE sleep_step_claim SET state='abandoned',salt='',manifest='',
                enqueued=0,rejected=0,duplicates=0
                WHERE owner=? AND project=? AND run_id=? AND state='pending'""",
                (*scope, run_id),
            ).rowcount
            if changed != 1:
                return False
            self._conn.execute(
                "UPDATE sleep_scope SET generation=generation+1 WHERE owner=? AND project=?",
                scope,
            )
            self._conn.execute(
                "DELETE FROM sleep_plan WHERE owner=? AND project=? AND run_id=?", (*scope, run_id)
            )
            return True

    async def run(
        self,
        user_id: str,
        project: str,
        run_id: str,
        *,
        cap: int = 30,
        step_claimed: bool = False,
    ) -> SleepPreview:
        if self._consolidator is None:
            raise ValueError("a chat consolidator is required to run sleep mode")
        if not 1 <= cap <= 30 or not run_id.strip() or len(run_id) > 128:
            raise ValueError("sleep mode requires cap 1..30 and a bounded run ID")
        with self._gate.write_transaction():
            # A sentinel exact read validates the gate scope without touching payload.
            await self._gate.evidence(
                user_id=user_id, project=project, evidence_ids=["sleep-scope"]
            )
            self._init()
            scope = (user_id, project)
            prior = self._preview(user_id, project, run_id)
            if prior is not None:
                return prior
            self._guard_step(*scope, run_id if step_claimed else None)
            if (
                step_claimed
                and self._conn.execute(
                    """SELECT 1 FROM sleep_step_claim WHERE owner=? AND project=?
                AND run_id=? AND state='pending'""",
                    (*scope, run_id),
                ).fetchone()
                is None
            ):
                raise StaleSleepRun("step claim was invalidated before dispatch")
            self._conn.execute(
                "INSERT OR IGNORE INTO sleep_scope(owner,project) VALUES (?,?)", scope
            )
            cursor, generation = self._conn.execute(
                "SELECT cursor,generation FROM sleep_scope WHERE owner=? AND project=?", scope
            ).fetchone()
            plan = self._conn.execute(
                """SELECT cursor,generation,hi,cap FROM sleep_plan
                WHERE owner=? AND project=? AND run_id=?""",
                (*scope, run_id),
            ).fetchone()
            if plan is None:
                hi = self._conn.execute(
                    "SELECT max(coalesce(max(seq),?),?) FROM sleep_queue "
                    "WHERE owner=? AND project=?",
                    (cursor, cursor, *scope),
                ).fetchone()[0]
                cap = int(cap)
                self._conn.execute(
                    "INSERT INTO sleep_plan VALUES (?,?,?,?,?,?,?)",
                    (*scope, run_id, cursor, generation, hi, cap),
                )
            else:
                if (cursor, generation) != (plan[0], plan[1]):
                    raise StaleSleepRun("another sleep run superseded this plan")
                hi, cap = plan[2], plan[3]
            candidates = self._conn.execute(
                """SELECT seq,event FROM sleep_queue WHERE owner=? AND project=?
                AND seq<=? AND (status='deferred' OR (status='new' AND seq>?))
                ORDER BY seq LIMIT ?""",
                (*scope, hi, cursor, 501),
            ).fetchall()
            # Advance only through a bounded prefix; later new rows remain untouched.
            hi = candidates[-1][0] if len(candidates) == 501 else hi
            hi = max(cursor, hi)
            ids = [row[1] for row in candidates]
            allowed = await self._records(user_id, project, ids)
        shown = [event for event in ids if event in allowed][:cap]
        shown_set = set(shown)

        def finish(outcomes: list[ConsolidationOutcome]) -> None:
            self._require_transaction()
            self._guard_step(*scope, run_id if step_claimed else None)
            advanced = self._conn.execute(
                """UPDATE sleep_scope SET cursor=?,generation=generation+1
                WHERE owner=? AND project=? AND generation=?""",
                (hi, *scope, generation),
            )
            if advanced.rowcount != 1:
                raise StaleSleepRun("another sleep run committed")
            per_event: dict[str, set[str]] = {event: set() for event in shown}
            for outcome in outcomes:
                for event in outcome.op.support_event_ids:
                    if event in per_event:
                        per_event[event].add(outcome.status)
            count: Counter[str] = Counter()
            for seq, event in candidates:
                if event not in allowed:
                    status = "excluded"
                elif event not in shown_set:
                    status = "deferred"
                else:
                    status = _disposition(per_event[event])
                count[status] += 1
                self._conn.execute(
                    "UPDATE sleep_queue SET status=? WHERE owner=? AND project=? AND event=?",
                    (status, *scope, event),
                )
                self._conn.execute(
                    "INSERT INTO sleep_coverage VALUES (?,?,?,?,?)",
                    (*scope, run_id, seq, status),
                )
            if (
                step_claimed
                and self._conn.execute(
                    """UPDATE sleep_step_claim SET state='committed'
                WHERE owner=? AND project=? AND run_id=? AND state='pending'""",
                    (*scope, run_id),
                ).rowcount
                != 1
            ):
                raise StaleSleepRun("step claim was invalidated")
            self._conn.execute(
                "DELETE FROM sleep_plan WHERE owner=? AND project=? AND run_id=?",
                (*scope, run_id),
            )
            self._conn.execute(
                """INSERT INTO sleep_run(
                    owner,project,run_id,shown,saved,deferred,pending,excluded,no_change)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    *scope,
                    run_id,
                    len(shown),
                    sum(o.status == "applied" for o in outcomes),
                    count["deferred"],
                    sum(count[reason] for reason in _PENDING),
                    count["excluded"],
                    sum(o.status in {"duplicate", "noop"} for o in outcomes),
                ),
            )

        await self._consolidator.consolidate_events(
            user_id, project=project, event_ids=shown, on_outcomes=finish
        )
        result = self._preview(user_id, project, run_id)
        if result is None:
            raise RuntimeError("sleep pass returned without a durable receipt")
        return result

    def _preview(self, user_id: str, project: str, run_id: str) -> SleepPreview | None:
        """Read committed counters, not model text; trusted local caller only."""
        row = self._conn.execute(
            """SELECT shown,saved,deferred,pending,excluded,no_change,redacted FROM sleep_run
            WHERE owner=? AND project=? AND run_id=?""",
            (user_id, project, run_id),
        ).fetchone()
        if row is None:
            return None
        shown, saved, deferred, pending, excluded, no_change, redacted = row
        installed = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sleep_coverage'"
        ).fetchone()
        coverage: dict[str, int] | None = None
        if installed and not redacted:
            rows = self._conn.execute(
                """SELECT status,count(*) FROM sleep_coverage
                WHERE owner=? AND project=? AND run_id=? GROUP BY status""",
                (user_id, project, run_id),
            ).fetchall()
            if rows or not (shown or excluded or deferred):
                coverage = dict(rows)
        return SleepPreview(
            shown, saved, deferred, pending, excluded, no_change, bool(redacted), coverage
        )

    def _has_step_claims(self) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sleep_step_claim'"
            ).fetchone()
            is not None
        )

    async def preview(
        self, user_id: str, project: str, run_id: str, *, step_only: bool = False
    ) -> SleepPreview | None:
        """Read a previously committed local receipt through the caller's scope."""
        await self._gate.evidence(user_id=user_id, project=project, evidence_ids=["sleep-scope"])
        if step_only and (
            not self._has_step_claims()
            or not self._conn.execute(
                "SELECT 1 FROM sleep_step_claim WHERE owner=? AND project=? AND run_id=?",
                (user_id, project, run_id),
            ).fetchone()
        ):
            return None
        installed = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sleep_run'"
        ).fetchone()
        return self._preview(user_id, project, run_id) if installed else None
