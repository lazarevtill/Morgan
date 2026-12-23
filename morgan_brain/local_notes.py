"""Private, account-authorized Markdown delivery; no model, shell, or network access.

The owning OS account and workspace ancestors are trusted. Mode checks are not a sandbox
against code running as that account. All cooperating runners must use the workspace lock.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

from morgan_brain.local_recurrence import Occurrence
from morgan_brain.local_worker_state import RunObservation
from morgan_brain.task_batches import TaskPermissionDenied, TaskPermissions, TaskPermit
from morgan_brain.task_receipts import (
    ReceiptAccess,
    ReceiptMismatch,
    ReceiptRequest,
    TaskReceipt,
    receipt_request,
    reconcile_task,
)
from morgan_brain.tasks import (
    Task,
    TaskConflict,
    TaskControl,
    TaskJournal,
    TaskKey,
    TaskRequest,
    bounded_task_keys,
    run_task,
)

ACTION = "write-markdown-v1"
#: Why no workspace can be opened here. The memory CLI imports this module on every platform.
_unsupported: ImportError | None = None
try:
    from morgan_brain.posix_locks import fcntl
except ImportError as exc:
    _unsupported = exc
_MAX_APPROVAL = 300_000


class StopRequested(Exception):
    """The owner has placed the persistent STOP marker."""


def _private(info: os.stat_result, *, directory: bool = False) -> None:
    """Refuse other owners, shared permissions, and unexpected filesystem object types."""
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError("workspace objects must be private and owned by this OS account")


class NoteWorkspace:
    """An explicitly selected private directory, pinned by descriptor on POSIX systems."""

    def __init__(self, path: Path, *, create: bool = True) -> None:
        """Create a private workspace or validate an existing one without repairing its modes."""
        if _unsupported is not None:
            raise _unsupported
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        self.path = path.absolute()
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(self.fd)
            _private(info, directory=True)
            self.provider_id = f"local-markdown-v1:{info.st_dev}:{info.st_ino}"
        except BaseException:
            os.close(self.fd)
            raise

    def close(self) -> None:
        """Release the pinned directory descriptor."""
        os.close(self.fd)

    def open_file(self, name: str, flags: int) -> int:
        """Open a private regular child without following symlinks or blocking on a FIFO."""
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("workspace children require a single filename")
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=self.fd)
        try:
            _private(os.fstat(fd))
        except BaseException:
            os.close(fd)
            raise
        return fd

    def read(self, name: str, limit: int) -> str:
        """Read bounded UTF-8 data from one checked private file."""
        with os.fdopen(self.open_file(name, os.O_RDONLY), "rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("workspace file exceeds its size limit")
        return data.decode("utf-8")

    def publish(self, name: str, text: str, *, replace: bool = False) -> None:
        """Fsync a temporary file and atomically publish; notes never overwrite any entry."""
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("workspace children require a single filename")
        temporary = f".staging-{uuid4().hex}"
        try:
            with os.fdopen(
                self.open_file(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb"
            ) as f:
                f.write(text.encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            if replace:
                os.replace(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
            else:
                os.link(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
            os.fsync(self.fd)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=self.fd)

    @contextmanager
    def locked(self, *, approval: bool = False, supervisor: bool = False) -> Iterator[None]:
        """Exclude workers/supervisors immediately; serialize short approval writes separately."""
        if approval and supervisor:
            raise ValueError("select one lock role")
        name = (
            ".approval.lock" if approval else ".supervisor.lock" if supervisor else ".worker.lock"
        )
        fd = self.open_file(name, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if approval else fcntl.LOCK_NB))
            yield
        finally:
            os.close(fd)

    def check_stop(self) -> None:
        """Treat any STOP directory entry, including a broken symlink, as a stop request."""
        try:
            os.stat("STOP", dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        raise StopRequested("STOP marker is present")

    def stop(self) -> None:
        """Persist a stop request without touching an existing marker."""
        with suppress(FileExistsError):
            self.publish("STOP", "Stop requested by the local account.\n")

    def resume(self) -> None:
        """Explicitly remove STOP only while no cooperating worker holds the lock."""
        with self.locked(supervisor=True), self.locked():
            with suppress(FileNotFoundError):
                os.unlink("STOP", dir_fd=self.fd)
            os.fsync(self.fd)

    def journal(self) -> TaskJournal:
        """Validate the private journal and sidecars before opening SQLite by its trusted path."""
        os.close(self.open_file(".tasks.db", os.O_RDWR | os.O_CREAT))
        for suffix in ("-wal", "-shm", "-journal"):
            with suppress(FileNotFoundError):
                os.close(self.open_file(f".tasks.db{suffix}", os.O_RDONLY))
        return TaskJournal(self.path / ".tasks.db")


def _requests(raw: object) -> tuple[TaskRequest, ...]:
    """Parse only exact local-note requests; reject extra fields and mixed scopes."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= 16:
        raise ValueError("approval requires 1 to 16 notes")
    requests = []
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"key", "action", "payload"}:
            raise ValueError("invalid note request fields")
        key = item["key"]
        if not isinstance(key, dict) or set(key) != {"user_id", "project", "task_id"}:
            raise ValueError("invalid task key fields")
        request = TaskRequest(TaskKey(**key), item["action"], item["payload"])
        if request.action != ACTION:
            raise ValueError("only write-markdown-v1 is supported")
        requests.append(request)
    bounded_task_keys([r.key for r in requests])
    return tuple(requests)


def _write_approval(
    workspace: NoteWorkspace,
    requests: Sequence[TaskRequest],
    expiry: datetime,
    not_before: datetime | None = None,
) -> None:
    """Publish one validated policy atomically while the caller holds the approval lock."""
    checked = _requests([asdict(r) for r in requests])
    if not_before is not None:
        if not_before.utcoffset() is None or not_before >= expiry:
            raise ValueError("not-before must have a timezone and precede expiry")
        not_before = not_before.astimezone(UTC)
    document = json.dumps(
        {
            "version": "morgan.local-approval.v2" if not_before else "morgan.local-approval.v1",
            **({"not_before": not_before.isoformat()} if not_before else {}),
            "workspace": workspace.provider_id,
            "expires_at": expiry.isoformat(),
            "requests": [asdict(r) for r in checked],
        },
        ensure_ascii=False,
    )
    if len(document.encode("utf-8")) > _MAX_APPROVAL:
        raise ValueError("approval exceeds size limit")
    workspace.publish(".approval.json", document, replace=True)


def _expiry(ttl_seconds: int) -> datetime:
    """Bound new grants without silently extending previously approved work."""
    if not 1 <= ttl_seconds <= 86400:
        raise ValueError("approval lifetime must be 1 to 86400 seconds")
    return datetime.now(UTC) + timedelta(seconds=ttl_seconds)


def approve(
    workspace: NoteWorkspace,
    requests: Sequence[TaskRequest],
    *,
    ttl_seconds: int,
    not_before: datetime | None = None,
) -> None:
    """Explicitly replace all active grants; never derive this operation from planner output."""
    with workspace.locked(approval=True):
        _write_approval(workspace, requests, _expiry(ttl_seconds), not_before)


def approve_occurrences(workspace: NoteWorkspace, occurrences: Sequence[Occurrence]) -> None:
    """Replace grants with the exact finite plan reviewed by the trusted caller."""
    document: dict[str, object] = {
        "version": "morgan.local-approval.v3",
        "workspace": workspace.provider_id,
        "occurrences": [item.document() for item in occurrences],
    }
    checked = _recurring_entries(document)
    now = datetime.now(UTC)
    if not now < checked[-1].expires_at <= now + timedelta(days=7):
        raise ValueError("repeat must end in the future within seven days")
    text = json.dumps(document, ensure_ascii=False)
    if len(text.encode("utf-8")) > _MAX_APPROVAL:
        raise ValueError("approval exceeds size limit")
    with workspace.locked(approval=True):
        workspace.publish(".approval.json", text, replace=True)


def _recurring_entries(raw: dict[str, object]) -> tuple[Occurrence, ...]:
    """Validate exact nonoverlapping occurrence windows and a bounded single-scope worklist."""
    if set(raw) != {"version", "workspace", "occurrences"}:
        raise TaskPermissionDenied("invalid recurring approval fields")
    values = raw["occurrences"]
    if not isinstance(values, list) or not 2 <= len(values) <= 16:
        raise TaskPermissionDenied("repeat requires 2..16 occurrences")
    entries: list[Occurrence] = []
    for value in values:
        if not isinstance(value, dict) or set(value) != {"request", "not_before", "expires_at"}:
            raise TaskPermissionDenied("invalid occurrence fields")
        request = _requests([value["request"]])[0]
        due = datetime.fromisoformat(value["not_before"])
        expiry = datetime.fromisoformat(value["expires_at"])
        if due.utcoffset() is None or expiry.utcoffset() is None or due >= expiry:
            raise TaskPermissionDenied("invalid occurrence window")
        if entries and due < entries[-1].expires_at:
            raise TaskPermissionDenied("occurrence windows overlap or are unordered")
        entries.append(Occurrence(request, due, expiry))
    _requests([asdict(item.request) for item in entries])
    first = entries[0].not_before
    if first is None or entries[-1].expires_at - first > timedelta(days=7):
        raise TaskPermissionDenied("repeat span exceeds seven days")
    _check_repeat_spacing(entries)
    return tuple(entries)


def _check_repeat_spacing(entries: Sequence[Occurrence]) -> None:
    """Reject unbounded frequencies or inconsistent intervals even in edited policies."""
    times = [item.not_before for item in entries if item.not_before is not None]
    gaps = {later - earlier for earlier, later in pairwise(times)}
    if len(gaps) != 1:
        raise TaskPermissionDenied("repeat requires a fixed interval")
    interval = gaps.pop()
    if not timedelta(seconds=60) <= interval <= timedelta(days=1):
        raise TaskPermissionDenied("repeat interval must be 60..86400 seconds")
    if any(item.expires_at - due > interval for item, due in zip(entries, times, strict=True)):
        raise TaskPermissionDenied("repeat delivery window exceeds its interval")


def enqueue(workspace: NoteWorkspace, request: TaskRequest, *, ttl_seconds: int) -> None:
    """Append an exact owner-approved note, preserving prior grants and their earliest expiry.

    Identical resubmission is a no-op; changed input for an existing ID is refused. Capacity
    remains 16 notes in one scope. Expired/malformed policies require explicit replacement.
    """
    with workspace.locked(approval=True):
        expiry = _expiry(ttl_seconds)
        try:
            requests, previous_expiry, not_before = FileApproval(workspace).window()
            if not_before is not None:
                raise TaskPermissionDenied("replace scheduled approval explicitly; cannot append")
        except FileNotFoundError:
            requests = ()
        else:
            if previous_expiry <= datetime.now(UTC):
                raise TaskPermissionDenied("replace the expired approval explicitly")
            for previous in requests:
                if previous.key == request.key:
                    if previous != request:
                        raise TaskConflict("queued task ID already has different input")
                    return
            expiry = min(expiry, previous_expiry)
        _write_approval(workspace, [*requests, request], expiry)


def revoke(workspace: NoteWorkspace) -> None:
    """Remove active authority without deleting journal history, notes, or STOP."""
    with workspace.locked(approval=True):
        with suppress(FileNotFoundError):
            os.unlink(".approval.json", dir_fd=workspace.fd)
        os.fsync(workspace.fd)


def local_status(workspace: NoteWorkspace) -> dict[str, str | bool | int | None]:
    """Observe lifecycle controls without reading note contents or opening the task journal.

    This is a momentary snapshot, not a reservation or proof of completed task delivery.
    """
    active = stopped = False
    try:
        with workspace.locked():
            pass
    except BlockingIOError:
        active = True
    try:
        workspace.check_stop()
    except StopRequested:
        stopped = True
    try:
        entries = FileApproval(workspace).entries()
        requests = tuple(item.request for item in entries)
        expiry, not_before = entries[-1].expires_at, entries[0].not_before
    except FileNotFoundError:
        return {
            "worker_active": active,
            "stop_requested": stopped,
            "approval": "missing",
            "approved_tasks": 0,
            "expires_at": None,
        }
    now = datetime.now(UTC)
    timing = {}
    if len({item.expires_at for item in entries}) > 1:
        future = [item.not_before for item in entries if item.not_before and item.not_before > now]
        timing = {
            "next_due": min(future).isoformat() if future else None,
            "elapsed_windows": sum(item.expires_at <= now for item in entries),
        }
    return {
        **timing,
        "worker_active": active,
        "stop_requested": stopped,
        "approval": "valid" if expiry > datetime.now(UTC) else "expired",
        "approved_tasks": len(requests),
        "expires_at": expiry.isoformat(),
        **({"not_before": not_before.isoformat()} if not_before else {}),
        **({"approval": "scheduled"} if not_before and datetime.now(UTC) < not_before else {}),
    }


class FileApproval:
    """Reload exact grants from the private account-owned policy before every effect."""

    def __init__(self, workspace: NoteWorkspace) -> None:
        """Bind authorization to one explicitly selected workspace."""
        self.workspace = workspace

    def snapshot(self) -> tuple[tuple[TaskRequest, ...], datetime]:
        """Read exact approved requests and expiry, including work not yet due."""
        requests, expiry, _ = self.window()
        return requests, expiry

    def window(self) -> tuple[tuple[TaskRequest, ...], datetime, datetime | None]:
        """Validate legacy immediate grants or an explicit timezone-aware delivery window."""
        entries = self.entries()
        return (
            tuple(item.request for item in entries),
            entries[-1].expires_at,
            entries[0].not_before,
        )

    def entries(self) -> tuple[Occurrence, ...]:
        """Read one immutable policy snapshot; legacy grants share one window."""
        raw = json.loads(self.workspace.read(".approval.json", _MAX_APPROVAL))
        if isinstance(raw, dict) and raw.get("version") == "morgan.local-approval.v3":
            if raw.get("workspace") != self.workspace.provider_id:
                raise TaskPermissionDenied("approval does not belong to this workspace")
            return _recurring_entries(raw)
        fields = {"version", "workspace", "expires_at", "requests"}
        if not isinstance(raw, dict):
            raise TaskPermissionDenied("invalid approval")
        scheduled = raw.get("version") == "morgan.local-approval.v2"
        if scheduled:
            fields.add("not_before")
        if (
            set(raw) != fields
            or raw["version"] not in ("morgan.local-approval.v1", "morgan.local-approval.v2")
            or raw["workspace"] != self.workspace.provider_id
        ):
            raise TaskPermissionDenied("approval does not belong to this workspace")
        expiry = datetime.fromisoformat(raw["expires_at"])
        if expiry.utcoffset() is None:
            raise TaskPermissionDenied("approval lacks a timezone")
        not_before = datetime.fromisoformat(raw["not_before"]) if scheduled else None
        if not_before is not None and (not_before.utcoffset() is None or not_before >= expiry):
            raise TaskPermissionDenied("invalid approval delivery window")
        return tuple(
            Occurrence(request, not_before, expiry) for request in _requests(raw["requests"])
        )

    def load(self) -> tuple[tuple[TaskRequest, ...], TaskPermissions]:
        """Fail closed on STOP, expiry, malformed policy, or another workspace's approval."""
        self.workspace.check_stop()
        try:
            entries = self.entries()
        except FileNotFoundError:
            return (), TaskPermissions()
        now = datetime.now(UTC)
        if entries[-1].expires_at <= now:
            raise TaskPermissionDenied("approval has expired")
        permissions = TaskPermissions()
        ready = []
        for item in entries:
            if item.expires_at > now and (item.not_before is None or item.not_before <= now):
                permissions.grant(TaskPermit(item.request, "local-account-file", item.expires_at))
                ready.append(item.request)
        return tuple(ready), permissions

    def check(self, task: Task) -> None:
        """Re-read the policy so removal or replacement revokes future effects."""
        _, permissions = self.load()
        permissions.check(task)


class LocalNoteAdapter:
    """Immutable Markdown files are the actual effect and the lookup evidence."""

    def __init__(self, workspace: NoteWorkspace) -> None:
        """Bind all effects to the pinned private directory."""
        self.workspace = workspace
        self.provider_id = workspace.provider_id

    def filename(self, request: ReceiptRequest) -> str:
        """Reject foreign namespaces and unsafe provider keys before filesystem access."""
        if request.provider_id != self.provider_id or not re.fullmatch(
            "[0-9a-f]{64}", request.idempotency_key
        ):
            raise ReceiptMismatch("invalid local note identity")
        return f"note-{request.idempotency_key}.md"

    async def lookup(self, request: ReceiptRequest) -> TaskReceipt | None:
        """Read the actual note and bind its contents to the complete expected specification."""
        name = self.filename(request)
        try:
            text = self.workspace.read(name, 16384)
        except FileNotFoundError:
            return None
        candidate = Task(request.key, ACTION, text, "running", request.attempt_id, False, None)
        if receipt_request(candidate, provider_id=self.provider_id) != request:
            raise ReceiptMismatch("existing note does not match the approved input")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return TaskReceipt(request, digest, json.dumps({"file": name, "sha256": digest}))

    async def execute(self, task: Task, control: TaskControl) -> str:
        """Check authority immediately before atomic publication; never overwrite a note."""
        if task.action != ACTION:
            raise ValueError("unsupported local action")
        request = receipt_request(task, provider_id=self.provider_id)
        control.check_ready()
        with suppress(FileExistsError):
            self.workspace.publish(self.filename(request), task.payload)
        receipt = await self.lookup(request)
        if receipt is None:
            raise ReceiptMismatch("published note disappeared")
        return receipt.result


@dataclass(frozen=True)
class RunLimits:
    """Finite invocation limits; filesystem calls and timeouts remain cooperative."""

    max_actions: int = 1
    max_cycles: int = 1
    seconds: float = 10
    poll_seconds: float = 1

    def __post_init__(self) -> None:
        """Reject unbounded, nonfinite, and excessively aggressive polling requests."""
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (self.max_actions, self.max_cycles)
        ):
            raise ValueError("action and cycle limits require integers")
        if not 1 <= self.max_actions <= 16 or not 1 <= self.max_cycles <= 60:
            raise ValueError("limits require 1..16 actions and 1..60 cycles")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (self.seconds, self.poll_seconds)
        ):
            raise ValueError("runtime and polling limits require numeric durations")
        if not 0 < self.seconds <= 3600 or not 0.05 <= self.poll_seconds <= 60:
            raise ValueError("runtime must be <=3600s; polling interval must be 0.05..60s")


@dataclass(frozen=True)
class LocalRun:
    """Counts for this invocation, without exposing note contents."""

    reason: str
    actions: int
    recovered: int


async def _recover_local_attempt(
    journal: TaskJournal, task: Task, access: ReceiptAccess, timeout_seconds: float
) -> bool:
    """Fence under the caller's worker lock and look up once, without repeating the effect."""
    if task.attempt_id is None:
        raise TaskConflict("interrupted local task lacks an attempt ID")
    if task.status == "running":
        journal.mark_unknown(task.key, attempt_id=task.attempt_id)
    result = await reconcile_task(
        journal,
        task.key,
        expected_attempt_id=task.attempt_id,
        access=access,
        timeout_seconds=min(60, timeout_seconds),
    )
    return result.outcome != "unresolved"


def _has_dormant_uncertainty(
    policy: FileApproval, journal: TaskJournal, ready: Sequence[TaskRequest]
) -> bool:
    """Do not advance a series past an unresolved attempt outside its current window."""
    if not ready:
        return False
    active = {request.key for request in ready}
    for item in policy.entries():
        task = journal.get(item.request.key)
        if task and task.key not in active and task.status in ("running", "outcome_unknown"):
            return True
    return False


async def _work(
    workspace: NoteWorkspace, journal: TaskJournal, limits: RunLimits, observation: RunObservation
) -> LocalRun:
    """Execute bounded current approvals and reconcile interrupted attempts without replay."""
    policy = FileApproval(workspace)
    adapter = LocalNoteAdapter(workspace)
    deadline = asyncio.get_running_loop().time() + limits.seconds
    actions = recovered = 0
    try:
        for cycle in range(limits.max_cycles):
            observation.progress("polling", actions, recovered)
            workspace.check_stop()
            if asyncio.get_running_loop().time() >= deadline:
                return LocalRun("deadline", actions, recovered)
            requests, _ = policy.load()
            if _has_dormant_uncertainty(policy, journal, requests):
                return LocalRun("needs_reconciliation", actions, recovered)
            tasks = journal.create_many(requests) if requests else ()
            for task in tasks:
                workspace.check_stop()
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return LocalRun("deadline", actions, recovered)
                if task.status in ("running", "outcome_unknown"):
                    observation.progress("reconciling", actions, recovered)
                    if not await _recover_local_attempt(
                        journal, task, ReceiptAccess(adapter, policy.check), remaining
                    ):
                        return LocalRun("needs_reconciliation", actions, recovered)
                    recovered += 1
                    continue
                if task.status == "succeeded":
                    continue
                if task.status != "pending":
                    return LocalRun("blocked", actions, recovered)
                if actions >= limits.max_actions:
                    return LocalRun("action_limit", actions, recovered)
                policy.check(task)
                actions += 1
                observation.progress("dispatching", actions, recovered)
                await run_task(
                    journal,
                    task.key,
                    handlers={ACTION: adapter.execute},
                    timeout_seconds=remaining,
                    authorize=policy.check,
                )
            if cycle + 1 < limits.max_cycles:
                await asyncio.sleep(
                    min(limits.poll_seconds, max(0, deadline - asyncio.get_running_loop().time()))
                )
        return LocalRun("cycle_limit", actions, recovered)
    except StopRequested:
        return LocalRun("stopped", actions, recovered)
    except TaskPermissionDenied:
        return LocalRun("permission_denied", actions, recovered)


async def run_local(workspace: NoteWorkspace, limits: RunLimits = RunLimits()) -> LocalRun:
    """Hold exclusive ownership through execution/recovery, then close the isolated journal."""
    with workspace.locked():
        observation = RunObservation(workspace, asdict(limits))
        try:
            journal = workspace.journal()
            try:
                result = await _work(workspace, journal, limits, observation)
            finally:
                journal.close()
        except BaseException as exc:
            # A diagnostic write failure must not mask the original execution/storage error.
            with suppress(OSError):
                observation.failed(exc)
            raise
        observation.finished(result.reason, result.actions, result.recovered)
        return result
