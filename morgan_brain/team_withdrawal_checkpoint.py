"""Private retained operator checkpoint; neither an authority journal nor a serving gate."""

from __future__ import annotations

import json
import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

try:
    from morgan_brain.posix_locks import fcntl
except ImportError:  # keep the optional module importable off POSIX
    fcntl = None  # type: ignore[assignment]

MAX_BYTES = 1024 * 1024
MAX_SCOPES = 128
MAX_RECEIPTS = 512
_STATE = "retained.json"
_LOCK = "retained.lock"
_Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
_ScopeId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
_Identity = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class Anchor(_Strict):
    generation: int = Field(ge=0, le=MAX_RECEIPTS)
    head: _Digest


class JournalObservation(_Strict):
    """Scope-bound assertion from a trusted journal verifier, not a proof by itself."""

    scope: WithdrawalScope
    anchor: Anchor


class ReviewedIntent(_Strict):
    """Exact reviewed metadata; the operator independently verifies its source and journal."""

    scope: WithdrawalScope
    receipt_id: _Identity
    record_id: _Identity
    declaration_sha256: _Digest
    content_sha256: _Digest
    prior: Anchor
    next_anchor: Anchor


class Pending(_Strict):
    intent: ReviewedIntent
    phase: Literal["prepared", "advanced"]


class Receipt(_Strict):
    """Historical receipt outcome, never proof of current policy or service admission."""

    intent: ReviewedIntent
    phase: Literal["prepared", "advanced", "acknowledged"]


class ScopeCheckpoint(_Strict):
    initial: Anchor
    current: Anchor
    retired: bool = False
    pending: Pending | None = None
    completed: tuple[ReviewedIntent, ...] = Field(default=(), max_length=MAX_RECEIPTS)


class _Registry(_Strict):
    version: Literal[1] = 1
    deployment: _ScopeId
    scopes: dict[_ScopeId, ScopeCheckpoint] = Field(default_factory=dict, max_length=MAX_SCOPES)


def _refuse() -> WithdrawalConflict:
    return WithdrawalConflict("Retained withdrawal checkpoint unavailable or inconsistent.")


def _observed(scope: WithdrawalScope, observed: JournalObservation) -> Anchor:
    observed = JournalObservation.model_validate(observed)
    if observed.scope != scope:
        raise _refuse()
    return observed.anchor


def _checked_intent(intent: ReviewedIntent, scope: WithdrawalScope, prior: Anchor) -> None:
    if (
        intent.scope != scope
        or intent.prior != prior
        or intent.next_anchor.generation != prior.generation + 1
        or intent.next_anchor.head == prior.head
    ):
        raise _refuse()


def _validate(registry: _Registry) -> None:
    receipts: set[str] = set()
    for key, entry in registry.scopes.items():
        scope = WithdrawalScope(deployment=registry.deployment, space_id=key)
        current = entry.initial
        if current.generation != 0 or (entry.retired and entry.pending is not None):
            raise _refuse()
        for intent in entry.completed:
            _checked_intent(intent, scope, current)
            if intent.receipt_id in receipts:
                raise _refuse()
            receipts.add(intent.receipt_id)
            current = intent.next_anchor
        if entry.pending is not None:
            intent = entry.pending.intent
            _checked_intent(intent, scope, current)
            if intent.receipt_id in receipts:
                raise _refuse()
            receipts.add(intent.receipt_id)
            if entry.pending.phase == "advanced":
                current = intent.next_anchor
        if entry.current != current or len(receipts) > MAX_RECEIPTS:
            raise _refuse()


def _encoded(registry: _Registry) -> bytes:
    registry = _Registry.model_validate(registry)
    _validate(registry)
    raw = json.dumps(registry.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    data = raw.encode("utf-8")
    if len(data) > MAX_BYTES:
        raise _refuse()
    return data


def _private(info: os.stat_result, *, directory: bool = False) -> None:
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise _refuse()
    if not directory and info.st_nlink != 1:
        raise _refuse()


def _same(a: os.stat_result, b: os.stat_result) -> bool:
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _open_file(directory: int, name: str, flags: int) -> int:
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
    try:
        _private(os.fstat(fd))
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read(directory: int) -> _Registry:
    fd = _open_file(directory, _STATE, os.O_RDONLY)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if info.st_size > MAX_BYTES:
            raise _refuse()
        data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or not _same(
            info, os.stat(_STATE, dir_fd=directory, follow_symlinks=False)
        ):
            raise _refuse()
    # Canonical byte equality also rejects duplicate JSON keys and unknown representations.
    registry = _Registry.model_validate_json(data)
    if data != _encoded(registry):
        raise _refuse()
    return registry


def _write(directory: int, registry: _Registry) -> None:
    data = _encoded(registry)
    temporary = ".pending-" + secrets.token_hex(16)
    fd = _open_file(directory, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, _STATE, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)


def _replace(registry: _Registry, scope: WithdrawalScope, entry: ScopeCheckpoint) -> None:
    registry.scopes[scope.space_id] = entry


class RetainedCheckpoint:
    """One explicitly provisioned deployment registry, outside journal/content restore.

    Filesystem authority is trusted. The caller chooses and independently protects
    the retention domain and verifies all journal observations. No agent/serving
    adapter uses this primitive.
    """

    def __init__(self, root: Path, deployment: str) -> None:
        self._root = root
        self._deployment = deployment
        with self._locked():
            # Provisioning may have stopped after creating the private directory
            # but before flushing its parent. Reopen must not skip that boundary.
            parent = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)

    @classmethod
    def provision(cls, root: Path, deployment: str) -> RetainedCheckpoint:
        """Create only a NEW private directory; never recover by provisioning again."""
        registry = _Registry(deployment=deployment)
        if os.name != "posix" or fcntl is None or not root.is_absolute():
            raise _refuse()
        try:
            if root.parent != root.parent.resolve():
                raise _refuse()
            root.mkdir(mode=0o700)
            directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                _private(os.fstat(directory), directory=True)
                os.close(_open_file(directory, _LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
                _write(directory, registry)
            finally:
                os.close(directory)
            parent = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        except (OSError, ValueError, ValidationError, RecursionError):
            raise _refuse() from None
        return cls(root, deployment)

    @contextmanager
    def _locked(self) -> Iterator[tuple[int, _Registry]]:
        if os.name != "posix" or fcntl is None or not self._root.is_absolute():
            raise _refuse()
        try:
            if self._root != self._root.resolve():
                raise _refuse()
            directory = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                _private(os.fstat(directory), directory=True)
                lock = _open_file(directory, _LOCK, os.O_RDWR)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    registry = _read(directory)
                    if registry.deployment != self._deployment:
                        raise _refuse()
                    yield directory, registry
                    if not _same(os.fstat(directory), self._root.lstat()) or not _same(
                        os.fstat(lock), os.stat(_LOCK, dir_fd=directory, follow_symlinks=False)
                    ):
                        raise _refuse()
                finally:
                    os.close(lock)
            finally:
                os.close(directory)
        except (OSError, ValueError, ValidationError, RecursionError):
            raise _refuse() from None

    def _entry(self, registry: _Registry, scope: WithdrawalScope) -> ScopeCheckpoint:
        if scope.deployment != self._deployment or scope.space_id not in registry.scopes:
            raise _refuse()
        return registry.scopes[scope.space_id]

    def enroll(self, scope: WithdrawalScope, *, initial: JournalObservation) -> None:
        scope = WithdrawalScope.model_validate(scope)
        anchor = _observed(scope, initial)
        with self._locked() as (directory, registry):
            if (
                scope.deployment != self._deployment
                or anchor.generation != 0
                or scope.space_id in registry.scopes
            ):
                raise _refuse()
            _replace(registry, scope, ScopeCheckpoint(initial=anchor, current=anchor))
            _write(directory, registry)

    def inspect(self, scope: WithdrawalScope) -> ScopeCheckpoint:
        scope = WithdrawalScope.model_validate(scope)
        with self._locked() as (_, registry):
            return self._entry(registry, scope)

    def verify(self, scope: WithdrawalScope, *, observed: JournalObservation) -> Anchor:
        """Check current independent state against a trusted journal observation."""
        scope = WithdrawalScope.model_validate(scope)
        anchor = _observed(scope, observed)
        with self._locked() as (directory, registry):
            entry = self._entry(registry, scope)
            if entry.retired or entry.pending is not None or entry.current != anchor:
                raise _refuse()
            # A prior process may have exited after replace but before directory
            # fsync. Re-establish that durability boundary before reconciliation.
            os.fsync(directory)
            return entry.current

    def retire(self, scope: WithdrawalScope, *, observed: JournalObservation) -> None:
        scope = WithdrawalScope.model_validate(scope)
        anchor = _observed(scope, observed)
        with self._locked() as (directory, registry):
            entry = self._entry(registry, scope)
            if entry.pending is not None or entry.current != anchor:
                raise _refuse()
            if entry.retired:
                os.fsync(directory)
                return
            _replace(registry, scope, entry.model_copy(update={"retired": True}))
            _write(directory, registry)

    @staticmethod
    def _receipt(registry: _Registry, intent: ReviewedIntent) -> Receipt | None:
        for entry in registry.scopes.values():
            for completed in entry.completed:
                if completed.receipt_id == intent.receipt_id:
                    if completed != intent:
                        raise _refuse()
                    return Receipt(intent=intent, phase="acknowledged")
            if entry.pending is not None and entry.pending.intent.receipt_id == intent.receipt_id:
                if entry.pending.intent != intent:
                    raise _refuse()
                return Receipt(intent=intent, phase=entry.pending.phase)
        return None

    def prepare(self, intent: ReviewedIntent, *, observed: JournalObservation) -> Receipt:
        intent = ReviewedIntent.model_validate(intent)
        anchor = _observed(intent.scope, observed)
        with self._locked() as (directory, registry):
            entry = self._entry(registry, intent.scope)
            if entry.retired:
                raise _refuse()
            if (prior := self._receipt(registry, intent)) is not None:
                if prior.phase == "acknowledged":
                    if entry.pending is not None or anchor != entry.current:
                        raise _refuse()
                elif prior.phase == "advanced":
                    if anchor != intent.next_anchor:
                        raise _refuse()
                elif anchor not in (intent.prior, intent.next_anchor):
                    raise _refuse()
                os.fsync(directory)
                return prior
            if entry.pending is not None or anchor != entry.current:
                raise _refuse()
            _checked_intent(intent, intent.scope, entry.current)
            pending = Pending(intent=intent, phase="prepared")
            _replace(registry, intent.scope, entry.model_copy(update={"pending": pending}))
            _write(directory, registry)
            return Receipt(intent=intent, phase="prepared")

    def advance(self, intent: ReviewedIntent, *, observed: JournalObservation) -> Receipt:
        return self._finish(intent, observed, acknowledge=False)

    def acknowledge(self, intent: ReviewedIntent, *, observed: JournalObservation) -> Receipt:
        return self._finish(intent, observed, acknowledge=True)

    def _finish(
        self, intent: ReviewedIntent, observed: JournalObservation, *, acknowledge: bool
    ) -> Receipt:
        intent = ReviewedIntent.model_validate(intent)
        anchor = _observed(intent.scope, observed)
        with self._locked() as (directory, registry):
            entry = self._entry(registry, intent.scope)
            receipt = self._receipt(registry, intent)
            if entry.retired or receipt is None:
                raise _refuse()
            if receipt.phase == "acknowledged":
                if anchor != entry.current or entry.pending is not None:
                    raise _refuse()
                os.fsync(directory)
                return receipt
            if anchor != intent.next_anchor:
                raise _refuse()
            if acknowledge:
                if receipt.phase != "advanced":
                    raise _refuse()
                updated = entry.model_copy(
                    update={"pending": None, "completed": (*entry.completed, intent)}
                )
                result = Receipt(intent=intent, phase="acknowledged")
            else:
                if receipt.phase == "advanced":
                    os.fsync(directory)
                    return receipt
                updated = entry.model_copy(
                    update={
                        "current": intent.next_anchor,
                        "pending": Pending(intent=intent, phase="advanced"),
                    }
                )
                result = Receipt(intent=intent, phase="advanced")
            _replace(registry, intent.scope, updated)
            _write(directory, registry)
            return result
