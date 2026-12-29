"""Synthetic operator checkpoint tests; no team serving or actual authority."""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from morgan_brain import team_withdrawal_checkpoint as retained
from morgan_brain.team_withdrawal_checkpoint import (
    Anchor,
    JournalObservation,
    RetainedCheckpoint,
    ReviewedIntent,
)
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

pytestmark = pytest.mark.skipif(os.name != "posix", reason="private POSIX checkpoint")
DEPLOYMENT = "a" * 32
A = WithdrawalScope(deployment=DEPLOYMENT, space_id="b" * 32)
B = WithdrawalScope(deployment=DEPLOYMENT, space_id="c" * 32)
START = Anchor(generation=0, head="0" * 64)
SECOND = Anchor(generation=1, head="1" * 64)
THIRD = Anchor(generation=2, head="2" * 64)


def obs(anchor: Anchor = START, scope: WithdrawalScope = A) -> JournalObservation:
    return JournalObservation(scope=scope, anchor=anchor)


def intent(
    scope: WithdrawalScope = A,
    *,
    receipt: str = "first",
    prior: Anchor = START,
    next_anchor: Anchor = SECOND,
) -> ReviewedIntent:
    return ReviewedIntent(
        scope=scope,
        receipt_id=receipt,
        record_id="record-a",
        declaration_sha256="d" * 64,
        content_sha256="e" * 64,
        prior=prior,
        next_anchor=next_anchor,
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "retained"
    operator = RetainedCheckpoint.provision(path, DEPLOYMENT)
    operator.enroll(A, initial=obs())
    operator.enroll(B, initial=obs(scope=B))
    return path


def test_durable_phases_and_unrelated_scope(root: Path) -> None:
    checkpoint = RetainedCheckpoint(root, DEPLOYMENT)
    assert checkpoint.verify(A, observed=obs()) == START
    assert checkpoint.prepare(intent(), observed=obs()).phase == "prepared"
    checkpoint = RetainedCheckpoint(root, DEPLOYMENT)
    assert checkpoint.inspect(A).pending is not None
    with pytest.raises(WithdrawalConflict):
        checkpoint.verify(A, observed=obs())
    with pytest.raises(WithdrawalConflict):
        checkpoint.advance(intent(), observed=obs())
    with pytest.raises(WithdrawalConflict):
        checkpoint.acknowledge(intent(), observed=obs(SECOND))
    assert checkpoint.verify(B, observed=obs(scope=B)) == START
    assert checkpoint.advance(intent(), observed=obs(SECOND)).phase == "advanced"
    checkpoint = RetainedCheckpoint(root, DEPLOYMENT)
    with pytest.raises(WithdrawalConflict):
        checkpoint.verify(A, observed=obs(SECOND))
    assert checkpoint.advance(intent(), observed=obs(SECOND)).phase == "advanced"
    with pytest.raises(WithdrawalConflict):
        checkpoint.acknowledge(intent(), observed=obs())
    assert checkpoint.acknowledge(intent(), observed=obs(SECOND)).phase == "acknowledged"
    checkpoint = RetainedCheckpoint(root, DEPLOYMENT)
    assert checkpoint.verify(A, observed=obs(SECOND)) == SECOND
    assert checkpoint.verify(B, observed=obs(scope=B)) == START
    with pytest.raises(WithdrawalConflict):
        checkpoint.verify(A, observed=obs())


def test_receipt_replay_is_exact_and_cannot_rewind(root: Path) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    first = intent()
    c.prepare(first, observed=obs())
    for bad in (
        first.model_copy(update={"record_id": "another"}),
        first.model_copy(update={"content_sha256": "f" * 64}),
        first.model_copy(update={"declaration_sha256": "f" * 64}),
        intent(B),
        first.model_copy(update={"next_anchor": THIRD}),
    ):
        with pytest.raises(WithdrawalConflict):
            c.prepare(bad, observed=obs(scope=bad.scope))
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(receipt="different"), observed=obs())
    c.advance(first, observed=obs(SECOND))
    c.acknowledge(first, observed=obs(SECOND))
    second = intent(receipt="second", prior=SECOND, next_anchor=THIRD)
    c.prepare(second, observed=obs(SECOND))
    with pytest.raises(WithdrawalConflict):
        c.acknowledge(first, observed=obs(SECOND))
    c.advance(second, observed=obs(THIRD))
    c.acknowledge(second, observed=obs(THIRD))
    assert c.prepare(first, observed=obs(THIRD)).phase == "acknowledged"
    assert c.acknowledge(first, observed=obs(THIRD)).phase == "acknowledged"
    with pytest.raises(WithdrawalConflict):
        c.acknowledge(first, observed=obs(SECOND))
    assert c.verify(A, observed=obs(THIRD)) == THIRD
    assert len(c.inspect(A).completed) == 2


def test_missing_and_retired_incarnation_never_reenroll(root: Path) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    c.retire(A, observed=obs())
    c.retire(A, observed=obs())  # same terminal observation reconciles, never re-enrolls
    with pytest.raises(WithdrawalConflict):
        c.enroll(A, initial=obs())
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=obs())
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs())
    assert c.verify(B, observed=obs(scope=B)) == START
    with pytest.raises(WithdrawalConflict):
        RetainedCheckpoint.provision(root, DEPLOYMENT)
    (root / "retained.json").unlink()
    with pytest.raises(WithdrawalConflict):
        RetainedCheckpoint(root, DEPLOYMENT)
    with pytest.raises(WithdrawalConflict):
        RetainedCheckpoint.provision(root, DEPLOYMENT)
    assert not (root / "retained.json").exists()


def test_foreign_and_invalid_scope_refused(root: Path) -> None:
    with pytest.raises(WithdrawalConflict):
        RetainedCheckpoint(root, "z" * 32)
    c = RetainedCheckpoint(root, DEPLOYMENT)
    other = WithdrawalScope(deployment="f" * 32, space_id=A.space_id)
    with pytest.raises(WithdrawalConflict):
        c.enroll(other, initial=obs(scope=other))
    with pytest.raises(WithdrawalConflict):
        c.inspect(other)
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(prior=SECOND, next_anchor=THIRD), observed=obs())
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(next_anchor=Anchor(generation=1, head=START.head)), observed=obs())


def test_old_journal_and_checkpoint_copy_mismatch(root: Path, tmp_path: Path) -> None:
    # Represent externally verified journal observations with fictional anchors.
    # This is not a test of a real independent retention service.
    old = tmp_path / "old"
    shutil.copytree(root, old)
    c = RetainedCheckpoint(root, DEPLOYMENT)
    c.prepare(intent(), observed=obs())
    c.advance(intent(), observed=obs(SECOND))
    c.acknowledge(intent(), observed=obs(SECOND))
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=obs())
    with pytest.raises(WithdrawalConflict):
        RetainedCheckpoint(old, DEPLOYMENT).verify(A, observed=obs(SECOND))
    # Joint rollback is outside the guarantee: it must not be described as detected.
    assert RetainedCheckpoint(old, DEPLOYMENT).verify(A, observed=obs()) == START
    assert c.verify(B, observed=obs(scope=B)) == START


@pytest.mark.parametrize(
    "damage", ["oversize", "duplicate", "noncanonical", "chain", "mode", "fifo", "symlink"]
)
def test_invalid_retained_file_fails_closed(
    root: Path, damage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "retained.json"
    data = path.read_bytes()
    if damage == "oversize":
        path.write_bytes(b"x" * (retained.MAX_BYTES + 1))
    elif damage == "duplicate":
        path.write_bytes(b'{"version":1,' + data[1:])
    elif damage == "noncanonical":
        path.write_bytes(data + b"\n")
    elif damage == "chain":
        payload = json.loads(data)
        payload["scopes"][A.space_id]["current"]["generation"] = 1
        path.write_bytes(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    elif damage == "mode":
        path.chmod(0o644)
    elif damage == "fifo":
        path.unlink()
        os.mkfifo(path, 0o600)
        original = os.open

        def safe_open(name: str, flags: int, *args: object, **kwargs: object) -> int:
            if name == "retained.json":
                assert flags & os.O_NONBLOCK, "refuse FIFO without blocking the test"
            return original(name, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", safe_open)
    else:
        other = root / "other"
        path.rename(other)
        path.symlink_to(other)
    with pytest.raises(WithdrawalConflict):
        RetainedCheckpoint(root, DEPLOYMENT)


def test_scope_and_receipt_budget_fail_without_mutation(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    before = (root / "retained.json").read_bytes()
    monkeypatch.setattr(retained, "MAX_RECEIPTS", 0)
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs())
    assert (root / "retained.json").read_bytes() == before
    monkeypatch.setattr(retained, "MAX_BYTES", len(before))
    with pytest.raises(WithdrawalConflict):
        c.enroll(
            WithdrawalScope(deployment=DEPLOYMENT, space_id="d" * 32),
            initial=obs(scope=WithdrawalScope(deployment=DEPLOYMENT, space_id="d" * 32)),
        )
    assert (root / "retained.json").read_bytes() == before


def _crash_phase(root: Path, operation: str, after_replace: bool) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    original = os.replace

    def crash(*args: object, **kwargs: object) -> None:
        if after_replace:
            original(*args, **kwargs)
        os._exit(73)

    os.replace = crash  # type: ignore[assignment]
    if operation == "prepare":
        c.prepare(intent(), observed=obs())
    elif operation == "advance":
        c.advance(intent(), observed=obs(SECOND))
    else:
        c.acknowledge(intent(), observed=obs(SECOND))
    os._exit(99)


@pytest.mark.parametrize("operation", ["prepare", "advance", "acknowledge"])
@pytest.mark.parametrize("after_replace", [False, True])
def test_process_crash_before_or_after_atomic_replace(
    root: Path, operation: str, after_replace: bool
) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    if operation != "prepare":
        c.prepare(intent(), observed=obs())
    if operation == "acknowledge":
        c.advance(intent(), observed=obs(SECOND))
    proc = multiprocessing.get_context("fork").Process(
        target=_crash_phase, args=(root, operation, after_replace)
    )
    proc.start()
    proc.join(5)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail("checkpoint crash probe timed out")
    assert proc.exitcode == 73
    c = RetainedCheckpoint(root, DEPLOYMENT)
    entry = c.inspect(A)
    if operation == "prepare":
        assert (entry.pending is not None) == after_replace
        assert c.prepare(intent(), observed=obs()).phase == "prepared"
    elif operation == "advance":
        assert entry.pending is not None
        assert entry.pending.phase == ("advanced" if after_replace else "prepared")
        assert c.advance(intent(), observed=obs(SECOND)).phase == "advanced"
    else:
        assert (entry.pending is None) == after_replace
        assert c.acknowledge(intent(), observed=obs(SECOND)).phase == "acknowledged"
    assert c.verify(B, observed=obs(scope=B)) == START


def _hold_lock(
    root: Path, ready: multiprocessing.synchronize.Event, release: multiprocessing.synchronize.Event
) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    with c._locked():
        ready.set()
        release.wait(5)


def test_concurrent_process_fails_closed_and_retries(root: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    ready, release = ctx.Event(), ctx.Event()
    c = RetainedCheckpoint(root, DEPLOYMENT)
    proc = ctx.Process(target=_hold_lock, args=(root, ready, release))
    proc.start()
    try:
        assert ready.wait(5)
        with pytest.raises(WithdrawalConflict):
            c.prepare(intent(), observed=obs())
    finally:
        release.set()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
    assert proc.exitcode == 0
    assert c.prepare(intent(), observed=obs()).phase == "prepared"


def test_identical_anchor_in_another_scope_is_not_an_observation(root: Path) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=obs(scope=B))
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs(scope=B))
    c.prepare(intent(), observed=obs())
    with pytest.raises(WithdrawalConflict):
        c.advance(intent(), observed=obs(SECOND, B))
    c.advance(intent(), observed=obs(SECOND))
    with pytest.raises(WithdrawalConflict):
        c.acknowledge(intent(), observed=obs(SECOND, B))
    c.acknowledge(intent(), observed=obs(SECOND))
    with pytest.raises(WithdrawalConflict):
        c.retire(A, observed=obs(SECOND, B))
    assert c.verify(B, observed=obs(scope=B)) == START


def test_prepare_requires_current_observation_and_recovery_is_exact(root: Path) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs(SECOND))
    assert c.inspect(A).pending is None
    c.prepare(intent(), observed=obs())
    # The journal can be one committed append ahead after a lost acknowledgement.
    assert c.prepare(intent(), observed=obs(SECOND)).phase == "prepared"
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs(THIRD))
    c.advance(intent(), observed=obs(SECOND))
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs())
    c.acknowledge(intent(), observed=obs(SECOND))
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs())
    assert c.prepare(intent(), observed=obs(SECOND)).phase == "acknowledged"


def test_exact_global_scope_cap(root: Path) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    for number in range(retained.MAX_SCOPES - 2):
        scope = WithdrawalScope(deployment=DEPLOYMENT, space_id=f"{number:032x}")
        c.enroll(scope, initial=obs(scope=scope))
    before = (root / "retained.json").read_bytes()
    over = WithdrawalScope(deployment=DEPLOYMENT, space_id="f" * 32)
    with pytest.raises(WithdrawalConflict):
        c.enroll(over, initial=obs(scope=over))
    assert (root / "retained.json").read_bytes() == before


def test_directory_flush_failure_and_safe_idempotent_reconciliation(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    original = os.fsync

    def fail_directory(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("synthetic flush failure")
        original(fd)

    monkeypatch.setattr(os, "fsync", fail_directory)
    # The state can have been replaced, even though durable acknowledgement failed.
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs())
    assert c.inspect(A).pending is not None
    with pytest.raises(WithdrawalConflict):
        c.prepare(intent(), observed=obs())
    monkeypatch.setattr(os, "fsync", original)
    assert c.prepare(intent(), observed=obs()).phase == "prepared"
    c.advance(intent(), observed=obs(SECOND))
    monkeypatch.setattr(os, "fsync", fail_directory)
    with pytest.raises(WithdrawalConflict):
        c.acknowledge(intent(), observed=obs(SECOND))
    assert c.inspect(A).pending is None
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=obs(SECOND))
    with pytest.raises(WithdrawalConflict):
        c.acknowledge(intent(), observed=obs(SECOND))
    monkeypatch.setattr(os, "fsync", original)
    assert c.acknowledge(intent(), observed=obs(SECOND)).phase == "acknowledged"
    assert c.verify(A, observed=obs(SECOND)) == SECOND


@pytest.mark.parametrize("damage", ["missing-lock", "shared-directory", "hardlink"])
def test_private_storage_metadata_refuses(root: Path, damage: str) -> None:
    if damage == "missing-lock":
        (root / "retained.lock").unlink()
    elif damage == "shared-directory":
        root.chmod(0o755)
    else:
        os.link(root / "retained.json", root / "another-link")
    with pytest.raises(WithdrawalConflict):
        RetainedCheckpoint(root, DEPLOYMENT)


def test_shared_posix_seam_unavailable_refuses_without_creating_state(tmp_path: Path) -> None:
    # A fresh interpreter simulates the shared seam's ImportError without altering
    # the actual platform or the parent's imported modules.
    script = """
import sys
from pathlib import Path
sys.modules["morgan_brain.posix_locks"] = None
from morgan_brain.team_withdrawal_checkpoint import RetainedCheckpoint, fcntl
from morgan_brain.team_withdrawal_types import WithdrawalConflict
assert fcntl is None
root = Path(sys.argv[1])
for operation in (
    lambda: RetainedCheckpoint.provision(root, "a" * 32),
    lambda: RetainedCheckpoint(root, "a" * 32),
):
    try:
        operation()
    except WithdrawalConflict:
        pass
    else:
        raise AssertionError("unsupported platform accepted")
assert not root.exists()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "unavailable")],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_uncertain_enrollment_requires_exact_genesis_verification(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = RetainedCheckpoint(root, DEPLOYMENT)
    scope = WithdrawalScope(deployment=DEPLOYMENT, space_id="d" * 32)
    original = os.fsync

    def fail_directory(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("synthetic enrollment flush failure")
        original(fd)

    monkeypatch.setattr(os, "fsync", fail_directory)
    with pytest.raises(WithdrawalConflict):
        c.enroll(scope, initial=obs(scope=scope))
    assert c.inspect(scope).current == START
    persisted = (root / "retained.json").read_bytes()
    with pytest.raises(WithdrawalConflict):
        c.enroll(scope, initial=obs(scope=scope))
    with pytest.raises(WithdrawalConflict):
        c.verify(scope, observed=obs(scope=scope))

    flushes = []

    def flush(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            flushes.append(fd)
        original(fd)

    monkeypatch.setattr(os, "fsync", flush)
    with pytest.raises(WithdrawalConflict):
        c.enroll(scope, initial=obs(scope=scope))
    with pytest.raises(WithdrawalConflict):
        c.verify(scope, observed=obs(SECOND, scope))
    with pytest.raises(WithdrawalConflict):
        c.verify(scope, observed=obs(Anchor(generation=0, head="f" * 64), scope))
    with pytest.raises(WithdrawalConflict):
        c.verify(scope, observed=obs(scope=A))
    assert not flushes
    assert c.verify(scope, observed=obs(scope=scope)) == START
    assert len(flushes) == 1
    assert (root / "retained.json").read_bytes() == persisted
    assert c.verify(B, observed=obs(scope=B)) == START
