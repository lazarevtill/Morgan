"""Opt-in OFFLINE authority-provider contract experiment, not admission enforcement.

Run explicitly: python -m pytest -q tests/admission_revision_contract/conformance.py.
This file is outside default pytest filename discovery. The reference
adapter below is NON-DURABLE process memory. It qualifies only the proposed
state-machine contract, not a retention backend, authorization, physical
independence, operator identity, source attestation or service/restore lease.
The open-candidate marker is synthetic and does not authorize a real request.
A real provider must independently prove durable CAS, enrollment, role boundaries
and failure behavior before protected serving can be considered. To qualify a
future isolated adapter, supply a new Operator implementation to the reusable
case functions; fault injection requires a separate test-only hook.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Barrier, Lock
from typing import Literal, Protocol

import pytest

from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_withdrawal_checkpoint import Anchor, ReviewedIntent
from morgan_brain.team_withdrawal_journal import PrivateWithdrawalJournal
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope
from tests.integration.test_team_operator import deployment

Phase = Literal["closed", "open-candidate", "pending", "retired"]
Action = Literal["close", "open-candidate", "prepare", "complete", "retire"]


@dataclass(frozen=True)
class State:
    scope: WithdrawalScope
    revision: int  # Admission CAS revision, distinct from journal generation.
    anchor: Anchor
    phase: Phase
    pending: ReviewedIntent | None = None


@dataclass(frozen=True)
class Command:
    operation_id: str
    scope: WithdrawalScope
    expected_revision: int
    action: Action
    intent: ReviewedIntent | None = None


@dataclass(frozen=True)
class Outcome:
    """Historical exact operation receipt, not a claim of current admission."""

    command: Command
    committed_revision: int


class UncertainOutcome(RuntimeError):
    """No successful reply: retain same operation and independently reread/retry."""


class Reader(Protocol):
    def current(self, scope: WithdrawalScope) -> State:
        """Inspect the current scoped test state, not a serving permit."""
        ...


class Operator(Reader, Protocol):
    def enroll(self, scope: WithdrawalScope, initial: Anchor) -> State:
        """Explicitly enroll a new scope with a closed candidate state."""
        ...

    def cas(self, command: Command) -> Outcome:
        """Apply an exact revision command or return its historical receipt."""
        ...


class FaultControlledOperator(Operator, Protocol):
    def fail_once(self, cut: Literal["before", "after"]) -> None:
        """Inject a single synthetic unknown-outcome failure at the cutpoint."""
        ...


def _refuse():
    return WithdrawalConflict("Admission revision conflict")


def _transition(state: State, command: Command) -> State:
    if state.phase == "retired" or command.scope != state.scope:
        raise _refuse()
    changed = replace(state, revision=state.revision + 1)
    intent = command.intent
    if command.action == "prepare":
        if state.phase != "closed" or intent is None:
            raise _refuse()
        if intent.scope != state.scope or intent.prior != state.anchor:
            raise _refuse()
        if (
            intent.next_anchor.generation != state.anchor.generation + 1
            or intent.next_anchor.head == state.anchor.head
        ):
            raise _refuse()
        # This model consumes synthetic trusted intent metadata; it is not the
        # actual journal hash verifier or source-bound coordinator.
        return replace(changed, phase="pending", pending=intent)
    if command.action == "complete":
        if state.phase != "pending" or intent is None or intent != state.pending:
            raise _refuse()
        return replace(changed, phase="closed", anchor=intent.next_anchor, pending=None)
    if intent is not None or state.pending is not None:
        raise _refuse()
    if command.action == "close" and state.phase in ("closed", "open-candidate"):
        return replace(changed, phase="closed")
    if command.action == "open-candidate" and state.phase == "closed":
        return replace(changed, phase="open-candidate")
    if command.action == "retire" and state.phase == "closed":
        return replace(changed, phase="retired")
    raise _refuse()


class MemoryReference:
    """NON-DURABLE contract reference only; no operator/reader auth implementation."""

    def __init__(self, deployment_id: str):
        self._deployment = deployment_id
        self._states: dict[str, State] = {}
        self._receipts: dict[str, Outcome] = {}
        self._lock = Lock()
        self._fault: Literal["before", "after"] | None = None

    def _lookup(self, scope: WithdrawalScope) -> State:
        state = self._states.get(scope.space_id)
        if scope.deployment != self._deployment or state is None:
            raise _refuse()
        return state

    def current(self, scope: WithdrawalScope) -> State:
        with self._lock:
            return self._lookup(scope)

    def enroll(self, scope: WithdrawalScope, initial: Anchor) -> State:
        with self._lock:
            if scope.deployment != self._deployment or scope.space_id in self._states:
                raise _refuse()
            if initial.generation != 0:
                raise _refuse()
            state = State(scope, 0, initial, "closed")
            self._states[scope.space_id] = state
            return state

    def fail_once(self, cut: Literal["before", "after"]) -> None:
        """Synthetic deterministic fault, not a durable or network crash proof."""
        with self._lock:
            self._fault = cut

    def _check_revision(self, state: State, command: Command) -> None:
        if command.expected_revision != state.revision:
            raise _refuse()

    def _next(self, state: State, command: Command) -> State:
        return _transition(state, command)

    def cas(self, command: Command) -> Outcome:
        if (
            not command.operation_id
            or isinstance(command.expected_revision, bool)
            or command.expected_revision < 0
        ):
            raise _refuse()
        with self._lock:
            state = self._lookup(command.scope)
            if prior := self._receipts.get(command.operation_id):
                if prior.command != command:
                    raise _refuse()
                return prior
            self._check_revision(state, command)
            changed = self._next(state, command)
            fault, self._fault = self._fault, None
            if fault == "before":
                raise UncertainOutcome("Synthetic unknown before CAS")
            receipt = Outcome(command, changed.revision)
            self._states[command.scope.space_id] = changed
            self._receipts[command.operation_id] = receipt
            if fault == "after":
                raise UncertainOutcome("Synthetic lost CAS reply")
            return receipt


class _IgnoringCAS(MemoryReference):
    """Intentionally defective adapter for a conformance negative control."""

    def _check_revision(self, state, command):
        pass


class _OpeningPending(MemoryReference):
    """Intentionally defective adapter that admits despite a pending intent."""

    def _next(self, state, command):
        if state.pending is not None and command.action == "open-candidate":
            return replace(state, phase="open-candidate", revision=state.revision + 1)
        return super()._next(state, command)


def _journal_fixture(tmp_path):
    scope = WithdrawalScope(deployment="a" * 32, space_id="b" * 32)
    journal = PrivateWithdrawalJournal.provision(tmp_path / "journal", scope)
    initial = journal.observe().anchor
    intent = journal.plan(
        receipt_id="fixture-intent",
        record_id="fixture-source",
        declaration_sha256="c" * 64,
        content_sha256="d" * 64,
    )
    return scope, initial, intent


def _initial(adapter: Operator, scope, anchor):
    with pytest.raises(WithdrawalConflict):
        adapter.current(scope)
    start = adapter.enroll(scope, anchor)
    assert start == State(scope, 0, anchor, "closed"), "Enrollment must start closed"
    with pytest.raises(WithdrawalConflict):
        adapter.enroll(scope, anchor)
    return start


def _same_anchor_cas(adapter: Operator, scope, initial):
    _initial(adapter, scope, initial)
    opened = Command("open", scope, 0, "open-candidate")
    assert adapter.cas(opened).committed_revision == 1, "Open candidate must advance revision"
    closed = Command("close", scope, 1, "close")
    receipt = adapter.cas(closed)
    current = adapter.current(scope)
    assert current == State(scope, 2, initial, "closed"), "Close must fence same journal generation"
    with pytest.raises(WithdrawalConflict):
        adapter.cas(Command("stale-open", scope, 0, "open-candidate"))
    assert adapter.cas(opened).committed_revision == 1, "Historical replay receipt changed"
    assert adapter.cas(closed) == receipt and adapter.current(scope) == current, (
        "Exact replay must not reopen or advance current state"
    )
    with pytest.raises(WithdrawalConflict):
        adapter.cas(replace(closed, action="retire"))


def _pending_gate(adapter: Operator, scope, initial, intent):
    _initial(adapter, scope, initial)
    command = Command("prepare", scope, 0, "prepare", intent)
    for mismatch in (
        intent.model_copy(update={"scope": scope.model_copy(update={"space_id": "f" * 32})}),
        intent.model_copy(update={"prior": intent.next_anchor}),
    ):
        with pytest.raises(WithdrawalConflict):
            adapter.cas(replace(command, intent=mismatch))
    prepared = adapter.cas(command)
    state = adapter.current(scope)
    assert state == State(scope, 1, initial, "pending", intent), "Pending must close admission"
    with pytest.raises(WithdrawalConflict):
        adapter.cas(Command("open-pending", scope, 1, "open-candidate"))
    with pytest.raises(WithdrawalConflict):
        adapter.cas(
            Command(
                "wrong-complete",
                scope,
                1,
                "complete",
                intent.model_copy(update={"receipt_id": "other"}),
            )
        )
    assert adapter.cas(command) == prepared and adapter.current(scope) == state, (
        "Pending replay changed state"
    )
    adapter.cas(Command("complete", scope, 1, "complete", intent))
    assert adapter.current(scope) == State(scope, 2, intent.next_anchor, "closed"), (
        "Completion must not reopen admission"
    )
    adapter.cas(Command("retire", scope, 2, "retire"))
    assert adapter.current(scope).phase == "retired", "Retirement did not persist"
    with pytest.raises(WithdrawalConflict):
        adapter.enroll(scope, initial)
    with pytest.raises(WithdrawalConflict):
        adapter.cas(Command("retired-open", scope, 3, "open-candidate"))
    assert adapter.cas(command) == prepared and adapter.current(scope).phase == "retired", (
        "Historical replay must not reopen retired scope"
    )


def _competing_cas(adapter: Operator, scope, initial):
    _initial(adapter, scope, initial)
    barrier = Barrier(2, timeout=5)

    def attempt(operation):
        barrier.wait()
        try:
            return adapter.cas(operation)
        except WithdrawalConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        commands = [
            Command(name, scope, 0, action)
            for name, action in (("a", "close"), ("b", "open-candidate"))
        ]
        results = list(pool.map(attempt, commands))
    assert sum(receipt is not None for receipt in results) == 1, (
        "Competing CAS did not have exactly one winner"
    )
    assert adapter.current(scope).revision == 1, "Competing CAS advanced twice"


def _foreign_and_absent(adapter: Operator, scope, initial):
    _initial(adapter, scope, initial)
    for other in (
        scope.model_copy(update={"deployment": "e" * 32}),
        scope.model_copy(update={"space_id": "f" * 32}),
    ):
        with pytest.raises(WithdrawalConflict):
            adapter.current(other)
        with pytest.raises(WithdrawalConflict):
            adapter.cas(Command("foreign", other, 0, "open-candidate"))
    foreign = scope.model_copy(update={"deployment": "e" * 32})
    with pytest.raises(WithdrawalConflict):
        adapter.enroll(foreign, initial)
    assert adapter.current(scope) == State(scope, 0, initial, "closed"), (
        "Foreign scope changed authority"
    )
    # Explicitly enroll a second synthetic scope; its state remains independent.
    other = scope.model_copy(update={"space_id": "f" * 32})
    adapter.enroll(other, initial)
    first = Command("first-scope", scope, 0, "open-candidate")
    adapter.cas(first)
    with pytest.raises(WithdrawalConflict):
        adapter.cas(replace(first, scope=other))
    assert adapter.current(other) == State(other, 0, initial, "closed"), (
        "Cross-scope replay changed authority"
    )


def _uncertain(adapter: FaultControlledOperator, scope, initial):
    _initial(adapter, scope, initial)
    first = Command("lost-before", scope, 0, "close")
    adapter.fail_once("before")
    with pytest.raises(UncertainOutcome):
        adapter.cas(first)
    assert adapter.current(scope).revision == 0, "Before CAS fault modified state"
    adapter.cas(first)
    second = Command("lost-after", scope, 1, "close")
    adapter.fail_once("after")
    with pytest.raises(UncertainOutcome):
        adapter.cas(second)
    current = adapter.current(scope)
    assert current == State(scope, 2, initial, "closed"), (
        "Uncertain commit did not retain closed state"
    )
    assert adapter.cas(second) == Outcome(second, 2) and adapter.current(scope) == current, (
        "Exact unknown-outcome replay changed current revision"
    )
    # A lost reply for an open-candidate CAS is NOT a serving permit. Its
    # exact outcome can be reconciled, then a fresh close fences that marker.
    tentative = Command("lost-candidate", scope, 2, "open-candidate")
    adapter.fail_once("after")
    with pytest.raises(UncertainOutcome):
        adapter.cas(tentative)
    assert adapter.current(scope) == State(scope, 3, initial, "open-candidate"), (
        "Unexpected uncertain marker"
    )
    adapter.cas(Command("reconcile-close", scope, 3, "close"))
    assert adapter.cas(tentative) == Outcome(tentative, 3), "Historical uncertain receipt changed"
    assert adapter.current(scope) == State(scope, 4, initial, "closed"), (
        "Historical uncertain receipt reopened marker"
    )


@pytest.mark.parametrize(
    "case", [_same_anchor_cas, _competing_cas, _foreign_and_absent, _uncertain]
)
def test_reference_contract_conformance(tmp_path, case):
    scope, initial, _intent = _journal_fixture(tmp_path)
    case(MemoryReference(scope.deployment), scope, initial)


def test_reference_pending_gate(tmp_path):
    scope, initial, intent = _journal_fixture(tmp_path)
    _pending_gate(MemoryReference(scope.deployment), scope, initial, intent)


def test_conformance_rejects_broken_adapters(tmp_path):
    scope, initial, intent = _journal_fixture(tmp_path)
    with pytest.raises(pytest.fail.Exception):
        _same_anchor_cas(_IgnoringCAS(scope.deployment), scope, initial)
    with pytest.raises(AssertionError, match="exactly one winner"):
        _competing_cas(_IgnoringCAS(scope.deployment), scope, initial)
    with pytest.raises(pytest.fail.Exception):
        _pending_gate(_OpeningPending(scope.deployment), scope, initial, intent)


def test_content_only_restore_keeps_admission_revision_in_test_adapter(tmp_path, capsys):
    # Actual disposable content backup/restore; separate in-memory reference is
    # not a persisted independent authority or a protected restore gate.
    team = deployment(tmp_path / "source", capsys)
    backup = team.backup()
    assert team.call("remember", text="Synthetic second version")[0] == 201, "Fixture write failed"
    ledger = TeamStorage(team.data).ledger()
    scope = WithdrawalScope(deployment=ledger.deployment, space_id=ledger.spaces["platform"].id)
    journal = PrivateWithdrawalJournal.provision(tmp_path / "journal", scope)
    adapter = MemoryReference(scope.deployment)
    _same_anchor_cas(adapter, scope, journal.observe().anchor)
    before = adapter.current(scope)
    status, result = team.restore(backup)
    assert status == 0 and result["notes"] == 1 and result["notes_before"] == 2, (
        "Fixture restore failed"
    )
    assert adapter.current(scope) == before, "Content-only restore altered separate test authority"
    with pytest.raises(WithdrawalConflict):
        adapter.cas(Command("stale-reopen-after-restore", scope, 0, "open-candidate"))
