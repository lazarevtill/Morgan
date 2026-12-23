"""One-shot local owner messages with explicit review; no listener, model or external effects."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal, NoReturn
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from morgan_brain import guided_plan as guided
from morgan_brain.availability import planning_zone
from morgan_brain.composition import build_memory_context
from morgan_brain.daily_brief import Commitment
from morgan_brain.guided_availability import source_statement
from morgan_brain.guided_plan import (
    _apply_renewal as guided_apply_renewal,
)
from morgan_brain.guided_plan import (
    _check_renewal as guided_check_renewal,
)
from morgan_brain.guided_plan import (
    _pending_reviews as guided_pending_reviews,
)
from morgan_brain.guided_plan import (
    _read_inputs as guided_read_inputs,
)
from morgan_brain.guided_plan import (
    _read_plan as guided_read_plan,
)
from morgan_brain.guided_plan import (
    _save as guided_save,
)
from morgan_brain.guided_plan import (
    _settings as guided_settings,
)
from morgan_brain.guided_plan import (
    _status_payload as guided_status_payload,
)
from morgan_brain.guided_renewal import RenewalUpdate
from morgan_brain.local_notes import NoteWorkspace, StopRequested
from morgan_brain.memory.credentials import refuse_credentials
from morgan_brain.owner_search import search, task_state
from morgan_brain.posix_locks import fcntl
from morgan_brain.surfaces.cli.commands import cmd_remember
from morgan_brain.surfaces.cli.proposal_review import Proposal
from morgan_brain.tasks import TaskConflict


class Message(BaseModel):
    """A local receipt; the OS account, not the supplied message ID, establishes trust."""

    model_config = ConfigDict(extra="forbid")
    identity: str = Field(min_length=1, max_length=128)
    text: str
    state: Literal["needs_review", "reviewed", "applying", "applied", "dismissed"] = "needs_review"
    capture: guided.Capture | None = None
    renewal: RenewalUpdate | None = None
    digest: str | None = None


class Inbox(BaseModel):
    """Finite pilot journal; no eviction, hidden retries or unbounded queue."""

    model_config = ConfigDict(extra="forbid")
    user: str
    project: str
    expires_at: datetime
    messages: list[Message] = Field(default_factory=list, max_length=14)


def _save(workspace: NoteWorkspace, inbox: Inbox) -> None:
    """Atomically persist the bounded workflow journal, outside the memory database."""
    workspace.publish("owner-input.json", inbox.model_dump_json(indent=2), replace=True)


def _digest(inbox: Inbox, message: Message) -> str:
    """Bind explicit owner review to scope, source identity and exact proposed fields."""
    payload = [
        inbox.user,
        inbox.project,
        message.identity,
        message.text,
        message.capture.model_dump(mode="json") if message.capture else None,
        message.renewal.model_dump(mode="json") if message.renewal else None,
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _init(workspace: NoteWorkspace, args: argparse.Namespace) -> dict[str, object]:
    """Initialize a fresh private pilot without reading existing personal data or a model."""
    planning_zone(args.timezone)
    # Do not overwrite or adopt a partially initialized/existing guided workspace.
    for name in ("session.json", "source.txt", "proposal.json", "owner-input.json"):
        try:
            workspace.read(name, 65536)
        except FileNotFoundError:
            continue
        raise ValueError("init requires a fresh workspace; preserve existing data")
    note = "Local owner inbox; every message requires explicit review."
    note_hash = hashlib.sha256(note.encode()).hexdigest()
    proposal = Proposal(
        version="morgan.note-proposal.v1",
        source_sha256=note_hash,
        source="agent_inferred",
        approved=False,
        review_required=True,
        selected_lines=[],
    ).model_dump_json(indent=2)
    session = guided.Session(
        user=args.user,
        project=args.project,
        day=args.day,
        budget=args.budget,
        timezone=args.timezone,
        captured=True,
        note_sha256=note_hash,
        proposal_sha256=hashlib.sha256(proposal.encode()).hexdigest(),
    )
    workspace.publish("source.txt", note)
    workspace.publish("proposal.json", proposal)
    context = build_memory_context(guided_settings(workspace, session))
    context.conn.close()
    guided_save(workspace, session)
    _save(
        workspace,
        Inbox(
            user=session.user,
            project=session.project,
            expires_at=datetime.now(UTC) + timedelta(days=7),
        ),
    )
    return {"state": "ready", "message_limit": 14, "task_limit": 8}


def _find(inbox: Inbox, identity: str) -> Message:
    """Resolve only the caller-supplied receipt ID; never infer a target from its text."""
    for message in inbox.messages:
        if message.identity == identity:
            return message
    raise ValueError("unknown message ID")


def _submit(inbox: Inbox, identity: str, text: str) -> Message:
    """Deduplicate exact delivery IDs while leaving all semantic decisions unapproved."""
    if not identity.strip() or not identity.isprintable() or len(identity) > 128:
        raise ValueError("message ID requires 1..128 printable characters")
    for existing in inbox.messages:
        if existing.identity == identity:
            if existing.text != text:
                raise ValueError("message ID already contains different text")
            return existing
    if len(inbox.messages) >= 14:
        raise ValueError("pilot message limit reached; preserve journal")
    message = Message(identity=identity, text=source_statement(text, multiline=True))
    inbox.messages.append(message)
    return message


def _check_review_admission(
    source: str, capture: guided.Capture | None, renewal: RenewalUpdate | None
) -> None:
    """Preflight both new writes before a review can become an unrevisable attempt."""
    if renewal is not None:
        source, commitment = renewal.source_text, renewal.after
    elif capture is not None:
        commitment = capture.commitment
    else:
        raise ValueError("missing reviewed capture")
    refuse_credentials(source)
    refuse_credentials(commitment.model_dump_json())


async def _review(
    workspace: NoteWorkspace,
    session: guided.Session,
    inbox: Inbox,
    message: Message,
    args: argparse.Namespace,
) -> None:
    """Prepare explicit owner-selected fields without changing memory or granting execution."""
    if message.state in ("applying", "applied", "dismissed"):
        raise ValueError("review cannot change an attempted operation")
    if guided_pending_reviews(session):
        raise ValueError("resolve pending guided review first")
    capture = None
    renewal = None
    effective = datetime.now(UTC).isoformat()
    if args.target or args.complete or args.cancel or args.reopen:
        if args.title is not None or args.minutes is not None or args.priority is not None:
            raise ValueError("renewal accepts target and due only")
        if (args.complete or args.cancel) and args.due is not None:
            raise ValueError("completion/cancellation preserves the existing due date")
        if (args.target or args.reopen) and args.due is None:
            raise ValueError("renewal requires an explicit due date")
        target = args.complete or args.cancel or args.reopen or args.target
        operation = (
            "complete"
            if args.complete
            else "cancel"
            if args.cancel
            else "reopen"
            if args.reopen
            else "renew"
        )
        _, view = await guided_read_plan(workspace, session)
        matches = [task for identity, task in view.tasks if identity == target]
        if len(matches) != 1:
            raise ValueError("select one exact current task ID from status")
        before = matches[0]
        renewal = RenewalUpdate(
            event_id=f"guided-{operation}-{uuid4().hex}",
            parent_id=target,
            source_text=message.text,
            effective_at=effective,
            before=before,
            after=before.model_copy(
                update=(
                    {"status": "done" if args.complete else "cancelled"}
                    if args.complete or args.cancel
                    else {"due": args.due, "status": "open"}
                    if args.reopen
                    else {"due": args.due}
                )
            ),
        )
    else:
        if len(session.captures) >= 8:
            raise ValueError("pilot task limit reached")
        if any(value is None for value in (args.title, args.minutes, args.priority, args.due)):
            raise ValueError("new task requires explicit title, minutes, priority and due")
        capture = guided.Capture(
            event_id=f"owner-input-{uuid4().hex}",
            effective_at=effective,
            commitment=Commitment(
                version="morgan.commitment.v1",
                title=args.title,
                minutes=args.minutes,
                priority=args.priority,
                due=args.due,
                status="open",
            ),
        )
    _check_review_admission(message.text, capture, renewal)
    message.capture, message.renewal = capture, renewal
    message.digest = _digest(inbox, message)
    message.state = "reviewed"


def _checked_capture(session: guided.Session, message: Message) -> tuple[guided.Capture, bool, str]:
    """Validate local capacity before journalling an attempted memory operation."""
    capture = message.capture
    if message.digest is None:
        raise ValueError("missing review digest")
    if capture is None:
        raise ValueError("missing reviewed capture")
    known = [item for item in session.captures if item.event_id == capture.event_id]
    if known and known != [capture]:
        raise ValueError("capture identity conflict")
    if not known and len(session.captures) >= 8:
        raise ValueError("pilot task limit reached")
    return capture, bool(known), message.digest


async def _add(workspace: NoteWorkspace, session: guided.Session, message: Message) -> None:
    """Replay paired source/task writes and register one root in the existing planner."""
    capture, known, digest = _checked_capture(session, message)
    for identity, content in (
        (f"{capture.event_id}-source", message.text),
        (capture.event_id, capture.commitment.model_dump_json()),
    ):
        workspace.check_stop()
        await cmd_remember(
            argparse.Namespace(
                text=content,
                source="user_stated",
                author_id=session.user,
                event_id=identity,
                effective_at=capture.effective_at,
                revises_event_ids=[],
                assert_session_id=True,
            ),
            guided_settings(workspace, session),
            session.project,
            client="owner-input-v1",
            session_id=digest,
        )
    if not known:
        session.captures.append(capture)
        guided_save(workspace, session)


async def _confirm(
    workspace: NoteWorkspace, session: guided.Session, inbox: Inbox, message: Message, digest: str
) -> None:
    """Validate before marking an attempt, then apply or replay its exact reviewed writes."""
    if message.digest is None or digest != message.digest or digest != _digest(inbox, message):
        raise ValueError("confirmation must match the exact displayed review digest")
    if message.state == "applied":
        return
    if message.state not in ("reviewed", "applying"):
        raise ValueError("review before confirmation")
    pending = guided_pending_reviews(session)
    own_pending = (
        message.renewal is not None
        and session.pending_renewal == message.renewal
        and pending == ["renewal_confirmation"]
    )
    if pending and not own_pending:
        raise ValueError("another guided review is pending")
    workspace.check_stop()
    if message.renewal is not None:
        await guided_check_renewal(workspace, session, message.renewal)
    else:
        _checked_capture(session, message)
    if message.state == "reviewed":
        _check_review_admission(message.text, message.capture, message.renewal)
    # An applying review may be an exact historical replay, which the gate must resolve
    # without rescanning already accepted evidence. Never reset or edit its attempt marker.
    message.state = "applying"
    _save(workspace, inbox)
    if message.renewal is not None:
        session.pending_renewal = message.renewal
        guided_save(workspace, session)
        await guided_apply_renewal(workspace, session)
    else:
        await _add(workspace, session, message)
    message.state = "applied"
    _save(workspace, inbox)


class RequestParser(argparse.ArgumentParser):
    """Keep embedded callers alive even on Python versions with partial exit_on_error support."""

    def error(self, message: str) -> NoReturn:
        """Convert missing arguments and unknown options into ordinary validation failures."""
        raise ValueError(message)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        """Never terminate the embedding process, including help requests."""
        raise ValueError(message or f"parser requested exit {status}")


def _parser(*, exit_on_error: bool = True) -> argparse.ArgumentParser:
    """Expose finite one-shot commands with separate submission, review and confirmation."""
    parser_class = argparse.ArgumentParser if exit_on_error else RequestParser
    parser = parser_class(description=__doc__, exit_on_error=exit_on_error)
    parser.add_argument("workspace", type=Path)
    commands = parser.add_subparsers(
        dest="command",
        required=True,
        parser_class=parser_class,
    )
    init = commands.add_parser("init")
    init.add_argument("--user", required=True)
    init.add_argument("--project", required=True)
    init.add_argument("--day", required=True, type=date.fromisoformat)
    init.add_argument("--budget", required=True, type=int)
    init.add_argument("--timezone", required=True)
    commands.add_parser("find").add_argument("query")
    commands.add_parser(
        "task-state", help="Read verified state by reviewed title fragment"
    ).add_argument("query")
    submit = commands.add_parser("submit", help="Read one bounded owner message from stdin")
    submit.add_argument("identity")
    review = commands.add_parser("review")
    review.add_argument("identity")
    action = review.add_mutually_exclusive_group(required=True)
    action.add_argument("--new", action="store_true")
    action.add_argument("--target")
    action.add_argument("--complete", help="Review completion of one exact current task")
    action.add_argument("--cancel", help="Review cancellation of one exact current task")
    action.add_argument(
        "--reopen", help="Review reopening one exact completed task with a due date"
    )
    review.add_argument("--title")
    review.add_argument("--minutes", type=int)
    review.add_argument("--priority", choices=("high", "normal", "low"))
    review.add_argument("--due", type=date.fromisoformat)
    for name in ("dismiss", "restore"):
        commands.add_parser(name).add_argument("identity")
    confirm = commands.add_parser("confirm")
    confirm.add_argument("identity")
    confirm.add_argument("--digest", required=True)
    status = commands.add_parser("status")
    status.add_argument("--preview-day", type=date.fromisoformat)
    for name in ("stop", "resume"):
        commands.add_parser(name)
    for command_parser in commands.choices.values():
        command_parser.exit_on_error = exit_on_error
    return parser


def _status(
    workspace: NoteWorkspace, session: guided.Session, inbox: Inbox, preview_day: date | None = None
) -> dict[str, object]:
    """Show admission expiry and pending receipts alongside the explicitly scoped plan."""
    try:
        workspace.check_stop()
        stopped = False
    except StopRequested:
        stopped = True
    expired = datetime.now(UTC) >= inbox.expires_at
    state = "ready"
    if any(message.state not in ("applied", "dismissed") for message in inbox.messages):
        state = "needs_review"
    if expired:
        state = "expired"
    if stopped:
        state = "stopped"
    return {
        "state": state,
        "stopped": stopped,
        "expired": expired,
        "expires_at": inbox.expires_at.isoformat(),
        "messages": [message.model_dump(mode="json") for message in inbox.messages],
        "plan": asyncio.run(guided_status_payload(workspace, session, preview_day)),
    }


def load_pilot(workspace: NoteWorkspace) -> tuple[guided.Session, Inbox]:
    """Read validated owner/project and finite admission state without opening memory or a model."""
    session = guided.Session.model_validate_json(workspace.read("session.json", 32768))
    guided_read_inputs(workspace, session)
    inbox = Inbox.model_validate_json(workspace.read("owner-input.json", 262144))
    if (inbox.user, inbox.project) != (session.user, session.project):
        raise ValueError("inbox owner/project does not match session")
    if inbox.expires_at.utcoffset() is None:
        raise ValueError("pilot expiry requires a timezone")
    return session, inbox


def _classify(message: Message, command: str) -> None:
    """Reversibly classify only unreviewed input; never hide an attempted task change."""
    if message.state not in ("needs_review", "dismissed"):
        raise ValueError("only unreviewed messages can be dismissed or restored")
    message.state = "dismissed" if command == "dismiss" else "needs_review"


def _dispatch(workspace: NoteWorkspace, args: argparse.Namespace) -> dict[str, object]:
    """Enforce scope, expiry and recovery boundaries before routing a local command."""
    if args.command == "init":
        workspace.check_stop()
        return _init(workspace, args)
    session, inbox = load_pilot(workspace)
    if (
        args.command not in ("status", "resume", "find", "task-state")
        and datetime.now(UTC) >= inbox.expires_at
    ):
        raise ValueError("seven-day pilot expired; preserve journal")
    if args.command == "resume":
        workspace.resume()
        return {"state": "resumed", "automatic_processing": False}
    if args.command == "status":
        return _status(workspace, session, inbox, args.preview_day)
    if args.command == "find":
        return asyncio.run(search(workspace, session, inbox, args.query))
    if args.command == "task-state":
        return asyncio.run(task_state(workspace, session, inbox, args.query))
    workspace.check_stop()
    if any(
        m.state == "applying" and m.identity != getattr(args, "identity", None)
        for m in inbox.messages
    ):
        raise ValueError("reconfirm the interrupted message before another mutation")
    if args.command == "submit":
        message = _submit(inbox, args.identity, args.text)
    else:
        message = _find(inbox, args.identity)
        if args.command in ("dismiss", "restore"):
            _classify(message, args.command)
        elif args.command == "review":
            asyncio.run(_review(workspace, session, inbox, message, args))
        else:
            asyncio.run(_confirm(workspace, session, inbox, message, args.digest))
    _save(workspace, inbox)
    return {
        "owner": inbox.user,
        "project": inbox.project,
        "message": message.model_dump(mode="json"),
        "execution_authorized": False,
    }


def execute(args: argparse.Namespace) -> dict[str, object]:
    """Execute one parsed local account request without stdin or presentation side effects."""
    if args.command == "review" and not (args.complete or args.cancel) and args.due is None:
        raise ValueError("new tasks and renewals require an explicit due date")
    if args.command == "submit" and args.text.strip().casefold() in ("stop", "стоп"):
        args.command = "stop"
    workspace = NoteWorkspace(args.workspace, create=args.command == "init")
    try:
        # STOP remains available while a cooperating writer owns the dialogue lock.
        if args.command == "stop":
            workspace.stop()
            return {"state": "stopped"}
        with os.fdopen(workspace.open_file(".guided.lock", os.O_RDWR | os.O_CREAT), "r+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return _dispatch(workspace, args)
    finally:
        workspace.close()


def request(workspace: Path, arguments: list[str], *, text: str = "") -> dict[str, object]:
    """Reuse the CLI contract for a trusted local interface; text never supplies arguments."""
    parser = _parser(exit_on_error=False)
    try:
        args = parser.parse_args([str(workspace), *arguments])
    except argparse.ArgumentError as error:
        raise ValueError(str(error)) from error
    if args.command == "submit":
        args.text = text
    return execute(args)


def main() -> None:
    """Execute one local account command and exit; never prompt or consume model authority."""
    parser = _parser()
    args = parser.parse_args()
    if args.command == "submit":
        args.text = sys.stdin.read(1002).removesuffix("\n")
    try:
        print(json.dumps(execute(args), ensure_ascii=True))
    except (ValueError, OSError, StopRequested, TaskConflict) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
