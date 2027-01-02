"""``morgan`` -- the terminal client.

remember/recall/facts/forget are direct memory operations: they go through
``composition.build_memory_context`` (a MemoryGate over the real database) and need no chat
model (``MORGAN_EMBEDDING_BACKEND=none`` removes the embedding call too). ``doctor`` reads the
database without building a store, and asks each model server one question. ``ask`` and
``consolidate`` go through ``build_app_context`` and need a reachable model server.

Every command accepts ``--project`` (default: the current git repository's directory name),
``--all-projects`` where it makes sense, and ``--json`` for scripting.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from morgan_brain.app.chatgpt_import import ImportStopped, preview_chatgpt
from morgan_brain.app.strict_context import StrictContextError
from morgan_brain.config import Settings, settings_for
from morgan_brain.logging_setup import configure_logging
from morgan_brain.models import PERSONAL_PROJECT, MemorySource
from morgan_brain.surfaces.cli.commands import (
    cmd_ask,
    cmd_commitment,
    cmd_consolidate,
    cmd_doctor,
    cmd_evidence,
    cmd_facts,
    cmd_forget,
    cmd_import,
    cmd_inspect_context,
    cmd_recall,
    cmd_remember,
)
from morgan_brain.surfaces.cli.maintenance import (
    cmd_migrate,
    cmd_reembed,
    cmd_restore,
    cmd_snapshot,
    restore_preview,
)
from morgan_brain.surfaces.cli.project import Repository, detect_project, read_repository
from morgan_brain.surfaces.cli.proposal_review import (
    add_review_parser,
    cmd_review_proposal,
)
from morgan_brain.surfaces.cli.render import RENDERERS


def _positive_int(value: str) -> int:
    """An argparse ``type=`` for ``--clients``: an int of at least 1 -- 0 or a negative count
    of concurrent embedders means nothing, so it is rejected here rather than silently run as
    1."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {parsed}")
    return parsed


#: Every verb the CLI accepts, and the handler that answers it. The renderer for each
#: lives in ``render.RENDERERS`` under the same key.
HANDLERS = {
    "remember": cmd_remember,
    "commitment": cmd_commitment,
    "review-proposal": cmd_review_proposal,
    "recall": cmd_recall,
    "facts": cmd_facts,
    "evidence": cmd_evidence,
    "inspect_context": cmd_inspect_context,
    "forget": cmd_forget,
    "ask": cmd_ask,
    "consolidate": cmd_consolidate,
    "doctor": cmd_doctor,
    "import": cmd_import,
    "snapshot": cmd_snapshot,
    "restore": cmd_restore,
    "migrate": cmd_migrate,
    "reembed": cmd_reembed,
}

# Commands where --all-projects is meaningless: a write or a single chat turn always
# targets exactly one project.
_SINGLE_PROJECT_ONLY = {"remember", "commitment", "review-proposal", "ask"}

#: The write commands that record what repository their project is (`_repository_to_record`).
#: `forget` is a write and is deliberately absent: it erases a project rather than writing to
#: one, so there is nothing for a classification to describe -- and the row it just deleted is
#: not one to write a remote and a root back into. (It could not: `record` only ever updates a
#: row that exists.) `import` is absent too -- it writes to the archive and holdout projects,
#: never to the one the working directory names.
_RECORDS_THE_REPOSITORY = {"remember", "commitment", "review-proposal", "ask", "consolidate"}


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def _add_common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--project",
        default=None,
        help="Project to scope this command to (default: the current git repository's "
        "directory name; 'personal' outside a repo).",
    )
    sp.add_argument(
        "--all-projects",
        action="store_true",
        help="Cross every project the owner has stored data under, instead of just --project.",
    )
    sp.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of human text."
    )


def _add_capture_fields(parser: argparse.ArgumentParser) -> None:
    """Share provenance and immutable-revision arguments across typed and free-text capture."""
    parser.add_argument("--event-id", help="Stable ID for an immutable retry.")
    parser.add_argument("--effective-at", help="Timezone-aware ISO event time.")
    parser.add_argument(
        "--revises-event-id",
        dest="revises_event_ids",
        action="append",
        help="Parent event ID; repeat for an explicit resolution (at most eight).",
    )
    parser.add_argument(
        "--source",
        choices=[source.value for source in MemorySource],
        default="unknown",
        help="Reported evidence source; user_stated requires an actual user statement.",
    )
    parser.add_argument(
        "--author-id", default="", help="Reported author; does not change ownership or access."
    )
    _add_common(parser)


def _add_memory_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_remember = sub.add_parser("remember", help="Store a memory.")
    p_remember.add_argument("text", help="What to remember.")
    _add_capture_fields(p_remember)

    commitment = sub.add_parser("commitment", help="Store explicit reviewed planning fields.")
    commitment.add_argument("title")
    commitment.add_argument("--due", required=True, help="Explicit ISO date YYYY-MM-DD.")
    commitment.add_argument("--minutes", type=int, required=True)
    commitment.add_argument("--priority", choices=("high", "normal", "low"), required=True)
    commitment.add_argument("--status", choices=("open", "done", "cancelled"), required=True)
    _add_capture_fields(commitment)

    _add_common(add_review_parser(sub))

    p_recall = sub.add_parser("recall", help="Search memory by meaning and by keyword.")
    p_recall.add_argument("query", help="Focused search question, not the full agent prompt.")
    p_recall.add_argument("--top-k", type=int, default=8, help="Maximum results to return.")
    p_recall.add_argument("--effective-at", help="Timezone-aware ISO effective-time cutoff.")
    p_recall.add_argument(
        "--include-personal",
        action="store_true",
        help="Search the 'personal' project too; each result names its own project.",
    )
    _add_common(p_recall)

    p_context = sub.add_parser("context", help="Inspect exact source continuation context.")
    context_sub = p_context.add_subparsers(dest="context_command", required=True)
    p_inspect = context_sub.add_parser(
        "inspect", help="Read explicit IDs and exact quote selections."
    )
    p_inspect.add_argument("ids", nargs="+", help="One to 16 distinct durable source IDs.")
    p_inspect.add_argument("--selections", help="JSON file containing explicit quote selections.")
    p_inspect.add_argument("--effective-at", help="Timezone-aware ISO effective-time cutoff.")
    _add_common(p_inspect)
    p_inspect.set_defaults(command="inspect_context")

    p_evidence = sub.add_parser(
        "evidence", help="Fetch durable IDs and source roots without models."
    )
    p_evidence.add_argument("ids", nargs="+", help="One to 32 IDs returned by recall.")
    p_evidence.add_argument("--effective-at", help="Timezone-aware ISO effective-time cutoff.")
    _add_common(p_evidence)

    p_facts = sub.add_parser("facts", help="List facts valid now or at a specified time.")
    p_facts.add_argument("--subject", default=None, help="Filter to facts about this subject.")
    p_facts.add_argument("--effective-at", help="Timezone-aware ISO effective-time cutoff.")
    _add_common(p_facts)

    p_forget = sub.add_parser("forget", help="Erase everything stored under a project.")
    _add_common(p_forget)

    p_ask = sub.add_parser("ask", help="Ask the assistant (a chat turn; needs a reachable model).")
    p_ask.add_argument("text", help="Your message.")
    p_ask.add_argument(
        "--source",
        choices=[source.value for source in MemorySource],
        default="unknown",
        help="Reported input source; user_stated requires an actual user statement.",
    )
    p_ask.add_argument("--author-id", default="", help="Reported input author, not ownership.")
    p_ask.add_argument(
        "--strict-context",
        action="store_true",
        help="Require an exact whole-request token counter and current cited evidence.",
    )
    _add_common(p_ask)

    p_cons = sub.add_parser(
        "consolidate",
        help="Turn recent episodic memories into durable facts (needs a reachable model).",
    )
    _add_common(p_cons)

    p_doctor = sub.add_parser("doctor", help="Diagnose the local Morgan installation.")
    p_doctor.add_argument(
        "--vectors",
        action="store_true",
        help="Re-embed a sample of stored vectors and compare the answer against what is "
        "stored (MORGAN_VECTOR_AUDIT_SAMPLE_ROWS rows). Sends that sample's text to the "
        "embedding host.",
    )
    p_doctor.add_argument(
        "--clients",
        type=_positive_int,
        default=None,
        help="With --vectors, run the sample through this many concurrent embedding clients "
        "and report any row they disagreed on (default: 1). Meaningless, and rejected, "
        "without --vectors.",
    )
    _add_common(p_doctor)


def _add_maintenance_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # No --project/--all-projects: a snapshot is of the whole database, not one project.
    p_snapshot = sub.add_parser(
        "snapshot", help="Write a verified VACUUM INTO copy of the whole database."
    )
    p_snapshot.add_argument(
        "--reason",
        default="manual",
        help="Short reason recorded in the snapshot's filename (default: manual).",
    )
    p_snapshot.add_argument(
        "--list", action="store_true", help="List existing snapshots instead of taking one."
    )
    p_snapshot.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of human text."
    )

    # No --project/--all-projects: like snapshot, a restore replaces the whole database file.
    p_restore = sub.add_parser(
        "restore",
        help="Replace the whole database with a snapshot, behind a safety snapshot taken first.",
    )
    p_restore.add_argument("file", help="Path to the snapshot file to restore.")
    p_restore.add_argument(
        "--yes", action="store_true", help="Actually replace the database (default: preview only)."
    )
    p_restore.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of human text."
    )

    # No --project/--all-projects: a migration covers the whole database, like snapshot.
    p_migrate = sub.add_parser(
        "migrate",
        help="Run the pending migration steps, heavy ones included, behind a snapshot.",
    )
    p_migrate.add_argument(
        "--dry-run", action="store_true", help="List the pending steps and change nothing."
    )
    p_migrate.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of human text."
    )

    # No --project/--all-projects: the whole database has one embedding model.
    p_reembed = sub.add_parser(
        "reembed",
        help="Write the stored vectors with the configured embedding model, behind a snapshot.",
    )
    p_reembed.add_argument(
        "--all",
        action="store_true",
        help="Embed every memory again even if this model wrote its vector (default then: only "
        "memories without one).",
    )
    p_reembed.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of human text."
    )

    # No --project: the destination follows the holdout rule, not the caller's working
    # directory, and offering a flag that cannot be honoured would be worse than omitting it.
    p_import = sub.add_parser(
        "import", help="Seed memory from a ChatGPT conversations.json export."
    )
    p_import.add_argument("path", help="Path to the export's conversations.json.")
    p_import.add_argument("--preview", action="store_true", help="Count fresh candidates only.")
    p_import.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of human text."
    )

    # No --project: the skill is the same for every project, and it goes into the agents'
    # own folders rather than into the memory.
    p_skill = sub.add_parser(
        "install-skill",
        help="Teach the coding agents installed here when to recall and what to remember.",
    )
    p_skill.add_argument("--yes", action="store_true", help="Write without asking first.")
    p_skill.add_argument(
        "--mcp-server",
        default="morgan",
        help="The name morgan-mcp is registered under in Claude Code (default: morgan).",
    )
    p_skill.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of human text."
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI commands with shared scope and explicit capture provenance fields."""
    parser = argparse.ArgumentParser(prog="morgan", description="Talk to your local Morgan brain.")
    sub = parser.add_subparsers(dest="command", required=True)

    _add_memory_commands(sub)
    _add_maintenance_commands(sub)

    return parser


async def _invoke_handler(
    args: argparse.Namespace,
    settings: Settings,
    project: str,
    *,
    remember_project: str | None,
    repository: Repository | None,
) -> dict[str, Any]:
    handler = HANDLERS[args.command]
    # Capture preserves the distinction between named and defaulted projects.
    # Repository-writing handlers also receive the CLI's detected repository;
    # the remaining handlers use the shared three-argument signature.
    if args.command in {"remember", "commitment"}:
        capture = cmd_commitment if args.command == "commitment" else cmd_remember
        return await capture(args, settings, remember_project, repository=repository)
    if args.command == "review-proposal":
        return await cmd_review_proposal(args, settings, remember_project, repository=repository)
    if args.command == "ask":
        return await cmd_ask(args, settings, project, repository=repository)
    if args.command == "consolidate":
        return await cmd_consolidate(args, settings, project, repository=repository)
    return await handler(args, settings, project)


def _dispatch_preflight(args: argparse.Namespace, settings: Settings) -> int | None:
    if args.command in _SINGLE_PROJECT_ONLY and args.all_projects:
        message = (
            f"morgan {args.command}: --all-projects is not valid here "
            "(a write / chat turn always targets exactly one project)."
        )
        # Anything that can fail must still emit JSON under --json, or a script parsing
        # stdout can't tell a rejected flag from a crash.
        if args.json:
            print(json.dumps({"error": message}, ensure_ascii=False))
        else:
            print(message, file=sys.stderr)
        return 2

    if args.command == "doctor" and args.clients is not None and not args.vectors:
        message = "morgan doctor: --clients needs --vectors (it only affects the vector audit)."
        if args.json:
            print(json.dumps({"error": message}, ensure_ascii=False))
        else:
            print(message, file=sys.stderr)
        return 2

    if args.command == "restore" and not args.yes:
        # A restore is the one command whose own mistake a rerun cannot undo, so the bare
        # form never touches anything -- it only prints what --yes would replace.
        preview = restore_preview(args, settings)
        if args.json:
            print(json.dumps(preview, ensure_ascii=False))
        else:
            print(
                f"Would replace {preview['database']} with {preview['snapshot']}. "
                "Pass --yes to actually restore."
            )
        return 2

    return None


async def _dispatch(
    args: argparse.Namespace,
    settings: Settings,
    project: str,
    *,
    remember_project: str | None,
    repository: Repository | None,
) -> int:
    """Apply command scope rules, invoke the selected handler and render protocol-safe output."""
    early = _dispatch_preflight(args, settings)
    if early is not None:
        return early

    renderer = RENDERERS[args.command]
    try:
        data = await _invoke_handler(
            args, settings, project, remember_project=remember_project, repository=repository
        )
    except StrictContextError as exc:
        if args.json:
            print(
                json.dumps(
                    {"error": str(exc), "reason": exc.reason, "evidence_ids": exc.evidence_ids},
                    ensure_ascii=False,
                )
            )
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportStopped as exc:
        # Same shape as the generic handler below, plus the one field it has no place for: the
        # suspect ids. A long list belongs on stderr in text mode, not crammed into one line.
        if args.json:
            print(
                json.dumps({"error": str(exc), "suspect_ids": exc.suspect_ids}, ensure_ascii=False)
            )
        else:
            print(f"error: {exc}", file=sys.stderr)
            print(f"suspect memory ids: {' '.join(exc.suspect_ids)}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 -- a CLI user gets a clean message, not a traceback
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        # ensure_ascii=False: a substantially non-Latin corpus stays readable in JSON output.
        print(json.dumps(data, indent=2, sort_keys=False, default=str, ensure_ascii=False))
    else:
        print(renderer(data))
    return 0


def _run_import_preview(args: argparse.Namespace) -> int:
    try:
        report = preview_chatgpt(Path(args.path))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        # The export may contain private text and paths; do not echo parser exceptions.
        message = "Cannot preview export: invalid format, unreadable file or preview size limit."
        if args.json:
            print(json.dumps({"error": message}))
        else:
            print(message, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("Preview only: no database or model consulted; counts assume a fresh import.")
        for project, counts in report["projects"].items():
            print(f"{project}: {json.dumps(counts, sort_keys=True)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # stdout is the --json contract; every log line belongs on stderr.
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "import" and args.preview:
        return _run_import_preview(args)
    if args.command == "install-skill":
        # Touches no memory and needs no settings: it writes into the agents' own folders.
        from morgan_brain.surfaces.cli.install_skill import run

        return run(
            yes=args.yes,
            as_json=args.json,
            mcp_server=args.mcp_server,
            home=Path.home(),
            env=os.environ,
            stdin=sys.stdin,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
    try:
        settings = settings_for("cli")
    except (ValueError, OSError) as exc:
        # Configuration is built before dispatch, but --json is still a protocol here.
        # ValidationError's default text includes input values, which may be private.
        if isinstance(exc, ValidationError):
            errors = exc.errors(include_input=False, include_context=False, include_url=False)
            detail = "; ".join(
                f"{'MORGAN_' + str(error['loc'][0]).upper() if error['loc'] else 'settings'}: "
                f"{error['msg']}"
                for error in errors
            )
        else:
            detail = str(exc)
        message = f"Invalid configuration: {detail}"
        if args.json:
            print(json.dumps({"error": message}, ensure_ascii=False))
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1
    # getattr: not every verb takes --project. `import` decides the destination from the
    # holdout rule, so it deliberately has no such flag to read.
    named = getattr(args, "project", None)
    detected = detect_project(Path.cwd(), settings.project_ids)
    # The one place a `None` project resolves to `PERSONAL_PROJECT`, for every verb but
    # `remember`: it needs the unresolved value -- `None` exactly when the caller named
    # nothing and no repository was detected -- to report `project_defaulted` correctly.
    # `detected` may itself equal `PERSONAL_PROJECT` when it names a repository that happens
    # to be called that; unlike the old `project == PERSONAL_PROJECT` check this replaced,
    # a detected name is never mistaken for a default here, because `detect_project` returns
    # `None`, not the sentinel string, when there is no repository to detect.
    project = named or detected or PERSONAL_PROJECT
    remember_project = named or detected
    return asyncio.run(
        _dispatch(
            args,
            settings,
            project,
            remember_project=remember_project,
            repository=_repository_to_record(
                args, named=named, detected=detected, project_ids=settings.project_ids
            ),
        )
    )


def _repository_to_record(
    args: argparse.Namespace,
    *,
    named: str | None,
    detected: str | None,
    project_ids: Mapping[str, str],
) -> Repository | None:
    """The repository this invocation records against its project, or ``None``.

    Three conditions: the command writes and is one of
    ``_RECORDS_THE_REPOSITORY``; the project was named by the enclosing repository, so
    ``--project`` (a name that may belong anywhere) and the ``personal`` default outside a
    repository both record nothing; and the write is that one project's, so ``--all-projects``
    does not. The config file is read only when all three hold -- a read costs nothing on
    ``morgan recall``.
    """
    if args.command not in _RECORDS_THE_REPOSITORY:
        return None
    if named is not None or detected is None or getattr(args, "all_projects", False):
        return None
    return read_repository(Path.cwd(), project_ids)


if __name__ == "__main__":
    sys.exit(main())
