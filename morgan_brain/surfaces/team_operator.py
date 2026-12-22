"""Offline commands of the team-memory operator: check, create, back up, restore and retire a space.

No command is reachable over HTTP. Each prints one JSON object, never a note or a credential.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from morgan_brain.composition import build_memory_context
from morgan_brain.memory import snapshot
from morgan_brain.memory.migrations import DatabaseNeedsMigration
from morgan_brain.memory.store import spaces as embedding_spaces
from morgan_brain.surfaces.team_check import check
from morgan_brain.surfaces.team_config import Config, read_config
from morgan_brain.surfaces.team_memory import StoreSettings
from morgan_brain.surfaces.team_storage import (
    SpaceRefused,
    TeamStorage,
    private_directory,
    read_identity,
    sidecars,
)


def add_commands(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", title="operator commands", metavar="COMMAND")
    checked = actions.add_parser(
        "check", help="validate everything offline and print who may read and write what"
    )
    checked.add_argument("--slack-routes", type=Path, metavar="FILE")
    checked.add_argument("--slack-agent", metavar="AGENT", help="the agent the Slack worker is")
    create = actions.add_parser("create", help="start an empty space that team.json names")
    backup = actions.add_parser("backup", help="write a verified copy of one space")
    restore = actions.add_parser("restore", help="put a copy of the same space back")
    retire = actions.add_parser("retire", help="copy, erase and close a space")
    for action in (create, backup, restore, retire):
        action.add_argument("space")
    for action in (backup, restore, retire):
        action.add_argument(
            "--into", type=Path, required=True, metavar="DIR", help="private directory for copies"
        )
    restore.add_argument("--from", dest="source", type=Path, required=True, metavar="FILE")


def run(args: argparse.Namespace) -> int:
    if args.action == "check":
        report = check(args.config, args.slack_routes, args.slack_agent)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    try:
        config = read_config(args.config)
        result = _COMMANDS[args.action](config, args)
    except (SpaceRefused, snapshot.SnapshotCorrupt, snapshot.SnapshotTooNew) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError, sqlite3.Error, snapshot.NotEnoughSpace, DatabaseNeedsMigration):
        print("Cannot use the team configuration, the data or the copy directory.", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


def _now() -> datetime:
    return datetime.now(UTC)


def _storage(config: Config) -> TeamStorage:
    storage = TeamStorage(Path(config.data_dir))
    storage.verify_root()
    return storage


def _configured(config: Config, space: str) -> None:
    if space not in config.spaces:
        raise SpaceRefused("Name the space in team.json first")


def _create(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    _configured(config, args.space)
    others = frozenset(config.spaces) - {args.space}
    TeamStorage.prepare(Path(config.data_dir), others).create(args.space)
    return {"space": args.space, "created": True}


def _copy(storage: TeamStorage, space: str, into: Path) -> dict[str, Any]:
    """A verified copy of the recorded database. It carries the identity of its space."""
    if not storage.path(space).exists():
        raise SpaceRefused("The space has no database to copy")
    if into.resolve().is_relative_to(storage.root):
        raise SpaceRefused("Keep copies outside the data directory")
    private_directory(into)
    taken = snapshot.take(
        str(storage.database(space)), into=into, reason=space[:32].strip("-"), clock=_now
    )
    return {"copy": str(taken.path), "bytes": taken.bytes, "notes": taken.counts.get("memories", 0)}


def _backup(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    _configured(config, args.space)
    return {"space": args.space} | _copy(_storage(config), args.space, args.into)


def _restore(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    _configured(config, args.space)
    storage = _storage(config)
    ledger = storage.ledger()
    entry = ledger.spaces.get(args.space)
    if entry is None or entry.state == "retired":
        raise SpaceRefused("Only a recorded space that is not retired can be restored")
    storage.require(ledger, args.space, read_identity(args.source, args.space))
    private_directory(args.into)
    path = storage.path(args.space)
    private_directory(path.parent)
    # A lost database is replaced like an empty one.
    path.touch(mode=0o600)
    storage.verify_files(path)
    done = snapshot.restore(str(path), source=args.source, into=args.into, clock=_now)
    return {
        "space": args.space,
        "notes": done.after.get("memories", 0),
        "notes_before": done.before.get("memories", 0),
        "copy_of_replaced_database": str(done.safety.path),
    }


def _retire(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    if args.space in config.spaces:
        raise SpaceRefused("Remove the space from team.json and reload the service first")
    storage = _storage(config)
    entry = storage.ledger().spaces.get(args.space)
    path = storage.path(args.space)
    if entry is None and not path.exists():
        raise SpaceRefused("Unknown space")
    result: dict[str, Any] = {"space": args.space, "retired": True}
    if not path.exists():
        storage.retire(args.space)
        return result | {"copy": None, "erased_notes": 0}
    if entry is None or entry.state == "active":  # Otherwise an interrupted retirement goes on.
        result |= _copy(storage, args.space, args.into)
        storage.retire(args.space)
    result["erased_notes"] = asyncio.run(_erase(path, args.space))
    for file in (*sidecars(path), path):
        file.unlink(missing_ok=True)
    path.parent.rmdir()
    return result


async def _erase(path: Path, space: str) -> int:
    """Erase the space from every index before its file goes."""
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        known = conn.execute("SELECT 1 FROM sqlite_schema WHERE name='embedding_spaces'").fetchone()
        active = embedding_spaces.active(conn) if known else None
    width: dict[str, Any] = {"embedding_dim": active.dims} if active else {}
    # Erasing embeds nothing, so no model is needed whatever wrote the vectors.
    ctx = build_memory_context(
        StoreSettings(
            owner_user_id="team", data_dir=str(path.parent), embedding_backend="hash", **width
        )
    )
    try:
        report = await ctx.gate.forget(user_id="team", project=space)
        if ctx.conn.execute("SELECT 1 FROM memories").fetchone():
            raise SpaceRefused("Notes remain after erasure; the space stays closed")
        return report.memories
    finally:
        ctx.conn.close()


_COMMANDS = {"create": _create, "backup": _backup, "restore": _restore, "retire": _retire}
