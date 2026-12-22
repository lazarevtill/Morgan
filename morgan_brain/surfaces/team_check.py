"""``morgan-team check``: would this configuration start, and who may read what under it?

Reads the configuration, the environment, Git and the data directory. Changes nothing, asks no
model and never prints a credential.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from morgan_brain.slack_team import read_routes
from morgan_brain.surfaces.team_config import Config, agents_of, effective_grants, read_config
from morgan_brain.surfaces.team_memory import handbook_indexes, require_embedding_mode
from morgan_brain.surfaces.team_storage import TeamStorage


class _Problems(list[str]):
    def attempt[T](self, subject: str, step: Callable[[], T]) -> T | None:
        try:
            return step()
        except (ValueError, OSError, RecursionError, sqlite3.Error) as exc:
            # These quote what they failed on; Morgan's own messages do not.
            quoting = (OSError, UnicodeError, ValidationError, json.JSONDecodeError, sqlite3.Error)
            said = type(exc).__name__ if isinstance(exc, quoting) else str(exc)
            self.append(f"{subject}: {said}")
            return None


def check(path: Path, routes: Path | None, slack_agent: str | None) -> dict[str, Any]:
    problems = _Problems()
    report: dict[str, Any] = {}
    config = problems.attempt("configuration", lambda: read_config(path))
    if config is not None:
        grants = effective_grants(config)
        problems.attempt("credentials", lambda: agents_of(config, os.environ))
        report["agents"] = {
            agent: {space: sorted(allowed) for space, allowed in sorted(spaces.items())}
            for agent, spaces in sorted(grants.items())
        }
        report["spaces"] = _spaces(config, report["agents"], problems)
        report["handbooks"] = _handbooks(config, problems)
        if routes is not None:
            report["channels"] = _channels(routes, slack_agent, report, problems)
    return {"ok": not problems, "problems": list(problems)} | report


def _who(agents: dict[str, dict[str, list[str]]], space: str, permission: str) -> list[str]:
    return [name for name, spaces in agents.items() if permission in spaces.get(space, [])]


def _spaces(
    config: Config, agents: dict[str, dict[str, list[str]]], problems: _Problems
) -> dict[str, Any]:
    storage = TeamStorage(Path(config.data_dir))
    started = storage.root.exists()
    if started:
        problems.attempt("data directory", storage.verify_root)
    result: dict[str, Any] = {}
    for space in sorted(config.spaces):
        state = "new"
        if started:
            found = problems.attempt(f"space {space}", partial(_state, config, storage, space))
            state = found or "refused"
        result[space] = {
            "state": state,
            "read": _who(agents, space, "read"),
            "write": _who(agents, space, "write"),
        }
    return result


def _state(config: Config, storage: TeamStorage, space: str) -> str:
    state = storage.inspect(space)
    if state == "ready":
        model = config.note_embedding
        require_embedding_mode(storage.path(space), dimension=model.dimension if model else None)
    return state


def _handbooks(config: Config, problems: _Problems) -> dict[str, Any]:
    indexes = problems.attempt(
        "handbooks", lambda: handbook_indexes(config, frozenset(config.spaces))
    )
    return {space: index.summary() for space, index in (indexes or {}).items()}


def _channels(
    path: Path, slack_agent: str | None, report: dict[str, Any], problems: _Problems
) -> dict[str, Any]:
    """Where each Slack channel leads, and everyone who reads what is written there."""
    routes = problems.attempt("Slack routes", lambda: read_routes(path))
    if slack_agent is not None and slack_agent not in report["agents"]:
        problems.append(f"Slack agent {slack_agent}: not configured")
    result: dict[str, Any] = {}
    for (workspace, channel), route in sorted((routes or {}).items()):
        space = report["spaces"].get(route.space)
        if space is None:
            problems.append(f"Slack channel {channel}: space {route.space} is not configured")
        entry = {
            "space": route.space,
            "slack_users": sorted(route.allowed_users),
            "agents_that_read": space["read"] if space else [],
        }
        if slack_agent is not None:
            allowed = report["agents"].get(slack_agent, {}).get(route.space, [])
            entry["slack_agent_may"] = allowed
            if not allowed:
                problems.append(f"Slack channel {channel}: {slack_agent} has no grant for it")
        result[f"{workspace}/{channel}"] = entry
    return result
