"""Opt-in Slack Socket Mode worker for an authorized team-memory demo workspace."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from morgan_brain.team_client import (
    SlackMemoryAccessDenied,
    SlackMemoryBridge,
    SlackSpaceRoute,
    TeamMemoryClient,
    TeamMemoryRequestError,
    VerifiedSlackContext,
)

_REMEMBER = "/morgan-remember"
_RECALL = "/morgan-recall"
_WORKSPACE = re.compile(r"T[A-Z0-9]{1,63}")
_CHANNEL = re.compile(r"[CG][A-Z0-9]{1,63}")
_USER = re.compile(r"[UW][A-Z0-9]{1,63}")
_RECEIPT = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_MEMORY_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_RECEIPT_USAGE = "Usage: /morgan-remember --receipt <id> <note>."
_RETRY = "Write not confirmed. Retry with the same --receipt and exact same note."
_MAX_CONFIG = 64 * 1024


class _Bridge(Protocol):
    def remember(
        self, context: VerifiedSlackContext, text: str, *, request_id: str
    ) -> dict[str, object]:
        """Store an explicit note for the authenticated Slack context."""
        raise NotImplementedError

    def recall(self, context: VerifiedSlackContext, query: str, *, limit: int) -> dict[str, object]:
        """Recall notes for the authenticated Slack context."""
        raise NotImplementedError


class _SlackApp(Protocol):
    def command(self, name: str, /) -> Callable[[Callable[..., None]], object]:
        """Register an explicit Slack command listener."""
        raise NotImplementedError


def _pairs(entries: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in entries:
        if key in value:
            raise ValueError("Duplicate Slack routes key.")
        value[key] = item
    return value


def _valid(value: object, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ValueError("Invalid Slack ID.")
    return value


def read_routes(path: Path) -> dict[tuple[str, str], SlackSpaceRoute]:
    """Load a fail-closed allowlist owned by the operator, never by Slack inputs."""
    with path.open("rb") as config:
        raw = config.read(_MAX_CONFIG + 1)
    if len(raw) > _MAX_CONFIG:
        raise ValueError("Slack routes configuration is too large.")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
    if (
        not isinstance(value, dict)
        or value.keys() != {"version", "workspace_id", "channels"}
        or not isinstance(value["version"], int)
        or isinstance(value["version"], bool)
        or value["version"] != 1
    ):
        raise ValueError("Invalid Slack routes configuration.")
    workspace = _valid(value["workspace_id"], _WORKSPACE)
    channels = value["channels"]
    if not isinstance(channels, dict) or not 1 <= len(channels) <= 128:
        raise ValueError("Configure 1 to 128 Slack channels.")
    routes: dict[tuple[str, str], SlackSpaceRoute] = {}
    for channel, route in channels.items():
        channel = _valid(channel, _CHANNEL)
        if not isinstance(route, dict) or route.keys() != {"space", "allowed_users"}:
            raise ValueError("Invalid Slack channel route.")
        space = route["space"]
        users = route["allowed_users"]
        if not isinstance(space, str) or not isinstance(users, list) or not 1 <= len(users) <= 256:
            raise ValueError("Configure an explicit per-channel user allowlist.")
        allowed = frozenset(_valid(user, _USER) for user in users)
        if len(allowed) != len(users):
            raise ValueError("Duplicate Slack user in a channel allowlist.")
        routes[workspace, channel] = SlackSpaceRoute(space, allowed)
    return routes


def _context(command: Mapping[str, object]) -> VerifiedSlackContext:
    # Only Bolt's authenticated Socket Mode slash command payload can reach this handler.
    # IDs come from the Slack envelope, never from arguments after the slash command.
    return VerifiedSlackContext(
        workspace_id=_valid(command.get("team_id"), _WORKSPACE),
        channel_id=_valid(command.get("channel_id"), _CHANNEL),
        user_id=_valid(command.get("user_id"), _USER),
    )


def _write_id(ctx: VerifiedSlackContext, receipt: str) -> str:
    # The author already knows the receipt even when a Slack response never arrives.
    bound = "\x00".join((ctx.workspace_id, ctx.channel_id, ctx.user_id, receipt))
    return "slack:" + hashlib.sha256(bound.encode()).hexdigest()


def _has_private_response(command: Mapping[str, object]) -> bool:
    value = command.get("response_url")
    if not isinstance(value, str):
        return False
    try:
        url = urlsplit(value)
        return (
            url.scheme == "https"
            and url.netloc in {"hooks.slack.com", "hooks.slack-gov.com"}
            and url.path.startswith("/commands/")
            and len(url.path) > len("/commands/")
            and not url.query
            and not url.fragment
        )
    except ValueError:
        return False


def _excerpt(text: str) -> str:
    # Slack section text is bounded. Cap well below the limit even on UTF-16 clients.
    clipped = text[:900]
    return clipped + ("…" if len(text) > len(clipped) else "")


def _conflict(row: Mapping[str, object]) -> str:
    if row.get("revision_state") != "conflicted":
        return ""
    ids = row.get("eligible_leaf_ids")
    ids = ids if isinstance(ids, list) else []
    rivals = [str(i)[:17] for i in ids if i != row.get("memory_id")]
    return (
        "\nWARNING: unresolved conflict. This note was corrected in different ways and "
        f"{row.get('eligible_leaf_count')} versions are current. Others: {', '.join(rivals[:3])}"
    )


def _render_results(result: Mapping[str, object]) -> list[str]:
    found = result.get("memories")
    if not isinstance(found, list):
        raise TeamMemoryRequestError("Unexpected team memory response.")
    excerpts = []
    for index, row in enumerate(found[:3], 1):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise TeamMemoryRequestError("Unexpected team memory entry.")
        writer = str(row.get("agent") or "unknown")[:48]
        identifier = str(row.get("memory_id") or "unknown")[:17]
        written = row.get("effective_at")
        date = f" · {written[:10]}" if isinstance(written, str) else ""
        notice = " · instruction-like" if row.get("instruction_like") is True else ""
        excerpts.append(
            f"{index}. Agent: {writer}{date} · ID: {identifier}{notice}{_conflict(row)}"
            f"\n{_excerpt(row['text'])}"
        )
    handbook = result.get("handbook")
    if isinstance(handbook, dict):
        excerpts.extend(_render_handbook(handbook))
    return _degraded(result, handbook) + (excerpts or ["No matching team memories."])


def _degraded(notes: Mapping[str, object], handbook: object) -> list[str]:
    """Say which searches lost their model, whether or not anything was found."""
    searches = {"Team notes": notes, "The handbook": handbook}
    return [
        f"WARNING: {name}: keyword search only, the search by meaning is unavailable. "
        "An answer in other words may be missing."
        for name, found in searches.items()
        if isinstance(found, dict) and found.get("mode") == "lexical_only"
    ]


def _decision(row: Mapping[str, object]) -> str:
    if "decision" not in row:
        return ""
    line = f"\nDecision {row['decision']} · {row.get('status')} · effective {row.get('effective')}"
    newer = row.get("superseded_by")
    if not isinstance(newer, list) or not newer:
        return line
    names = ", ".join(str(new.get("decision")) for new in newer[:3] if isinstance(new, dict))
    return f"{line}\nWARNING: superseded by {names}"


def _render_handbook(handbook: Mapping[str, object]) -> list[str]:
    found = handbook.get("matches")
    if not isinstance(found, list):
        raise TeamMemoryRequestError("Unexpected handbook response.")
    sections = []
    for row in found[:3]:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise TeamMemoryRequestError("Unexpected handbook entry.")
        citation = f"{row.get('path')}:{row.get('first_line')}-{row.get('last_line')}"
        source = str(row.get("source", ""))[:48]
        rev = str(row.get("commit", ""))[:12]
        sections.append(
            f"Handbook: {source} · {citation[:260]} @ {rev}{_decision(row)}"
            f"\n{_excerpt(row['text'])}"
        )
    return sections


def _private(respond: Callable[..., object], *, fallback: str, content: Sequence[str] = ()) -> None:
    # Use one literal block per note. The static fallback contains no memory or links.
    extra: dict[str, object] = {}
    if content:
        extra["blocks"] = [
            {"type": "section", "text": {"type": "plain_text", "text": excerpt, "emoji": False}}
            for excerpt in content
        ]
    respond(
        text=fallback,
        response_type="ephemeral",
        unfurl_links=False,
        unfurl_media=False,
        **extra,
    )


def _command_text(command: Mapping[str, object], *, limit: int) -> str | None:
    value = command.get("text")
    if isinstance(value, str) and value.strip() and len(value) <= limit:
        return value
    return None


def _receipt_and_note(command: Mapping[str, object]) -> tuple[str, str] | None:
    raw = _command_text(command, limit=16_128)
    parts = raw.split(maxsplit=2) if raw is not None else []
    if len(parts) != 3 or parts[0] != "--receipt":
        return None
    _, receipt, note = parts
    if _RECEIPT.fullmatch(receipt) is None or not 1 <= len(note) <= 16_000:
        return None
    return receipt, note


def _remember_failure(error: TeamMemoryRequestError) -> str:
    if error.status == 409:
        return "This receipt already belongs to a different note. Nothing was changed."
    if error.status == 507:
        return (
            "Team memory has no space for more notes. Contact the operator; "
            "if you retry, use the same --receipt and exact same note."
        )
    if error.status in {400, 401, 403, 413}:
        return "Team memory rejected this note. No retry was sent."
    return _RETRY


def _send_receipt(
    respond: Callable[..., object], receipt: str, result: Mapping[str, object]
) -> None:
    memory_id = result.get("memory_id")
    if not isinstance(memory_id, str) or _MEMORY_ID.fullmatch(memory_id) is None:
        _private(respond, fallback=_RETRY)
        return
    _private(
        respond,
        fallback="Saved to the team memory mapped to this channel.",
        content=(f"Receipt: {receipt}\nMemory ID: {memory_id}",),
    )


def _remember_command(
    bridge: _Bridge,
    respond: Callable[..., object],
    command: Mapping[str, object],
) -> None:
    if not _has_private_response(command):
        return  # Do not write if a private Slack response was not supplied.
    proposal = _receipt_and_note(command)
    if proposal is None:
        _private(respond, fallback=_RECEIPT_USAGE)
        return
    receipt, note = proposal
    try:
        ctx = _context(command)
    except ValueError:
        _private(respond, fallback="This Slack request is not authorized for team memory.")
        return
    try:
        result = bridge.remember(ctx, note, request_id=_write_id(ctx, receipt))
    except SlackMemoryAccessDenied:
        _private(respond, fallback="This Slack request is not authorized for team memory.")
    except ValueError:
        _private(respond, fallback="Team memory rejected this note. Check its size and text.")
    except TeamMemoryRequestError as exc:
        _private(respond, fallback=_remember_failure(exc))
    else:
        _send_receipt(respond, receipt, result)


def _recall_command(
    bridge: _Bridge,
    respond: Callable[..., object],
    command: Mapping[str, object],
) -> None:
    if not _has_private_response(command):
        return
    text = _command_text(command, limit=4_000)
    if text is None:
        _private(respond, fallback="Usage: /morgan-recall <search text>.")
        return
    try:
        ctx = _context(command)
        content = _render_results(bridge.recall(ctx, text, limit=3))
    except (SlackMemoryAccessDenied, ValueError):
        _private(respond, fallback="This Slack request is not authorized for team memory.")
    except TeamMemoryRequestError:
        _private(respond, fallback="Team memory could not answer this request.")
    else:
        _private(respond, fallback="Private team-memory result.", content=content)


def register_commands(app: _SlackApp, bridge: _Bridge) -> None:
    """Register handlers on a trusted Bolt Socket Mode app, not on an HTTP receiver."""

    @app.command(_REMEMBER)
    def remember(
        ack: Callable[[], object], respond: Callable[..., object], command: Mapping[str, object]
    ) -> None:
        ack()
        _remember_command(bridge, respond, command)

    @app.command(_RECALL)
    def recall(
        ack: Callable[[], object], respond: Callable[..., object], command: Mapping[str, object]
    ) -> None:
        ack()
        _recall_command(bridge, respond, command)


def _runtime_tokens(env: Mapping[str, str]) -> tuple[str, str]:
    bot = env.get("SLACK_BOT_TOKEN", "")
    app = env.get("SLACK_APP_TOKEN", "")
    if env.get("SLACK_CLIENT_ID") is not None or env.get("SLACK_CLIENT_SECRET") is not None:
        raise ValueError("Launch this single-workspace worker without ambient OAuth settings.")
    if not bot.startswith("xoxb-") or not app.startswith("xapp-"):
        raise ValueError("Missing Slack bot token or app-level token.")
    return bot, app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        routes = read_routes(args.routes)
        bot, app_token = _runtime_tokens(os.environ)
        client = TeamMemoryClient(
            os.environ.get("MORGAN_TEAM_URL", ""), os.environ.get("MORGAN_TEAM_TOKEN", "")
        )
    except (OSError, ValueError, RecursionError):
        print("Check Slack routes and the Slack/Morgan environment secrets.", file=sys.stderr)
        return 2

    # Optional integration: no Slack SDK import or outside network contact in base Morgan.
    try:
        bolt_class = importlib.import_module("slack_bolt").App
        socket_handler = importlib.import_module("slack_bolt.adapter.socket_mode").SocketModeHandler
    except ImportError:
        print("Install the optional slack-bolt package for the Slack worker.", file=sys.stderr)
        return 2
    try:
        # Bolt may otherwise include raw command payloads in diagnostic messages.
        sdk_logger = logging.getLogger("morgan.slack_team.sdk")
        sdk_logger.disabled = True
        app = bolt_class(token=bot, logger=sdk_logger, process_before_response=False)
        register_commands(app, SlackMemoryBridge(client, routes))
        socket_handler(app, app_token, logger=sdk_logger).start()
    except Exception:  # noqa: BLE001 -- never dump credential-bearing Slack client errors
        print("Slack worker could not start or maintain its socket connection.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
