"""Offline demo on throwaway storage: python examples/team-memory/demo.py."""

from __future__ import annotations

import json
import secrets
import socket
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import structlog
import uvicorn

from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from morgan_brain.team_client import (
    SlackMemoryAccessDenied,
    SlackMemoryBridge,
    SlackSpaceRoute,
    TeamMemoryClient,
    TeamMemoryRequestError,
    VerifiedSlackContext,
)

NOTE = "Synthetic case: the Orion release is approved for Thursday at 15:00 UTC."
HANDOFF = "Synthetic case: the Vega change window is Friday at 16:30 UTC."
PLATFORM = "platform"


def make_demo_service(directory: Path) -> tuple[TeamMemory, dict[str, str]]:
    """Create a service with separate credentials and no inherited production settings."""
    spaces = {"slack-demo": PLATFORM, "local-demo": PLATFORM, "other-demo": "other-team"}
    keys = {agent: secrets.token_urlsafe(32) for agent in spaces}
    variables = {agent: f"MORGAN_TEAM_KEY_{agent.upper().replace('-', '_')}" for agent in spaces}
    config = directory / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "data_dir": str(directory / "team-data"),
                "spaces": sorted(set(spaces.values())),
                "agents": {
                    agent: {"token_env": variables[agent], "grants": {space: ["read", "write"]}}
                    for agent, space in spaces.items()
                },
            }
        ),
        encoding="utf-8",
    )
    service = TeamMemory.from_file(config, {variables[agent]: key for agent, key in keys.items()})
    return service, keys


def _wait_for_server(server: uvicorn.Server, worker: Thread) -> None:
    deadline = time.monotonic() + 5
    while not server.started and worker.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    if not server.started:
        raise RuntimeError("Demo server failed to start")


@contextmanager
def serve_demo(service: TeamMemory) -> Iterator[str]:
    """Run the real HTTP application over a pre-bound loopback socket."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(
                build_team_app(service),
                log_config=None,
                access_log=False,
                proxy_headers=False,
            )
        )
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            _wait_for_server(server, worker)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            worker.join(timeout=5)
            if worker.is_alive():
                raise RuntimeError("Demo server did not shut down")


def _one_note(
    result: dict[str, object], text: str, agent: str, memory_id: object
) -> dict[str, object]:
    found = result.get("memories")
    if not isinstance(found, list) or len(found) != 1 or not isinstance(found[0], dict):
        raise RuntimeError("Expected exactly one memory")
    row = found[0]
    if (row.get("text"), row.get("agent"), row.get("memory_id")) != (text, agent, memory_id):
        raise RuntimeError("Memory text, agent or ID did not match")
    return row


def _exchange(origin: str, keys: dict[str, str]) -> dict[str, object]:
    local = TeamMemoryClient(origin, keys["local-demo"])
    slack = SlackMemoryBridge(
        TeamMemoryClient(origin, keys["slack-demo"]),
        {("T-DEMO", "C-PLATFORM"): SlackSpaceRoute(PLATFORM, frozenset({"U-DEMO"}))},
    )
    ctx = VerifiedSlackContext("T-DEMO", "C-PLATFORM", "U-DEMO")
    write = slack.remember(ctx, NOTE, request_id="demo-delivery-1")
    if slack.remember(ctx, NOTE, request_id="demo-delivery-1") != write:
        raise RuntimeError("Duplicate Slack delivery produced a second memory")
    found = _one_note(local.recall(PLATFORM, NOTE), NOTE, "slack-demo", write["memory_id"])
    local_write = local.remember(PLATFORM, HANDOFF)
    reverse = _one_note(
        slack.recall(ctx, HANDOFF, limit=1), HANDOFF, "local-demo", local_write["memory_id"]
    )
    try:
        slack.remember(VerifiedSlackContext("T-DEMO", "C-WRONG", "U-DEMO"), NOTE)
    except SlackMemoryAccessDenied:
        return {
            "duplicate_delivery": "same memory ID",
            "local_agent_recalled": found["text"],
            "writer": found["agent"],
            "slack_bridge_recalled": reverse["text"],
            "reverse_writer": reverse["agent"],
            "unregistered_slack_channel": "denied",
        }
    raise RuntimeError("Unregistered Slack channel was not denied")


def _check_outsider(origin: str, key: str) -> dict[str, int]:
    outsider = TeamMemoryClient(origin, key)
    checks = {}
    operations = {
        "read": lambda: outsider.recall(PLATFORM, NOTE),
        "write": lambda: outsider.remember(PLATFORM, "This must never reach the platform space."),
    }
    for permission, operation in operations.items():
        try:
            operation()
        except TeamMemoryRequestError as exc:
            if exc.status != 403:
                raise
            checks[permission] = exc.status
        else:
            raise RuntimeError(f"Unauthorized {permission} was not denied")
    if outsider.recall("other-team", NOTE)["memories"] != []:
        raise RuntimeError("Private memory appeared in the other team's own space")
    return checks


def demo(directory: Path) -> dict[str, object]:
    service, keys = make_demo_service(directory)
    with serve_demo(service) as origin:
        return {
            "slack_context": "simulated; no Slack connection",
            "slack_write": PLATFORM,
            **_exchange(origin, keys),
            "other_team": _check_outsider(origin, keys["other-demo"]),
            "other_team_own_space": "no cross-space results",
        }


if __name__ == "__main__":
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
    with tempfile.TemporaryDirectory(prefix="morgan-team-demo-") as scratch:
        print(json.dumps(demo(Path(scratch).resolve()), indent=2))
