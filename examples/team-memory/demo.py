"""Offline demo on throwaway storage: python examples/team-memory/demo.py."""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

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


def demo(directory: Path) -> dict[str, object]:
    # The process only makes loopback requests and receives fresh, disposable keys.
    keys = {label: secrets.token_urlsafe(32) for label in ("SLACK", "LOCAL", "OTHER")}
    key_variables = {label: f"MORGAN_TEAM_KEY_{label}" for label in keys}
    config = directory / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "data_dir": str(directory / "team-data"),
                "spaces": ["platform", "other-team"],
                "agents": {
                    "slack-demo": {
                        "token_env": key_variables["SLACK"],
                        "grants": {"platform": ["read", "write"]},
                    },
                    "local-demo": {
                        "token_env": key_variables["LOCAL"],
                        "grants": {"platform": ["read", "write"]},
                    },
                    "other-demo": {
                        "token_env": key_variables["OTHER"],
                        "grants": {"other-team": ["read", "write"]},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    env = {"PATH": os.defpath, **{key_variables[k]: v for k, v in keys.items()}}
    with subprocess.Popen(  # noqa: S603 -- fixed entry point and generated local parameters
        [
            sys.executable,
            "-m",
            "morgan_brain.surfaces.team_memory",
            "--config",
            str(config),
            "--port",
            str(port),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as server:
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Demo server failed to start")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("Demo server did not start in time")

            slack = SlackMemoryBridge(
                TeamMemoryClient(origin, keys["SLACK"]),
                {("T-DEMO", "C-PLATFORM"): SlackSpaceRoute("platform", frozenset({"U-DEMO"}))},
            )
            context = VerifiedSlackContext("T-DEMO", "C-PLATFORM", "U-DEMO")
            first = slack.remember(context, NOTE, request_id="demo-delivery-1")
            replay = slack.remember(context, NOTE, request_id="demo-delivery-1")
            if replay["memory_id"] != first["memory_id"]:
                raise RuntimeError("Duplicate Slack delivery produced a second memory")

            def local_command(
                action: Literal["recall", "remember"], value: str
            ) -> dict[str, object]:
                local = subprocess.run(  # noqa: S603 -- fixed CLI, enumerated action
                    [
                        sys.executable,
                        "-m",
                        "morgan_brain.team_client",
                        "--space",
                        "platform",
                        action,
                    ],
                    input=value,
                    text=True,
                    encoding="utf-8",
                    capture_output=True,
                    check=True,
                    timeout=10,
                    env={
                        "PATH": os.defpath,
                        "MORGAN_TEAM_URL": origin,
                        "MORGAN_TEAM_TOKEN": keys["LOCAL"],
                    },
                )
                return dict(json.loads(local.stdout))

            found = local_command("recall", NOTE)["memories"]
            if not isinstance(found, list) or len(found) != 1:
                raise RuntimeError("Local CLI did not retrieve exactly one Slack note")
            if found[0]["text"] != NOTE or found[0]["agent"] != "slack-demo":
                raise RuntimeError("Local CLI did not retrieve the Slack agent's exact memory")

            local_write = local_command("remember", HANDOFF)
            reverse = slack.recall(context, HANDOFF, limit=1)["memories"]
            if not isinstance(reverse, list) or len(reverse) != 1:
                raise RuntimeError("Slack bridge did not retrieve exactly one local note")
            if (
                reverse[0]["text"] != HANDOFF
                or reverse[0]["agent"] != "local-demo"
                or reverse[0]["memory_id"] != local_write["memory_id"]
            ):
                raise RuntimeError("Slack bridge did not retrieve the local agent's exact memory")

            outsider = TeamMemoryClient(origin, keys["OTHER"])
            checks = {}
            for op in ("read", "write"):
                try:
                    if op == "read":
                        outsider.recall("platform", NOTE)
                    else:
                        outsider.remember("platform", "This must never reach the platform space.")
                except TeamMemoryRequestError as exc:
                    if exc.status != 403:
                        raise
                    checks[op] = 403
                else:
                    raise RuntimeError(f"Unauthorized {op} was not denied")
            if outsider.recall("other-team", NOTE)["memories"] != []:
                raise RuntimeError("Private memory appeared in the other team's own space")
            try:
                slack.remember(VerifiedSlackContext("T-DEMO", "C-WRONG", "U-DEMO"), NOTE)
            except SlackMemoryAccessDenied:
                pass
            else:
                raise RuntimeError("Unregistered Slack channel was not denied")

            return {
                "slack_context": "simulated; no Slack connection",
                "slack_write": "platform",
                "duplicate_delivery": "same memory ID",
                "local_cli_recalled": NOTE,
                "writer": found[0]["agent"],
                "slack_bridge_recalled": HANDOFF,
                "reverse_writer": reverse[0]["agent"],
                "other_team": checks,
                "other_team_own_space": "no cross-space results",
                "unregistered_slack_channel": "denied",
            }
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="morgan-team-demo-") as scratch:
        print(json.dumps(demo(Path(scratch).resolve()), indent=2))
