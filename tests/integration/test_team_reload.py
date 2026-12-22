"""SIGHUP swaps a whole valid configuration in; an invalid one changes nothing."""

from __future__ import annotations

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.integration.test_team_handbook import configure, git, handbook, headers, provider

__all__ = ["handbook", "provider"]  # Shared fixtures.


@dataclass
class Service:
    process: subprocess.Popen[bytes]
    origin: str
    config: Path
    env: dict[str, str]
    log: Path

    def edit(self, change: Callable[[dict[str, Any]], None]) -> None:
        body = json.loads(self.config.read_text(encoding="utf-8"))
        change(body)
        self.config.write_text(json.dumps(body), encoding="utf-8")

    def reload(self, outcome: str) -> None:
        seen = self.log.read_text().count(outcome)
        self.process.send_signal(signal.SIGHUP)
        for _ in range(200):
            if self.log.read_text().count(outcome) > seen:
                return
            time.sleep(0.05)
        raise AssertionError(self.log.read_text())

    def recall(self, key: str, query: str = "marker") -> httpx.Response:
        return httpx.post(
            f"{self.origin}/v1/spaces/alpha/recall",
            json={"query": query},
            headers=headers(self.env, key),
            trust_env=False,
        )


@pytest.fixture
def service(
    tmp_path: Path, handbook: tuple[Path, str], provider: tuple[str, list[str], list[int]]
) -> Iterator[Service]:
    config, env = configure(tmp_path, handbook, provider[0])
    env["MORGAN_TEAM_KEY_NEXT"] = secrets.token_urlsafe(32)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    log = tmp_path / "service.log"
    command = [sys.executable, "-m", "morgan_brain.surfaces.team_memory"]
    with log.open("wb") as output:
        process = subprocess.Popen(
            [*command, "--config", str(config), "--port", str(port)],
            env={**os.environ, **env},
            stdout=output,
            stderr=output,
        )
    started = Service(process, f"http://127.0.0.1:{port}", config, env, log)
    try:
        for _ in range(200):
            if "running on" in log.read_text():
                break
            assert process.poll() is None, log.read_text()
            time.sleep(0.05)
        yield started
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_a_grant_a_credential_and_a_handbook_change_without_a_restart(
    service: Service, handbook: tuple[Path, str], provider: tuple[str, list[str], list[int]]
) -> None:
    root, _ = handbook
    seen = provider[1]
    assert service.recall("R").json()["handbook"]["mode"] == "hybrid"
    assert service.recall("B").status_code == 403

    def rotate(body: dict[str, Any]) -> None:
        body["agents"]["reader"]["token_env"] = "MORGAN_TEAM_KEY_NEXT"
        body["agents"]["other"]["grants"]["alpha"] = ["read"]

    service.edit(rotate)
    asked = len(seen)
    service.reload("team-memory.reloaded")
    assert service.recall("R").status_code == 401
    assert service.recall("NEXT").json()["handbook"]["mode"] == "hybrid"
    assert service.recall("B").status_code == 200
    assert len(seen) == asked + 2  # Two questions: the unchanged handbook kept its vectors.

    (root / "Guide.md").write_text("# Restore\nThe marker moved to a tag.\n", encoding="utf-8")
    git(root, "commit", "-qam", "Move the marker")
    commit = git(root, "rev-parse", "HEAD")
    assert "moved" not in service.recall("NEXT").text
    service.edit(lambda body: body["handbooks"]["alpha"][0].update(commit=commit))
    service.reload("team-memory.reloaded")
    (match,) = service.recall("NEXT").json()["handbook"]["matches"]
    assert (match["commit"], "moved" in match["text"]) == (commit, True)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda body: body["handbooks"]["alpha"][0].update(commit="0" * 40), "handbook"),
        (lambda body: body["agents"].pop("other") and body.update(extra=1), "Invalid team"),
        (lambda body: body["agents"]["reader"].update(token_env="MORGAN_TEAM_KEY_GONE"), "agent"),
    ],
)
def test_an_invalid_configuration_leaves_the_running_one(
    service: Service, change: Callable[[dict[str, Any]], None], said: str
) -> None:
    service.edit(change)
    service.reload("team-memory.reload-refused")
    assert said in service.log.read_text()
    assert service.recall("R").json()["handbook"]["matches"][0]["heading"] == "Restore"
