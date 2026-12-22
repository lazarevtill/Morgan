"""Exercise the same offline demo entry point used by prospective operators."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path


def test_team_demo_cli() -> None:
    script = Path(__file__).resolve().parents[2] / "examples" / "team-memory" / "demo.py"
    result = subprocess.run(
        [sys.executable, str(script)],
        env={"PATH": os.defpath},
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
        timeout=25,
    )
    output = json.loads(result.stdout)
    assert output["slack_context"] == "simulated; no Slack connection"
    assert output["writer"] == "slack-demo"
    assert output["reverse_writer"] == "local-demo"
    assert output["local_agent_recalled"].startswith("Synthetic case: the Orion release")
    assert output["other_team"] == {"read": 403, "write": 403}
    assert output["duplicate_delivery"] == "same memory ID"


def test_packaged_team_client_over_demo_http(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "examples" / "team-memory" / "demo.py"
    demo = runpy.run_path(str(script))
    service, keys = demo["make_demo_service"](tmp_path)
    text = "Installed CLI replay fixture"
    with demo["serve_demo"](service) as origin:
        env = {
            "PATH": os.defpath,
            "MORGAN_TEAM_URL": origin,
            "MORGAN_TEAM_TOKEN": keys["local-demo"],
        }
        for action in ("remember", "recall"):
            result = subprocess.run(
                [sys.executable, "-m", "morgan_brain.team_client", "--space", "platform", action],
                input=text,
                env=env,
                capture_output=True,
                check=True,
                text=True,
                encoding="utf-8",
                timeout=10,
            )
    notes = json.loads(result.stdout)["memories"]
    assert len(notes) == 1
    assert notes[0]["agent"] == "local-demo"
    assert notes[0]["text"] == text


def test_packaged_team_client_reads_its_key_from_a_private_file(tmp_path: Path) -> None:
    demo = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "examples" / "team-memory" / "demo.py")
    )
    service, keys = demo["make_demo_service"](tmp_path)
    token = tmp_path / "token"
    token.write_text(keys["local-demo"] + "\n", encoding="utf-8")
    with demo["serve_demo"](service) as origin:

        def spaces() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-m", "morgan_brain.team_client", "spaces"],
                env={
                    "PATH": os.defpath,
                    "MORGAN_TEAM_URL": origin,
                    "MORGAN_TEAM_TOKEN_FILE": str(token),
                },
                capture_output=True,
                check=False,
                text=True,
                timeout=10,
            )

        token.chmod(0o600)
        assert json.loads(spaces().stdout)["spaces"][0]["space"] == "platform"
        token.chmod(0o640)
        refused = spaces()
        assert (refused.returncode, "its owner only" in refused.stderr) == (1, True)
