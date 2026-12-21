"""Exercise the same offline demo entry point used by prospective operators."""

from __future__ import annotations

import json
import os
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
    assert output["local_cli_recalled"].startswith("Synthetic case: the Orion release")
    assert output["other_team"] == {"read": 403, "write": 403}
    assert output["duplicate_delivery"] == "same memory ID"
