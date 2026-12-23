"""The memory CLI and MCP server start on a platform without ``fcntl``, such as Windows.

Each case is a fresh interpreter with the module blocked: in this process the optional
workflows are already imported, and the block would prove nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

BLOCK = "import sys; sys.modules['fcntl'] = None; "


def _run(code: str, tmp_path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "MORGAN_DATA_DIR": str(tmp_path / "data")}
    env["MORGAN_EMBEDDING_BACKEND"] = "hash"
    return subprocess.run(
        [sys.executable, "-c", BLOCK + code, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
        timeout=120,
    )


CLI = "from morgan_brain.surfaces.cli.__main__ import main; sys.exit(main())"


def test_the_cli_remembers_and_recalls(tmp_path):
    assert _run(CLI, tmp_path, "--help").returncode == 0
    stored = _run(CLI, tmp_path, "remember", "The demo uses SQLite", "--json")
    assert stored.returncode == 0, stored.stderr
    recalled = _run(CLI, tmp_path, "recall", "Which demo database?", "--json")
    assert json.loads(recalled.stdout)["results"][0]["id"] == json.loads(stored.stdout)["id"]


def test_a_commitment_needs_no_posix_workspace(tmp_path):
    fields = ["--due", "2026-12-24", "--minutes", "20", "--priority", "high", "--status", "open"]
    stored = _run(CLI, tmp_path, "commitment", "Send the report", *fields, "--json")
    assert stored.returncode == 0, stored.stderr


def test_the_mcp_server_lists_its_tools(tmp_path):
    code = (
        "import asyncio; from morgan_brain.surfaces.mcp_server import build_server; "
        "print(len(asyncio.run(build_server().mcp.list_tools())))"
    )
    listed = _run(code, tmp_path)
    assert listed.stdout.strip() == "7", listed.stderr


def test_an_optional_workflow_names_the_platform(tmp_path):
    (tmp_path / "draft.json").write_text("{}", encoding="utf-8")
    fields = ["--note", "n.md", "--selection", "1", "--due", "2026-12-24", "--minutes", "20"]
    fields += ["--priority", "high", "--event-id", "e", "--author-id", "a"]
    fields += ["--effective-at", "2026-12-22T10:00:00Z"]
    refused = _run(CLI, tmp_path, "review-proposal", "draft.json", *fields)
    assert refused.returncode == 1
    assert "macOS or Linux only" in refused.stderr
    assert "macOS or Linux only" in _run("import morgan_brain.guided_plan", tmp_path).stderr
