"""Two repositories whose folders share a name never silently write into one project."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from morgan_brain.config import Settings
from morgan_brain.surfaces.cli.project import Repository
from tests.integration.test_projects_are_registered_and_classified import (
    _env,
    _repository,
    _row,
    _run,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")


@pytest.fixture
def two(tmp_path) -> tuple[Path, Path, Path]:
    """``work/api`` already recorded, and an unrelated ``side/api``."""
    work = _repository(tmp_path / "work" / "api", remote="https://example.com/work/api.git")
    side = _repository(tmp_path / "side" / "api", remote="https://example.com/side/api.git")
    data = tmp_path / "data"
    stored = _run(["remember", "work api uses Go"], _env(data), work)
    assert stored.returncode == 0, stored.stderr
    return data, work, side


@pytest.mark.parametrize("command", [["remember", "side api uses Rust"], ["ask", "x"]])
def test_a_write_from_the_other_repository_is_refused_before_anything_is_stored(two, command):
    data, work, side = two
    before = _row(data, "api")

    refused = _run([*command, "--json"], _env(data), side)

    message = json.loads(refused.stdout)["error"]
    assert refused.returncode == 1
    assert "'api'" in message and "MORGAN_PROJECT_IDS" in message and "--project" in message
    assert not any(private in message for private in ("example.com", str(work), str(side)))
    assert _row(data, "api") == before
    found = json.loads(_run(["recall", "api uses", "--json"], _env(data), work).stdout)
    assert [r["content"] for r in found["results"]] == ["work api uses Go"]


def test_the_owner_gives_the_second_repository_its_own_project(two):
    data, _, side = two
    env = _env(data, MORGAN_PROJECT_IDS=f"{side}=side-api")

    stored = _run(["remember", "side api uses Rust", "--json"], env, side)

    assert json.loads(stored.stdout)["project"] == "side-api", stored.stderr
    recorded = _row(data, "side-api")
    assert recorded is not None and recorded.remote == "https://example.com/side/api.git"
    found = json.loads(_run(["recall", "api uses", "--json"], env, side).stdout)
    assert [r["content"] for r in found["results"]] == ["side api uses Rust"]


def test_naming_the_project_is_still_the_callers_decision(two):
    data, _, side = two
    assert _run(["remember", "shared note", "--project", "api"], _env(data), side).returncode == 0


def test_another_checkout_of_the_same_remote_is_the_same_project(two, tmp_path):
    data, _, _ = two
    clone = _repository(tmp_path / "laptop" / "api", remote="git@example.com:work/api.git")
    assert _run(["remember", "from the clone"], _env(data), clone).returncode == 0


@pytest.mark.parametrize(
    ("remote", "root", "same"),
    [
        (None, None, True),
        ("https://example.com/a/api", "/elsewhere/api", True),
        ("https://example.com/b/api", "/elsewhere/api", False),
        (None, "/elsewhere/api", False),
        ("https://example.com/b/api", "HERE", True),
    ],
)
def test_what_counts_as_the_recorded_repository(tmp_path, remote, root, same):
    repository = Repository(
        root=tmp_path, remote="https://example.com/a/api.git", remote_readable=True
    )
    recorded_root = str(tmp_path) if root == "HERE" else root
    assert repository.is_recorded_as(remote=remote, root=recorded_root) is same


def test_project_ids_are_read_by_root(tmp_path):
    settings = Settings(data_dir=str(tmp_path), project_ids=f"{tmp_path}/a=b/api=api-two, ")
    assert list(settings.project_ids.values()) == ["api-two"]
    with pytest.raises(ValueError, match="ROOT=NAME"):
        Settings(data_dir=str(tmp_path), project_ids="just-a-name")
