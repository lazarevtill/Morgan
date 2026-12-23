"""Keep memory and team implementation modules independent of optional execution."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[2] / "morgan_brain"

# Top-level optional runtime/client module families described by the extraction ADR.
_RUNTIME_PREFIXES = ("local_", "owner_", "guided_", "daily_brief", "task_")
_RUNTIME_NAMES = {
    "availability",
    "launch_agent_plan",
    "model_cycle",
    "model_guardian",
    "native_dialog",
    "note_proposal_cli",
    "runtime_check",
    "tasks",
}


def _runtime_module(name: str) -> bool:
    if not name.startswith("morgan_brain."):
        return False
    module = name.split(".")[1]
    return module in _RUNTIME_NAMES or module.startswith(_RUNTIME_PREFIXES)


def _imported_modules(source: str, package: str) -> set[str]:
    imports: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            imports.add(module)
            # Include `from morgan_brain import tasks` as well as module imports.
            imports.update(f"{module}.{alias.name}" for alias in node.names)
    return imports


@pytest.mark.parametrize(
    ("source", "package", "expected"),
    [
        ("import morgan_brain.tasks", "morgan_brain.memory", True),
        ("from morgan_brain import owner_model", "morgan_brain.memory", True),
        ("from ..task_receipts import Receipt", "morgan_brain.memory", True),
        ("from .. import guided_plan", "morgan_brain.memory", True),
        ("from . import revisions", "morgan_brain.memory", False),
        ("from morgan_brain import models", "morgan_brain.memory", False),
        ("import tasks", "morgan_brain.memory", False),
    ],
)
def test_runtime_import_recognition(source: str, package: str, expected: bool) -> None:
    assert any(map(_runtime_module, _imported_modules(source, package))) is expected


def test_memory_and_team_do_not_import_optional_runtime() -> None:
    paths = [
        *_PACKAGE.glob("memory/**/*.py"),
        *_PACKAGE.glob("providers/**/*.py"),
        *_PACKAGE.glob("team_*.py"),
        *_PACKAGE.glob("surfaces/team_*.py"),
        *(
            _PACKAGE / name
            for name in ("composition.py", "config.py", "models.py", "slack_team.py")
        ),
    ]
    assert paths
    violations = []
    for path in paths:
        relative = path.relative_to(_PACKAGE)
        package = ".".join(("morgan_brain", *relative.parent.parts))
        for name in sorted(_imported_modules(path.read_text(encoding="utf-8"), package)):
            if _runtime_module(name):
                violations.append(f"{relative}: {name}")
    assert not violations, "\n".join(violations)
