"""Replay the original eight-file ArguAna smoke with only loopback services."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import secrets
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, cast

from morgan_brain.eval.handbook_arguana import load_sample
from morgan_brain.logging_setup import configure_logging
from morgan_brain.surfaces.team_memory import TeamMemory
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError

HERE = Path(__file__).resolve().parent
MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def git(root: Path, *args: str) -> str:
    executable = shutil.which("git", path="/usr/bin:/bin")
    if executable is None:
        raise RuntimeError("Git is required")
    return subprocess.check_output(  # nosec B603  # noqa: S603
        [executable, "-C", str(root), *args],
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "LC_ALL": "C",
            "GIT_TERMINAL_PROMPT": "0",
        },
        timeout=15,
    ).strip()


@dataclass(frozen=True)
class Snapshot:
    query: str
    gold: str
    repo: Path
    revision: str
    files: list[str]


def snapshot(root: Path, archive: Path) -> Snapshot:
    chunks, probes, _ = load_sample(archive)
    query, gold = next(iter(probes.values()))
    selected = [next(chunk for chunk in chunks if chunk.path == gold)]
    selected.extend([chunk for chunk in chunks if chunk.path != gold][:7])
    repo = root / "git"
    repo.mkdir()
    git(repo, "init", "-q")
    for chunk in selected:
        (repo / chunk.path).write_text(f"# Source\n{chunk.text}\n", encoding="utf-8")
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=Smoke",
        "-c",
        "user.email=smoke@example.test",
        "commit",
        "-qm",
        "Public sample",
    )
    return Snapshot(query, gold, repo, git(repo, "rev-parse", "HEAD"), [c.path for c in selected])


def service(root: Path, endpoint: str, source: Snapshot) -> tuple[TeamMemory, dict[str, str]]:
    tokens = {name: secrets.token_urlsafe(32) for name in ("alpha", "beta")}
    names = {name: f"MORGAN_TEAM_KEY_{name.upper()}" for name in tokens}
    configuration = {
        "version": 1,
        "data_dir": str(root / "store"),
        "spaces": list(tokens),
        "agents": {
            f"{name}-agent": {
                "token_env": names[name],
                "grants": {name: ["read", "write"] if name == "alpha" else ["read"]},
            }
            for name in tokens
        },
        "handbook_embedding": {"endpoint": endpoint, "model": MODEL},
        "handbooks": {
            "alpha": [
                {
                    "name": "public",
                    "checkout": str(source.repo),
                    "commit": source.revision,
                    "files": source.files,
                }
            ]
        },
    }
    path = root / "team.json"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    return TeamMemory.from_file(path, {names[name]: key for name, key in tokens.items()}), tokens


def confirm(condition: bool, description: str) -> None:
    if not condition:
        raise RuntimeError(description)


def check_access(outsider: TeamMemoryClient, query: str) -> None:
    try:
        outsider.recall("alpha", query)
    except TeamMemoryRequestError as error:
        confirm(error.status == 403, "unexpected access response")
    else:
        raise RuntimeError("Outsider permitted")
    confirm(outsider.recall("beta", query) == {"space": "beta", "memories": []}, "other space")


def exchange(
    reader: TeamMemoryClient,
    source: Snapshot,
    provider: subprocess.Popen[str],
) -> dict[str, object]:
    note = reader.remember("alpha", source.query)
    found = cast(dict[str, Any], reader.recall("alpha", source.query, limit=8))
    confirm(found["handbook"]["mode"] == "hybrid", "expected hybrid")
    confirm(found["memories"][0]["memory_id"] == note["memory_id"], "note not found")
    hits = found["handbook"]["matches"]
    for hit in hits:
        lines = git(source.repo, "show", f"{source.revision}:{hit['path']}").splitlines()
        excerpt = "\n".join(lines[hit["first_line"] - 1 : hit["last_line"]])
        confirm(hit["commit"] == source.revision and excerpt == hit["text"], "citation mismatch")
    confirm(any(hit["path"] == source.gold for hit in hits), "missing labelled reference")
    provider.terminate()
    provider.wait(timeout=5)
    start = monotonic()
    fallback = cast(dict[str, Any], reader.recall("alpha", source.query, limit=8))
    confirm(fallback["handbook"]["mode"] == "lexical_only", "expected lexical fallback")
    confirm(fallback["memories"][0]["memory_id"] == note["memory_id"], "fallback lost the note")
    return {
        "acl": 403,
        "cited_count": len(hits),
        "git_citations": "exact",
        "fallback": "lexical_only",
        "note_preserved": True,
        "fallback_ms": round((monotonic() - start) * 1000),
    }


def run(root: Path, archive: Path, model_dir: Path) -> dict[str, object]:
    source = snapshot(root, archive)
    serve_demo = runpy.run_path(str(HERE / "demo.py"))["serve_demo"]
    command = [sys.executable, str(HERE / "onnx_eval_server.py"), str(model_dir), "--model", MODEL]
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "PYTHONPATH") if k in os.environ}
    env["HOME"] = str(root)
    with subprocess.Popen(  # nosec B603  # noqa: S603
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env
    ) as provider:
        try:
            if provider.stdout is None:
                raise RuntimeError("missing provider stdout pipe")
            port = int(provider.stdout.readline())
            app, tokens = service(root, f"http://127.0.0.1:{port}/v1", source)
            with serve_demo(app) as origin:
                check_access(TeamMemoryClient(origin, tokens["beta"]), source.query)
                return exchange(TeamMemoryClient(origin, tokens["alpha"]), source, provider)
        finally:
            if provider.poll() is None:
                provider.terminate()


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="morgan-public-smoke-") as directory:
        result = run(Path(directory).resolve(), args.archive, args.model_dir)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
