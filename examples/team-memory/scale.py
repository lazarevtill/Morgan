"""Measure bounded team memory through actual HTTP using a disposable Git snapshot.

Uses public ArguAna for realistic Markdown sizes, but does not measure relevance.
The listener is loopback only, with fresh keys and disposable state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import shutil
import statistics
import subprocess  # nosec B404
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from demo import serve_demo

from morgan_brain.eval.handbook_arguana import ARCHIVE_SHA256
from morgan_brain.logging_setup import configure_logging
from morgan_brain.surfaces.team_memory import TeamMemory
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError
from morgan_brain.team_handbook import HandbookEmbedding, HandbookSource, load_handbooks

FILES = 32
SECTIONS = 512
WRITERS = 8
NOTES = 1024
WAVE = 64
TIMEOUT = 10
CONTINUITY_NOTE = "Continuity safeguard: the cobalt lantern control note."


def _git(root: Path, *args: str) -> str:
    # Only fixed commands in the temporary repository; no external Git configuration.
    executable = shutil.which("git", path="/usr/bin:/bin")
    if executable is None:
        raise RuntimeError("Git is required for this fixture")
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


def build_snapshot(directory: Path, archive_path: Path) -> HandbookSource:
    with archive_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the pinned public ArguAna archive")
    with ZipFile(archive_path) as archive, archive.open("arguana/corpus.jsonl") as source:
        passages = [
            " ".join(json.loads(line)["text"].split())[:700]
            for _, line in zip(range(SECTIONS), source, strict=False)
        ]
    if len(passages) != SECTIONS:
        raise ValueError("Public corpus unexpectedly short")
    git_dir = directory / "handbook"
    git_dir.mkdir(mode=0o700)
    _git(git_dir, "init", "-q")
    paths = []
    for number in range(FILES):
        path = f"chapter-{number:02}.md"
        paths.append(path)
        start, end = 16 * number, 16 * (number + 1)
        sections = [f"# RBOOK-{i + 1000}\n{passages[i]}\n" for i in range(start, end)]
        (git_dir / path).write_text("".join(sections), encoding="utf-8")
    _git(git_dir, "add", "--", ".")
    _git(
        git_dir,
        "-c",
        "user.name=Scale Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-qm",
        "Freeze public source excerpts locally",
    )
    source = HandbookSource(
        name="public", checkout=str(git_dir), commit=_git(git_dir, "rev-parse", "HEAD"), files=paths
    )
    chunks = load_handbooks([source])
    if len(chunks) != SECTIONS:
        raise AssertionError("The scenario did not reach the configured chunk limit")
    return source


def _timings(samples: list[float]) -> dict[str, int | float]:
    return {
        "n": len(samples),
        "median_ms": round(statistics.median(samples), 2),
        "p95_ms": round(sorted(samples)[math.ceil(0.95 * len(samples)) - 1], 2),
        "max_ms": round(max(samples), 2),
    }


def _deny(client: TeamMemoryClient, operation: str) -> int:
    try:
        if operation == "read":
            client.recall("alpha", "RBOOK-1511")
        else:
            client.remember("alpha", "Denied synthetic note.")
    except TeamMemoryRequestError as exc:
        if exc.status == 403:
            return 403
        raise
    raise AssertionError("Unrelated agent must not reach the team")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _check_exact(response: dict[str, object], source: HandbookSource, number: int) -> str:
    handbook = response["handbook"]
    if not isinstance(handbook, dict):
        raise TypeError("Missing handbook response")
    hits = handbook["matches"]
    _require(len(hits) == 1, "Exact key did not return a single section")
    hit = hits[0]
    _require(hit["commit"] == source.commit, "Unexpected Git commit")
    _require(hit["heading"] == f"RBOOK-{number}", "Wrong exact heading")
    path = f"chapter-{(number - 1000) // 16:02}.md"
    first = 2 * ((number - 1000) % 16) + 1
    _require(hit["path"] == path, "Wrong Git path")
    _require((hit["first_line"], hit["last_line"]) == (first, first + 1), "Wrong Git lines")
    return str(handbook["mode"])


def _prime(reader: TeamMemoryClient, source: HandbookSource) -> list[dict[str, object]]:
    cold: list[dict[str, object]] = []
    for _ in range(8):
        start = time.perf_counter()
        mode = _check_exact(reader.recall("alpha", "RBOOK-1511"), source, 1511)
        cold.append({"mode": mode, "ms": round((time.perf_counter() - start) * 1000, 2)})
        if mode == "hybrid":
            break
        time.sleep(5.1)
    _require(cold[-1]["mode"] == "hybrid", "Model never became ready within the cold budget")

    return cold


def _concurrent(
    client: Callable[[str, str], TeamMemoryClient], url: str, source: HandbookSource
) -> tuple[list[tuple[float, object]], list[tuple[float, str]]]:
    def remember(i: int) -> tuple[float, object]:
        writer = client(url, "A")
        start = time.perf_counter()
        row = writer.remember(
            "alpha",
            f"Synthetic runbook note checkpoint-unique-{i:05}.",
            request_id=f"scale-{i}",
        )
        return (time.perf_counter() - start) * 1000, row["memory_id"]

    def read(i: int) -> tuple[float, str]:
        number = 1000 + (i * 17) % SECTIONS
        start = time.perf_counter()
        mode = _check_exact(client(url, "A").recall("alpha", f"RBOOK-{number}"), source, number)
        return (time.perf_counter() - start) * 1000, mode

    with ThreadPoolExecutor(max_workers=WRITERS) as pool:
        reads = []
        pending_writes = []
        for i in range(NOTES):
            pending_writes.append(pool.submit(remember, i))
            if i < WAVE:
                reads.append(pool.submit(read, i))
        writes = [future.result() for future in pending_writes]
        timing_modes = [future.result() for future in reads]
    return writes, timing_modes


def _verify_restart(
    config: Path,
    env: dict[str, str],
    client: Callable[[str, str], TeamMemoryClient],
    note: dict[str, object],
) -> None:
    restarted = TeamMemory.from_file(config, env)
    with serve_demo(restarted) as url:
        readback = client(url, "A").recall("alpha", CONTINUITY_NOTE)
        memories = readback["memories"]
        _require(
            isinstance(memories, list)
            and any(row["memory_id"] == note["memory_id"] for row in memories),
            "Note lost on restart",
        )
        outsider = client(url, "B")
        _require(
            outsider.recall("beta", CONTINUITY_NOTE) == {"space": "beta", "memories": []},
            "Note leaked after restart",
        )


def _run_load(
    config: Path,
    env: dict[str, str],
    client: Callable[[str, str], TeamMemoryClient],
    source: HandbookSource,
) -> dict[str, object]:
    service = TeamMemory.from_file(config, env)
    with serve_demo(service) as url:
        reader, outsider = client(url, "A"), client(url, "B")
        denials = {op: _deny(outsider, op) for op in ("read", "write")}
        _require(
            outsider.recall("beta", "RBOOK-1511") == {"space": "beta", "memories": []},
            "An unrelated space returned a result",
        )
        cold = _prime(reader, source)

        note = reader.remember("alpha", CONTINUITY_NOTE, request_id="continuity")
        _require(
            reader.remember("alpha", CONTINUITY_NOTE, request_id="continuity") == note,
            "Idempotent note receipt changed",
        )

        writes, timing_modes = _concurrent(client, url, source)
        _require(len({note_id for _, note_id in writes}) == NOTES, "Duplicate write IDs")
        _require(
            reader.remember("alpha", CONTINUITY_NOTE, request_id="continuity") == note,
            "Idempotent note receipt changed",
        )

    _verify_restart(config, env, client, note)
    modes = [m for _, m in timing_modes]
    return {
        "cold_attempts": cold,
        "recalls": {
            **_timings([ms for ms, _ in timing_modes]),
            "hybrid": modes.count("hybrid"),
            "lexical_only": modes.count("lexical_only"),
        },
        "writes": _timings([ms for ms, _ in writes]),
        "unrelated_agent": denials,
        "idempotent_receipt_and_restart": "passed",
    }


def exercise(directory: Path, archive: Path, embedding: HandbookEmbedding) -> dict[str, object]:
    source = build_snapshot(directory, archive)
    config = directory / "team.json"
    variables = {side: f"MORGAN_TEAM_KEY_{side}" for side in ("A", "B")}
    tokens = {side: secrets.token_urlsafe(32) for side in variables}
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "data_dir": str(directory / "state"),
                "spaces": ["alpha", "beta"],
                "agents": {
                    "team": {
                        "token_env": variables["A"],
                        "grants": {"alpha": ["read", "write"]},
                    },
                    "other": {
                        "token_env": variables["B"],
                        "grants": {"beta": ["read", "write"]},
                    },
                },
                "handbooks": {"alpha": [source.model_dump()]},
                "handbook_embedding": embedding.model_dump(),
            }
        ),
        encoding="utf-8",
    )
    env = {variables[side]: value for side, value in tokens.items()}

    def client(origin: str, role: str = "A") -> TeamMemoryClient:
        return TeamMemoryClient(origin, tokens[role], timeout=TIMEOUT)

    results = _run_load(config, env, client, source)
    return {
        "files": FILES,
        "chunks": SECTIONS,
        "notes_committed": NOTES + 1,
        "worker_threads": WRITERS,
        **results,
        "storage_files_bytes": sum(
            p.stat().st_size for p in (directory / "state").rglob("*") if p.is_file()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--endpoint", required=True, help="Local ONNX embedding /v1 endpoint")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    configure_logging()
    config = HandbookEmbedding(endpoint=args.endpoint, model=args.model)
    config.local_endpoint()
    with tempfile.TemporaryDirectory(prefix="morgan-team-scale-") as scratch:
        print(json.dumps(exercise(Path(scratch).resolve(), args.archive, config), indent=2))


if __name__ == "__main__":
    main()
