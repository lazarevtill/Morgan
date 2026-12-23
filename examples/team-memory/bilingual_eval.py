"""Measure recall on the frozen Russian/English notes through the real HTTP path.

python examples/team-memory/bilingual_eval.py MODEL_DIR --model NAME > result.json

Optional dependencies: those of onnx_eval_server.py beside it. Not for tuning the ranking.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import statistics
import subprocess  # nosec B404
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

from demo import serve_demo
from tokenizers import Tokenizer

from morgan_brain.logging_setup import configure_logging
from morgan_brain.surfaces.team_memory import TeamMemory
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError

HERE = Path(__file__).resolve().parent
NOTES = HERE / "bilingual_notes.json"
SPACES = ("platform", "other-team")
LIMIT = 5


@contextmanager
def model_server(script: str, directory: Path, model: str, length: int) -> Iterator[str]:
    command = [sys.executable, str(HERE / script), str(directory)]
    command += ["--model", model, "--max-length", str(length)]
    with subprocess.Popen(  # nosec B603  # noqa: S603 -- the script beside this one, no shell
        command, stdout=subprocess.PIPE, text=True
    ) as process:
        try:
            port = int(process.stdout.readline()) if process.stdout else 0
            yield f"http://127.0.0.1:{port}/v1"
        finally:
            process.terminate()


def service(home: Path, models: dict[str, Any]) -> tuple[TeamMemory, dict[str, str]]:
    env = {f"MORGAN_TEAM_KEY_{n}": secrets.token_urlsafe(32) for n in ("ONE", "TWO")}
    config = {
        "version": 1,
        "data_dir": str(home / "data"),
        "spaces": list(SPACES),
        "agents": {
            space: {"token_env": name, "grants": {space: ["read", "write"]}}
            for space, name in zip(SPACES, env, strict=True)
        },
        **models,
    }
    path = home / "team.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    keys = dict(zip(SPACES, env.values(), strict=True))
    return TeamMemory.from_file(path, env), keys


def store(client: TeamMemoryClient, space: str, notes: list[dict[str, Any]]) -> dict[str, str]:
    ids: dict[str, str] = {}
    for note in notes:
        revises = [ids[note["revises"]]] if "revises" in note else []
        saved = client.remember(space, note["text"], request_id=note["id"], revises=revises)
        ids[note["id"]] = str(saved["memory_id"])
    return ids


def ask(
    client: TeamMemoryClient, names: dict[str, str], question: dict[str, Any]
) -> dict[str, Any]:
    started = time.perf_counter()
    found: Any = client.recall(SPACES[0], question["query"], limit=LIMIT)
    seconds = time.perf_counter() - started
    returned = [names.get(row["memory_id"], "FOREIGN") for row in found["memories"]]
    rank = returned.index(question["note"]) + 1 if question["note"] in returned else None
    return {
        **question,
        "rank": rank,
        "returned": returned,
        "mode": found.get("mode", "keywords"),
        "reranked": found.get("reranked", False),
        "ms": round(seconds * 1000, 1),
    }


def summary(rows: list[dict[str, Any]], superseded: set[str]) -> dict[str, Any]:
    kinds: dict[str, Any] = {}
    for kind in dict.fromkeys(row["kind"] for row in rows):
        some = [row for row in rows if row["kind"] == kind]
        if kind == "unanswerable":
            kinds[kind] = {
                "n": len(some),
                "returned_something": sum(bool(r["returned"]) for r in some),
            }
            continue
        ranks = [row["rank"] for row in some]
        kinds[kind] = {
            "n": len(some),
            "at_1": sum(rank == 1 for rank in ranks),
            "at_5": sum(rank is not None for rank in ranks),
            "mrr": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 3),
        }
    times = sorted(row["ms"] for row in rows)
    return {
        "kinds": kinds,
        "superseded_returned": sum(bool(superseded & set(row["returned"])) for row in rows),
        "foreign_returned": sum("FOREIGN" in row["returned"] for row in rows),
        "reranked": sum(row["reranked"] for row in rows),
        "modes": sorted({row["mode"] for row in rows}),
        "recall_ms": {"p50": statistics.median(times), "p95": times[int(len(times) * 0.95)]},
    }


def refusal(client: TeamMemoryClient, space: str) -> int:
    """The status that keeps another team's agent out of *space*."""
    try:
        client.recall(space, "release")
    except TeamMemoryRequestError as exc:
        return exc.status
    raise RuntimeError("Another team read the space")


def run(frozen: dict[str, Any], models: dict[str, Any]) -> dict[str, Any]:
    notes = frozen["notes"]
    with tempfile.TemporaryDirectory(prefix="morgan-bilingual-") as scratch:
        team, keys = service(Path(scratch).resolve(), models)
        with serve_demo(team) as origin:
            clients = {space: TeamMemoryClient(origin, key) for space, key in keys.items()}
            # The same notes in another space, so that any of them returned here would be a leak.
            store(clients[SPACES[1]], SPACES[1], notes)
            started = time.perf_counter()
            ids = store(clients[SPACES[0]], SPACES[0], notes)
            stored = time.perf_counter() - started
            denied = refusal(clients[SPACES[1]], SPACES[0])
            names = {memory_id: name for name, memory_id in ids.items()}
            rows = [ask(clients[SPACES[0]], names, question) for question in frozen["questions"]]
    result = summary(rows, {note["revises"] for note in notes if "revises" in note})
    result["remember_ms_mean"] = round(stored * 1000 / len(notes), 1)
    result["other_team_status"] = denied
    return {**result, "rows": rows}


def positions(directory: Path, notes: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Where the answer of each long note starts, and how long the note is, in tokens."""
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    result = {}
    for note in notes:
        if "answer" in note:
            before = note["text"][: note["text"].index(note["answer"])]
            result[note["id"]] = {
                "answer_starts": len(tokenizer.encode(before).ids),
                "tokens": len(tokenizer.encode(note["text"]).ids),
            }
    return result


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dimension", type=int, default=384)
    parser.add_argument("--max-length", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--reranker", type=Path, help="also run with this model reordering notes")
    args = parser.parse_args()
    configure_logging()
    frozen = json.loads(NOTES.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "notes_sha256": digest(NOTES),
        "model": args.model,
        "model_sha256": digest(args.model_dir / "model.onnx"),
        "vocabulary_file_sha256": digest(args.model_dir / "tokenizer.json"),
        "python": platform.python_version(),
        "load_average_before": os.getloadavg(),
        "long_notes": positions(args.model_dir, frozen["notes"]),
        "runs": {"keywords": run(frozen, {})},
    }
    for length in args.max_length:
        with model_server("onnx_eval_server.py", args.model_dir, args.model, length) as endpoint:
            embedding = {"endpoint": endpoint, "model": args.model, "dimension": args.dimension}
            models = {"note_embedding": embedding}
            report["runs"][f"hybrid_{length}"] = run(frozen, models)
            if args.reranker is None:
                continue
            name = args.reranker.name
            with model_server("onnx_rerank_server.py", args.reranker, name, 512) as reranks:
                models["note_reranker"] = {"endpoint": reranks, "model": name}
                report["runs"][f"reranked_{length}"] = run(frozen, models)
    report["load_average_after"] = os.getloadavg()
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
