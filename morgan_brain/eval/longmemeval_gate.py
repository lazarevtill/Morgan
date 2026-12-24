"""Probe the actual SQLite/MemoryGate keyword note path without a model."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.eval.longmemeval_retrieval import SHA256, Sample, measures, recent_rank, summary
from morgan_brain.logging_setup import configure_logging
from morgan_brain.models import Memory, MemoryQuery


async def lookup(row: dict[str, Any]) -> tuple[list[str], float, float]:
    context = build_memory_context(
        Settings(embedding_backend="none", temporal_db_url="sqlite:///:memory:")
    )
    identities: dict[str, str] = {}
    start = perf_counter()
    try:
        for session, turns in zip(
            row["haystack_session_ids"], row["haystack_sessions"], strict=True
        ):
            content = "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)
            identifier = await context.gate.store(Memory(user_id="public-eval", content=content))
            identities[identifier] = session
        indexed = perf_counter()
        result = await context.gate.recall(
            MemoryQuery(user_id="public-eval", text=row["question"], top_k=5, keyword_only=True)
        )
        elapsed = perf_counter()
        return (
            [identities[hit.id] for hit in result.memories],
            (elapsed - indexed) * 1000,
            (indexed - start) * 1000,
        )
    finally:
        context.conn.close()


def order(row: dict[str, Any]) -> str:
    return hashlib.sha256(f"morgan-gate-v1:{row['question_id']}".encode()).hexdigest()


async def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    samples: dict[str, list[Sample]] = {"gate": [], "recent": []}
    ingestion = []
    cases = sorted(rows, key=order)[:60]
    for row in cases:
        ranked, elapsed, load = await lookup(row)
        ingestion.append(load)
        gold = set(row["answer_session_ids"])
        for key, matches, timing in (("gate", ranked, elapsed), ("recent", recent_rank(row), 0.0)):
            metrics = None if row["question_id"].endswith("_abs") else measures(gold, matches)
            samples[key].append((metrics, not matches, timing))
    return {
        "modes": {key: summary(results) for key, results in samples.items()},
        "question_ids": [row["question_id"] for row in cases],
        "ingestion_total_ms": sum(ingestion),
    }


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    payload = args.dataset.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Expected the pinned LongMemEval-S release")
    print(json.dumps(asyncio.run(evaluate(json.loads(payload))), indent=2))


if __name__ == "__main__":
    main()
