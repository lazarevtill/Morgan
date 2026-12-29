"""Fixed 60-case comparison of explicit entity expansion vs keyword recall.

Optional benchmark-only dependency: tokenizers==0.22.1. No embedding or chat model.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from tokenizers import Tokenizer

from examples.benchmarks.entity_expansion_fixture import EntityExpansionFixture
from morgan_brain.eval.longmemeval_gate import order
from morgan_brain.eval.longmemeval_retrieval import SHA256, Sample, measures, summary
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.models import Memory, MemoryQuery

ROOT = Path(__file__).resolve().parents[2]
MODEL_RECEIPT = "docs/measurements/2026-12-team-handbook-full-corpora.json"
VOCABULARY_REFERENCE = MODEL_RECEIPT + "#runs[0].vocabulary_file_sha256"
K = 5
SEEDS = 3
BUDGET = 8192


def evidence_tokens(tokenizer: Tokenizer, memories: list[Memory]) -> int:
    envelope = json.dumps(
        [memory.model_dump(mode="json", exclude={"embedding"}) for memory in memories],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return len(tokenizer.encode(envelope, add_special_tokens=False).ids)


def package(tokenizer: Tokenizer, ranking: list[Memory]) -> tuple[list[Memory], int]:
    selected: list[Memory] = []
    seen: set[str] = set()
    for memory in ranking:
        if memory.id in seen:
            continue
        seen.add(memory.id)
        if evidence_tokens(tokenizer, [*selected, memory]) <= BUDGET:
            selected.append(memory)
        if len(selected) == K:
            break
    return selected, evidence_tokens(tokenizer, selected)


async def load_sessions(gate: MemoryGate, row: dict[str, Any]) -> dict[str, str]:
    identities: dict[str, str] = {}
    for index, (session, turns) in enumerate(
        zip(row["haystack_session_ids"], row["haystack_sessions"], strict=True)
    ):
        identifier = f"session-{index:06}"
        content = "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)
        await gate.store(Memory(id=identifier, user_id="public-eval", content=content))
        identities[identifier] = session
    return identities


def lane_receipt(
    tokenizer: Tokenizer, ranking: list[Memory], identities: dict[str, str], rank_ms: float
) -> dict[str, Any]:
    start = perf_counter()
    packed, tokens = package(tokenizer, ranking)
    return {
        "sessions": [identities[hit.id] for hit in packed],
        "tokens": tokens,
        "rank_ms": rank_ms,
        "package_ms": (perf_counter() - start) * 1000,
    }


async def lookup(row: dict[str, Any], tokenizer: Tokenizer) -> dict[str, Any]:
    fixture = EntityExpansionFixture(clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    try:
        gate = fixture.gate
        start = perf_counter()
        identities = await load_sessions(gate, row)
        indexed = perf_counter()
        baseline = (
            await gate.recall(
                MemoryQuery(user_id="public-eval", text=row["question"], top_k=K, keyword_only=True)
            )
        ).memories
        ranked = perf_counter()
        seed_ids = [memory.id for memory in baseline[:SEEDS]]
        neighbors = (
            await fixture.neighbors(
                user_id="public-eval", project="personal", seed_ids=seed_ids, limit=K - SEEDS
            )
            if seed_ids
            else []
        )
        expanded = perf_counter()
        lanes = {
            "baseline": lane_receipt(tokenizer, baseline, identities, (ranked - indexed) * 1000),
            "expanded": lane_receipt(
                tokenizer,
                [*baseline[:SEEDS], *(hit.memory for hit in neighbors), *baseline[SEEDS:]],
                identities,
                (expanded - indexed) * 1000,
            ),
        }
        return {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "gold": row["answer_session_ids"],
            "ingestion_ms": (indexed - start) * 1000,
            "neighbor_count": len(neighbors),
            "lanes": lanes,
        }
    finally:
        fixture.close()


def aggregates(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    comparisons = defaultdict(lambda: {"better": 0, "same": 0, "worse": 0})
    for row in receipts:
        answerable = not row["question_id"].endswith("_abs")
        measures_by_lane = {}
        for lane, result in row["lanes"].items():
            metric = measures(set(row["gold"]), result["sessions"]) if answerable else None
            measures_by_lane[lane] = metric
            sample = (metric, not result["sessions"], result["rank_ms"])
            for kind in ("all", row["question_type"]):
                grouped[kind][lane].append(sample)
        if answerable:
            before, after = (measures_by_lane[key][0] for key in ("baseline", "expanded"))
            verdict = "better" if after > before else "worse" if after < before else "same"
            for kind in ("all", row["question_type"]):
                comparisons[kind][verdict] += 1
    return {
        "groups": {
            kind: {lane: summary(samples) for lane, samples in lanes.items()}
            for kind, lanes in grouped.items()
        },
        "paired_recall": comparisons,
        "total_tokens": {
            lane: sum(row["lanes"][lane]["tokens"] for row in receipts)
            for lane in ("baseline", "expanded")
        },
        "with_neighbors": sum(row["neighbor_count"] > 0 for row in receipts),
        "ingestion_total_ms": sum(row["ingestion_ms"] for row in receipts),
    }


async def evaluate(rows: list[dict[str, Any]], tokenizer: Tokenizer) -> dict[str, Any]:
    receipts = []
    for row in sorted(rows, key=order)[:60]:
        receipts.append(await lookup(row, tokenizer))
    return {
        "dataset_sha256": SHA256,
        "vocabulary_reference": VOCABULARY_REFERENCE,
        "k": K,
        "seeds": SEEDS,
        "budget": BUDGET,
        "aggregate": aggregates(receipts),
        "cases": receipts,
    }


def main() -> None:
    configure_logging(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    payload = args.dataset.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Expected the pinned LongMemEval-S release")
    expected = json.loads((ROOT / MODEL_RECEIPT).read_text(encoding="utf-8"))["runs"][0]
    if (
        hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
        != expected["vocabulary_file_sha256"]
    ):
        raise ValueError("Expected the pinned tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    print(json.dumps(asyncio.run(evaluate(json.loads(payload), tokenizer)), indent=2))


if __name__ == "__main__":
    main()
