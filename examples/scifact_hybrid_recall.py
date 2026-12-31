"""Offline pinned SciFact evidence retrieval with Morgan's actual embedding provider."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import structlog

from examples.scifact_recall import (
    NOW,
    ingest_baseline,
    score_queries,
    select_inputs,
    summarize,
)
from morgan_brain.composition import build_memory_context
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.models import Memory, MemoryQuery, MemorySource, OriginKind
from morgan_brain.providers.wire import (
    EmbeddingSpaceMismatch,
    ProviderRefused,
    ProviderReplyInvalid,
    ProviderUnreachable,
)
from morgan_brain.surfaces.team_models import StoreSettings
from morgan_brain.team_handbook import HandbookEmbedding

try:
    import resource
except ImportError:
    resource = None

FILES = {
    "corpus.jsonl": "b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62",
    "claims_dev.jsonl": "86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217",
}
SELECTION = "9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde"
MODEL = "paraphrase-MiniLM-L3-v2"


def verify_data(directory: Path) -> None:
    for filename, expected in FILES.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Input does not match the pinned SciFact release")


async def ingest(gate: MemoryGate, documents: dict[str, str]) -> float:
    started = time.perf_counter()
    for index, (identity, text) in enumerate(sorted(documents.items()), 1):
        await gate.store(
            Memory(
                id=identity,
                user_id="benchmark",
                project="scifact",
                created_at=NOW,
                content=text,
                source=MemorySource.TOOL_OBSERVED,
                origin_kind=OriginKind.IMPORT,
                author_id="public:scifact",
            )
        )
        if index % 500 == 0:
            print(f"stored {index}/{len(documents)}", file=sys.stderr, flush=True)
    return time.perf_counter() - started


async def hybrid_queries(gate: MemoryGate, examples: list) -> tuple[list, list, list]:
    rows, times = [], []
    failures = []
    for identity, query, gold in examples:
        started = time.perf_counter()
        try:
            outcome = await gate.recall(
                MemoryQuery(
                    user_id="benchmark",
                    project="scifact",
                    text=query,
                    top_k=20,
                    keyword_only=False,
                    effective_at=NOW,
                )
            )
        except (
            EmbeddingSpaceMismatch,
            ProviderRefused,
            ProviderReplyInvalid,
            ProviderUnreachable,
        ) as exc:
            # Failed provider/recall calls remain in the planned denominator, not lexical retries.
            print(f"hybrid request failed: {type(exc).__name__}", file=sys.stderr)
            failures.append(identity)
            rows.append(([], gold))
        else:
            if outcome.reason == "keyword_only":
                failures.append(identity)
                rows.append(([], gold))
            else:
                rows.append(([entry.id for entry in outcome.memories], gold))
        times.append(time.perf_counter() - started)
    return rows, times, failures


def pair_counts(reference: list, candidate: list) -> dict[str, dict[str, int]]:
    """Per-query differences in the number of relevant abstracts retrieved."""
    counts = {}
    for k in (1, 5, 10, 20):
        changes = [
            len(set(b[:k]) & gold) - len(set(a[:k]) & gold)
            for (a, gold), (b, _) in zip(reference, candidate, strict=True)
        ]
        counts[str(k)] = {
            "wins": sum(delta > 0 for delta in changes),
            "ties": sum(delta == 0 for delta in changes),
            "losses": sum(delta < 0 for delta in changes),
        }
    return counts


def query_receipt(examples: list, rankings: dict[str, list]) -> list[dict]:
    """Retain public claim IDs, gold counts and relevant ranks, never document/claim text."""
    return [
        {
            "claim_id": identity,
            "gold_documents": len(gold),
            "relevant_ranks": {
                mode: [i for i, doc in enumerate(rows[index][0], 1) if doc in gold]
                for mode, rows in rankings.items()
            },
        }
        for index, (identity, _, gold) in enumerate(examples)
    ]


def settings(endpoint: str) -> StoreSettings:
    validated = HandbookEmbedding(endpoint=endpoint, model=MODEL).local_endpoint()
    return StoreSettings(
        temporal_db_url="sqlite:///:memory:",
        embedding_backend="provider",
        embedding_model=MODEL,
        embedding_dim=384,
        embedding_endpoint=validated,
        embedding_query_prefix="",
        recall_floor_margin=None,
        embedding_timeout_seconds=5,
        embedding_retry_budget_seconds=5,
        embedding_unreachable_budget_seconds=0.5,
    )


def peak_rss_bytes(platform: str, max_rss: int) -> int | None:
    """Normalize documented Linux (KiB) and macOS (bytes) units; otherwise unknown."""
    if platform == "linux":
        return max_rss * 1024
    if platform == "darwin":
        return max_rss
    return None


async def main(directory: Path, endpoint: str) -> None:
    verify_data(directory)
    documents, examples, result = select_inputs(directory)
    if (
        result["selection_ids_sha256"] != SELECTION
        or len(documents) != 4401
        or len(examples) != 158
    ):
        raise ValueError("Unexpected deterministic selection")
    ctx = build_memory_context(
        settings(endpoint), trust_env=False, max_response_bytes=2 * 1024 * 1024
    )
    try:
        with closing(sqlite3.connect(":memory:")) as baseline:
            baseline_time = ingest_baseline(baseline, documents)
            hybrid_time = await ingest(ctx.gate, documents)
            baseline_rows, keyword_rows = await score_queries(baseline, ctx.gate, examples)
            hybrid_rows, hybrid_times, failures = await hybrid_queries(ctx.gate, examples)
        result["standalone_fts5_bm25"] = summarize(*baseline_rows, baseline_time)
        result["morgan_keyword_only"] = summarize(*keyword_rows, hybrid_time)
        result["morgan_hybrid"] = summarize(hybrid_rows, hybrid_times, hybrid_time)
        # Keyword and hybrid use one populated vector-bearing Morgan database.
        result["morgan_shared_index_build_seconds"] = hybrid_time
        result["morgan_keyword_only"].pop("ingest_seconds")
        result["morgan_hybrid"].pop("ingest_seconds")
        result["hybrid_vs_keyword_query_counts"] = pair_counts(keyword_rows[0], hybrid_rows)
        result["hybrid_failures"] = len(failures)
        result["hybrid_failed_claim_ids"] = failures
        result["per_query"] = query_receipt(
            examples, {"fts5": baseline_rows[0], "keyword": keyword_rows[0], "hybrid": hybrid_rows}
        )
        result["first_hybrid_query_ms"] = 1000 * hybrid_times[0]
        result["max_hybrid_query_ms"] = 1000 * max(hybrid_times)
        result["morgan_db_allocated_bytes"] = (
            ctx.conn.execute("PRAGMA page_count").fetchone()[0]
            * ctx.conn.execute("PRAGMA page_size").fetchone()[0]
        )
        result["process_peak_rss_platform"] = sys.platform
        result["process_peak_rss_bytes"] = None
        if resource is not None:
            result["process_peak_rss_bytes"] = peak_rss_bytes(
                sys.platform, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            )
        print(json.dumps(result, indent=2))
    finally:
        ctx.conn.close()


if __name__ == "__main__":
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--endpoint", required=True, help="Explicit local MiniLM embedding API")
    args = parser.parse_args()
    asyncio.run(main(args.data, args.endpoint))
