"""Offline SciFact dev evidence-document retrieval; no corpus shipped or printed."""

import asyncio
import hashlib
import json
import math
import re
import sqlite3
import statistics
import sys
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import structlog

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemoryQuery, MemorySource

NOW = datetime(2026, 12, 20, tzinfo=UTC)
SAFE_EXCLUSION = re.compile(
    r"\b(?:virus|viral|viruses|virolog\w*|pathogen\w*|virulen\w*|bacteri\w*|"
    r"anthrax|botulin\w*|toxin\w*|bio\w*weapon\w*|weapon\w*|explosiv\w*|"
    r"cyber\w*|exploit\w*|password\w*|credential\w*|intrusion\w*|malware)\b",
    re.IGNORECASE,
)
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
    ]
)
KS = (1, 5, 10, 20)


def load(directory, filename):
    with (directory / filename).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def query_words(text):
    return sorted(set(re.findall(r"\w+", text.lower())) - STOP)


def measure(rows):
    out = {}
    for k in KS:
        out[f"recall@{k}"] = statistics.mean(len(set(r[:k]) & g) / len(g) for r, g in rows)
        out[f"hit@{k}"] = statistics.mean(bool(set(r[:k]) & g) for r, g in rows)
        out[f"all_evidence@{k}_multi"] = statistics.mean(
            g <= set(r[:k]) for r, g in rows if len(g) > 1
        )
        out[f"ndcg@{k}"] = statistics.mean(
            sum(1 / math.log2(i + 2) for i, d in enumerate(r[:k]) if d in g)
            / sum(1 / math.log2(i + 2) for i in range(min(k, len(g))))
            for r, g in rows
        )
    out["mrr@20"] = statistics.mean(
        next((1 / (i + 1) for i, d in enumerate(r) if d in g), 0) for r, g in rows
    )
    return out


def select_inputs(directory):
    docs = {
        str(d["doc_id"]): d["title"] + "\n" + "\n".join(d["abstract"])
        for d in load(directory, "corpus.jsonl")
    }
    claims = load(directory, "claims_dev.jsonl")
    filtered = {i: d for i, d in docs.items() if not SAFE_EXCLUSION.search(d)}
    examples = [
        (d["id"], d["claim"], set(d["evidence"]))
        for d in claims
        if d["evidence"]
        and set(d["evidence"]) <= filtered.keys()
        and not SAFE_EXCLUSION.search(d["claim"])
    ]
    metadata = {
        "corpus_count": len(docs),
        "corpus_included": len(filtered),
        "dev_count": len(claims),
        "dev_with_gold": sum(bool(x["evidence"]) for x in claims),
        "included_queries": len(examples),
        "multi_document_queries": sum(len(g) > 1 for _, _, g in examples),
        "selection_ids_sha256": hashlib.sha256(
            json.dumps([i for i, _, _ in examples]).encode()
        ).hexdigest(),
    }
    return filtered, examples, metadata


def ingest_baseline(conn, filtered):
    conn.execute("CREATE VIRTUAL TABLE corpus USING fts5(id UNINDEXED, text, tokenize='unicode61')")
    t = time.perf_counter()
    conn.executemany("INSERT INTO corpus VALUES (?,?)", sorted(filtered.items()))
    return time.perf_counter() - t


async def ingest_morgan(conn, filtered):
    gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: NOW))
    t = time.perf_counter()
    for i, doc in sorted(filtered.items()):
        await gate.store(
            Memory(
                id=i,
                user_id="benchmark",
                project="scifact",
                created_at=NOW,
                content=doc,
                source=MemorySource.TOOL_OBSERVED,
                author_id="public:scifact",
            )
        )
    return gate, time.perf_counter() - t


async def score_queries(conn, gate, examples):
    baselines, morgan = [], []
    bt, mt = [], []
    for _, query, gold in examples:
        start = time.perf_counter()
        words = query_words(query)
        q = " OR ".join('"' + term + '"' for term in words)
        ranking = conn.execute(
            "SELECT id FROM corpus WHERE corpus MATCH ? ORDER BY bm25(corpus),id LIMIT 20", (q,)
        ).fetchall()
        bt.append(time.perf_counter() - start)
        baselines.append(([r[0] for r in ranking], gold))
        start = time.perf_counter()
        hits = await gate.recall(
            MemoryQuery(
                user_id="benchmark",
                project="scifact",
                text=query,
                top_k=20,
                keyword_only=True,
                effective_at=NOW,
            )
        )
        mt.append(time.perf_counter() - start)
        morgan.append(([m.id for m in hits.memories], gold))
    return (baselines, bt), (morgan, mt)


def summarize(rows, times, ingest):
    return {
        **measure(rows),
        "ingest_seconds": ingest,
        "query_p50_ms": 1000 * statistics.median(times),
        "query_p95_ms": 1000 * sorted(times)[math.ceil(0.95 * len(times)) - 1],
    }


async def main(directory):
    filtered, examples, result = select_inputs(directory)
    with closing(sqlite3.connect(":memory:")) as baseline, closing(open_db(":memory:")) as memory:
        baseline_ingest = ingest_baseline(baseline, filtered)
        gate, morgan_ingest = await ingest_morgan(memory, filtered)
        baseline_queries, morgan_queries = await score_queries(baseline, gate, examples)
    result["standalone_fts5_bm25"] = summarize(*baseline_queries, baseline_ingest)
    result["morgan_keyword_only"] = summarize(*morgan_queries, morgan_ingest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    asyncio.run(main(Path(sys.argv[1])))
