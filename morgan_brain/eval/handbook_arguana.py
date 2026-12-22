"""Offline-labelled retrieval using a pinned public BEIR ArguAna archive."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from morgan_brain.logging_setup import configure_logging
from morgan_brain.providers.embeddings import OpenAICompatEmbedder, RetryBudget
from morgan_brain.team_handbook import CHUNK_CHARS, Chunk, HandbookEmbedding, HandbookIndex

ARCHIVE_SHA256 = "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b"
N_QUERIES = 96
N_CHUNKS = 496
LIMIT = 10


def _order(identifier: str) -> str:
    return hashlib.sha256(f"morgan-arguana-v1:{identifier}".encode()).hexdigest()


def _text(value: str) -> str:
    return " ".join(value.split())[:CHUNK_CHARS]


def _read_archive(path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Archive is not the pinned BEIR ArguAna release")
    with ZipFile(path) as archive:
        corpus = {
            doc["_id"]: _text(f"{doc['title']}\n{doc['text']}")
            for doc in map(json.loads, archive.read("arguana/corpus.jsonl").splitlines())
        }
        queries = {
            doc["_id"]: _text(doc["text"])
            for doc in map(json.loads, archive.read("arguana/queries.jsonl").splitlines())
        }
        gold: dict[str, set[str]] = defaultdict(set)
        with archive.open("arguana/qrels/test.tsv") as raw, io.TextIOWrapper(raw) as tsv:
            for row in csv.DictReader(tsv, delimiter="\t"):
                if int(row["score"]) > 0:
                    gold[row["query-id"]].add(row["corpus-id"])
    return corpus, queries, gold


def load_sample(path: Path) -> tuple[tuple[Chunk, ...], dict[str, tuple[str, str]], int]:
    corpus, queries, gold = _read_archive(path)
    positives: set[str] = set()
    pairs: dict[str, tuple[str, str]] = {}
    for query_id in sorted(gold, key=_order):
        if len(gold[query_id]) != 1 or query_id in positives:
            continue
        target = next(iter(gold[query_id]))
        if target == query_id or target in pairs:
            continue
        pairs[query_id] = (queries[query_id], target)
        positives.add(target)
        if len(pairs) == N_QUERIES:
            break
    if len(pairs) != N_QUERIES:
        raise ValueError("Unexpected number of eligible benchmark queries")
    distractors = sorted(corpus.keys() - pairs.keys() - positives, key=_order)
    paths = {
        doc: f"{number:04}.md"
        for number, doc in enumerate(
            sorted(positives | set(distractors[: N_CHUNKS - len(positives)]), key=_order)
        )
    }
    chunks = tuple(Chunk("arguana", "", paths[doc], "", 1, 1, corpus[doc]) for doc in paths)
    return (
        chunks,
        {query_id: (query, paths[target]) for query_id, (query, target) in pairs.items()},
        len(positives),
    )


def score_ranks(ranks: list[int]) -> dict[str, float | int]:
    return {
        "hit_at_1": ranks.count(1),
        "hit_at_3": sum(0 < rank <= 3 for rank in ranks),
        "hit_at_10": sum(rank > 0 for rank in ranks),
        "mrr_at_10": sum(1 / rank for rank in ranks if rank) / len(ranks),
        "ndcg_at_10": sum(1 / math.log2(rank + 1) for rank in ranks if rank) / len(ranks),
    }


async def _evaluate_mode(
    index: HandbookIndex, probes: dict[str, tuple[str, str]], mode: str
) -> dict[str, object]:
    rows: list[dict[str, str | int]] = []
    latencies: list[float] = []
    ranks: list[int] = []
    for query_id, (query, target) in probes.items():
        start = perf_counter()
        result = await index.search(query, LIMIT)
        latencies.append((perf_counter() - start) * 1_000)
        if result["mode"] != mode or not isinstance(result["matches"], list):
            raise RuntimeError(f"Benchmark fell out of {mode}")
        hits = [item["path"] for item in result["matches"]]
        rank = hits.index(target) + 1 if target in hits else 0
        ranks.append(rank)
        rows.append({"query_id": query_id, "rank": rank})
    return {
        **score_ranks(ranks),
        "median_ms": median(latencies),
        "ranks": rows,
    }


async def evaluate(path: Path, embed: HandbookEmbedding) -> dict[str, object]:
    chunks, probes, positives = load_sample(path)
    provider = OpenAICompatEmbedder(
        embed.local_endpoint(),
        embed.model,
        budget=RetryBudget(5, 1, 0.1, 0.2, 3),
        setting="benchmark endpoint",
        key_setting="unused",
        trust_env=False,
    )
    index = HandbookIndex(chunks, provider)
    results = {}
    prepare_ms = 0.0
    for mode in ("lexical_only", "hybrid"):
        if mode == "hybrid":
            start = perf_counter()
            await index.prepare()
            prepare_ms = (perf_counter() - start) * 1_000
        results[mode] = await _evaluate_mode(index, probes, mode)
    return {
        "archive_sha256": ARCHIVE_SHA256,
        "chunks": len(chunks),
        "relevant_chunks": positives,
        "queries": len(probes),
        "model": embed.model,
        "prepare_ms": prepare_ms,
        "modes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    configure_logging()
    embedding = HandbookEmbedding(endpoint=args.endpoint, model=args.model)
    print(json.dumps(asyncio.run(evaluate(args.archive, embedding)), indent=2))


if __name__ == "__main__":
    main()
