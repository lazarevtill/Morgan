"""Research-only offline HotpotQA evidence retrieval, not a ReLay-LM implementation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import structlog
from tokenizers import Tokenizer

from examples.scifact_recall import SAFE_EXCLUSION
from morgan_brain.composition import build_memory_module
from morgan_brain.memory.credentials import CredentialRefused, refuse_credentials
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemoryQuery, MemorySource, OriginKind

try:
    import resource
except ImportError:
    resource = None

NOW = datetime(2026, 12, 30, tzinfo=UTC)
DATA = {
    "cohort.json": "3a1fb6a277a808d8ccb8fd536e8d87f51a49e75588aefa0b7addd5ef93558b58",
    "corpus.jsonl": "eff88ea792fec473cdbbbb67157e31882eeaf0bd7869b2b3b36cf6bed12d281d",
}
# Public artifact SHA-256 checksums, in standard digest/filename order.
MODEL_SHA256SUMS = (
    ("7b411e18f5974428b388be5667cf76d57c2a52968e1d6b0153a30a8ccfb34204", "model.onnx"),
    ("a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393", "tokenizer.json"),
)
MODELS = {filename: digest for digest, filename in MODEL_SHA256SUMS}
KS = (1, 5, 10, 20)
OWNER, PROJECT = "offline-research", "hotpotqa"
LIMIT = 128
CANDIDATES = 50
TEXT_BUDGET = 1024
SELECTION = "2e98e216365760c692c3fec65461cf142a4c3da74ec5983a904fac479a2d24d0"


def verify(directory, hashes):
    for name, expected in hashes.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Pinned artifact checksum mismatch")


def admitted(value):
    if not value or SAFE_EXCLUSION.search(value):
        return False
    try:
        refuse_credentials(value)
    except CredentialRefused:
        return False
    return True


def inputs(directory):
    verify(directory, DATA)
    source = json.loads((directory / "cohort.json").read_bytes())
    original_docs = [
        json.loads(line) for line in (directory / "corpus.jsonl").read_bytes().splitlines()
    ]
    if len(original_docs) != 12715 or len(source["queries"]) != 256:
        raise ValueError("Unexpected original cohort")
    docs = [(str(d["id"]), d["text"]) for d in original_docs if admitted(d["text"])]
    ids = {i for i, _ in docs}
    queries = [
        (q["source_id"], q["question"], {str(i) for i in q["gold_ids"]})
        for q in source["queries"]
        if admitted(q["question"]) and q["gold_ids"] and {str(i) for i in q["gold_ids"]} <= ids
    ]
    if len(ids) != len(docs) or len({q[0] for q in queries}) != len(queries):
        raise ValueError("Duplicate identity")
    selection = hashlib.sha256(json.dumps([q[0] for q in queries]).encode()).hexdigest()
    if selection != SELECTION or len(docs) != 12597 or len(queries) != 253:
        raise ValueError("Unexpected frozen safety-screened selection")
    exclusions = {
        "question_screened": sum(not admitted(q["question"]) for q in source["queries"]),
        "missing_gold_after_screen": sum(
            not {str(i) for i in q["gold_ids"]} <= ids for q in source["queries"]
        ),
        "empty_gold": sum(not q["gold_ids"] for q in source["queries"]),
        "distinct_removed_gold_ids": len(
            {str(i) for q in source["queries"] for i in q["gold_ids"]} - ids
        ),
    }
    return docs, queries, selection, exclusions


def unit(values):
    length = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(length, 1e-12)


class Encoder:
    """Pinned existing CPU ONNX; no network/provider or remote model."""

    def __init__(self, directory):
        verify(directory, MODELS)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=LIMIT)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.cache = {}

    def encode(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        special = np.asarray([e.special_tokens_mask for e in encoded], dtype=np.int64)
        hidden = self.session.run(
            ["last_hidden_state"],
            {
                "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.asarray([e.type_ids for e in encoded], dtype=np.int64),
            },
        )[0]
        pooled = unit((hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]).astype(np.float32)
        tokens = [
            unit(h[(m == 1) & (sp == 0)]).astype(np.float16)
            for h, m, sp in zip(hidden, mask, special, strict=True)
        ]
        if not np.isfinite(pooled).all() or any(
            len(t) == 0 or not np.isfinite(t).all() for t in tokens
        ):
            raise ValueError("Nonfinite or empty embeddings")
        return pooled, tokens, mask.sum(1).tolist()

    async def embed(self, text):
        if text not in self.cache:
            self.cache[text] = self.encode([text])[0][0]
        return self.cache[text].tolist()

    async def embed_batch(self, texts):
        return [await self.embed(t) for t in texts]


def build_dense(encoder, documents):
    started = time.perf_counter()
    pooled, tokens, lengths = [], [], []
    for offset in range(0, len(documents), 32):
        batch = [value for _, value in documents[offset : offset + 32]]
        vectors, words, sizes = encoder.encode(batch)
        encoder.cache.update(zip(batch, vectors, strict=True))
        pooled.extend(vectors)
        tokens.extend(words)
        lengths.extend(sizes)
        if offset and offset % 1024 == 0:
            print(f"Encoded {offset}/{len(documents)}", file=sys.stderr, flush=True)
    return np.stack(pooled), tokens, lengths, time.perf_counter() - started


async def store(gate, identity, content, *, scope=(OWNER, PROJECT), revises=None):
    owner, project = scope
    await gate.store(
        Memory(
            id=identity,
            user_id=owner,
            project=project,
            content=content,
            created_at=NOW,
            source=MemorySource.TOOL_OBSERVED,
            origin_kind=OriginKind.IMPORT,
            author_id="public:hotpotqa",
            revises_event_ids=revises or [],
        )
    )


async def rank(gate, text, keyword, *, owner=OWNER, project=PROJECT):
    result = await gate.recall(
        MemoryQuery(
            user_id=owner,
            project=project,
            text=text,
            top_k=20,
            keyword_only=keyword,
            effective_at=NOW,
        )
    )
    if not keyword and result.reason == "keyword_only":
        raise RuntimeError("Unexpected lexical fallback")
    return [m.id for m in result.memories]


async def scope_controls(encoder):
    conn = open_db(":memory:")
    gate = MemoryGate(build_memory_module(conn, embedder=encoder, dim=384, clock=lambda: NOW))
    try:
        await store(gate, "old", "Fixture fruit monthly amount ten.")
        await store(gate, "new", "Fixture fruit monthly amount twenty.", revises=["old"])
        await store(
            gate, "foreign", "Fixture fruit monthly amount twenty.", scope=("foreign", PROJECT)
        )
        await store(
            gate, "other", "Fixture fruit monthly amount twenty.", scope=(OWNER, "unrelated")
        )
        before = await rank(gate, "Fixture fruit monthly amount", False)
        if "new" not in before or {"old", "foreign", "other"} & set(before):
            raise ValueError("Correction/scope control failed")
        await gate.forget(user_id=OWNER, project=PROJECT)
        after = await rank(gate, "Fixture fruit monthly amount", False)
        if (
            after
            or "other"
            not in await rank(gate, "Fixture fruit monthly amount", False, project="unrelated")
            or "foreign"
            not in await rank(gate, "Fixture fruit monthly amount", False, owner="foreign")
        ):
            raise ValueError("Disposable project forget scope control failed")
        return {
            "current_not_old": True,
            "foreign_not_returned": True,
            "forgotten_empty": True,
            "unrelated_retained": True,
        }
    finally:
        conn.close()


def order(scores, ids, maximum):
    return sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))[:maximum]


def late_rank(query_words, token_bank, candidate_indices, ids):
    # Frozen pooled-cosine shortlist only; MaxSim is not per-generation retrieval.
    q = query_words.astype(np.float32)
    scores = [
        float((q @ token_bank[i].astype(np.float32).T).max(axis=1).mean())
        for i in candidate_indices
    ]
    return [
        ids[candidate_indices[i]] for i in order(scores, [ids[j] for j in candidate_indices], 20)
    ]


def whole_prefix(ranking, counts, budget=TEXT_BUDGET):
    """Retain whole ranked sources until next would exceed this proxy budget."""
    kept, used = [], 0
    for identity in ranking:
        length = counts[identity]
        if used + length > budget:
            break
        kept.append(identity)
        used += length
    return kept, used


def stats(rows, elapsed, token_counts, full_counts):
    result = {}
    for k in KS:
        result[f"recall@{k}"] = statistics.mean(len(set(r[:k]) & g) / len(g) for r, g in rows)
        result[f"all_support@{k}"] = statistics.mean(g <= set(r[:k]) for r, g in rows)
        result[f"encoder_capped_wordpieces@{k}_mean"] = statistics.mean(
            sum(token_counts[i] for i in r[:k]) for r, _ in rows
        )
    result["mrr@20"] = statistics.mean(
        next((1 / (i + 1) for i, d in enumerate(r) if d in g), 0) for r, g in rows
    )
    packed = [(whole_prefix(ranking, full_counts), gold) for ranking, gold in rows]
    result["whole_source_budget_recall"] = statistics.mean(
        len(set(kept) & gold) / len(gold) for (kept, _), gold in packed
    )
    result["whole_source_budget_all_support"] = statistics.mean(
        gold <= set(kept) for (kept, _), gold in packed
    )
    result["whole_source_budget_mean_used"] = statistics.mean(used for (_, used), _ in packed)
    result["whole_source_budget_mean_sources"] = statistics.mean(
        len(kept) for (kept, _), _ in packed
    )
    result["full_source_wordpieces@20_mean"] = statistics.mean(
        sum(full_counts[i] for i in ranking) for ranking, _ in rows
    )
    return {**result, **timings(elapsed)}


def timings(elapsed):
    values = sorted(1000 * x for x in elapsed)
    return {
        "p50_ms": statistics.median(values),
        "p95_ms": values[math.ceil(0.95 * len(values)) - 1],
        "first_ms": elapsed[0] * 1000,
    }


@dataclass
class Corpus:
    documents: list[tuple[str, str]]
    queries: list[tuple[str, str, set[str]]]
    selection: str
    exclusions: dict[str, int]


@dataclass
class DenseBank:
    ids: list[str]
    pooled: np.ndarray
    words: list[np.ndarray]
    counts: dict[str, int]
    full_counts: dict[str, int]
    build_time: float


LANES = ("keyword", "hybrid", "cosine", "late_proxy")


@dataclass
class QueryResults:
    lanes: dict[str, list[tuple[list[str], set[str]]]] = field(
        default_factory=lambda: {mode: [] for mode in LANES}
    )
    times: dict[str, list[float]] = field(default_factory=lambda: {mode: [] for mode in LANES})
    qtimes: list[float] = field(default_factory=list)
    per_query: list[dict] = field(default_factory=list)


def prepare_bank(encoder, model, documents):
    ids = [i for i, _ in documents]
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    full_counts = {
        identity: len(tokenizer.encode(content, add_special_tokens=False).ids)
        for identity, content in documents
    }
    pooled, tokens, lengths, build_time = build_dense(encoder, documents)
    return DenseBank(
        ids, pooled, tokens, dict(zip(ids, lengths, strict=True)), full_counts, build_time
    )


async def ingest_corpus(gate, documents):
    start = time.perf_counter()
    for identity, content in documents:
        await store(gate, identity, content)
    ingest = time.perf_counter() - start
    print("actual Morgan store completed", file=sys.stderr, flush=True)
    return ingest


async def rank_query(gate, encoder, bank, question, results):
    start = time.perf_counter()
    q, words, _ = encoder.encode([question])
    encoder.cache[question] = q[0]
    results.qtimes.append(time.perf_counter() - start)
    start = time.perf_counter()
    indices = order(bank.pooled @ q[0], bank.ids, CANDIDATES)
    rankings = {"cosine": [bank.ids[i] for i in indices[:20]]}
    results.times["cosine"].append(time.perf_counter() - start)
    start = time.perf_counter()
    rankings["late_proxy"] = late_rank(words[0], bank.words, indices, bank.ids)
    results.times["late_proxy"].append(time.perf_counter() - start + results.times["cosine"][-1])
    for mode in ("keyword", "hybrid"):
        start = time.perf_counter()
        rankings[mode] = await rank(gate, question, mode == "keyword")
        results.times[mode].append(time.perf_counter() - start)
    return rankings


def record_query(results, bank, query, rankings):
    identity, _, gold = query
    for mode, ranking in rankings.items():
        if any(i not in bank.counts for i in ranking):
            raise ValueError("Forbidden or unindexed result")
        results.lanes[mode].append((ranking, gold))
    results.per_query.append(
        {
            "question_id": identity,
            "gold_count": len(gold),
            "whole_budget_relevant_count": {
                m: len(set(whole_prefix(r, bank.full_counts)[0]) & gold)
                for m, r in rankings.items()
            },
            "relevant_ranks": {
                m: [i for i, d in enumerate(r, 1) if d in gold] for m, r in rankings.items()
            },
        }
    )


async def measure_queries(gate, encoder, bank, queries):
    results = QueryResults()
    for query in queries:
        rankings = await rank_query(gate, encoder, bank, query[1], results)
        record_query(results, bank, query, rankings)
    return results


async def evaluate(encoder, bank, corpus):
    conn = open_db(":memory:")
    try:
        gate = MemoryGate(build_memory_module(conn, embedder=encoder, dim=384, clock=lambda: NOW))
        ingest = await ingest_corpus(gate, corpus.documents)
        results = await measure_queries(gate, encoder, bank, corpus.queries)
        db_bytes = (
            conn.execute("PRAGMA page_count").fetchone()[0]
            * conn.execute("PRAGMA page_size").fetchone()[0]
        )
    finally:
        conn.close()
    return ingest, results, db_bytes


def measurements(bank, results):
    return {
        "query_encode": timings(results.qtimes),
        "metrics": {
            k: stats(v, results.times[k], bank.counts, bank.full_counts)
            for k, v in results.lanes.items()
        },
        "semantic_end_to_end_ms": {
            mode: timings([a + b for a, b in zip(results.times[mode], results.qtimes, strict=True)])
            for mode in ("cosine", "hybrid", "late_proxy")
        },
    }


async def main(data, model):
    corpus = Corpus(*inputs(data))
    cold = time.perf_counter()
    encoder = Encoder(model)
    startup = time.perf_counter() - cold
    bank = prepare_bank(encoder, model, corpus.documents)
    ingest, results, db_bytes = await evaluate(encoder, bank, corpus)
    report = {
        "corpus_original": 12715,
        "queries_original": 256,
        "corpus_included": len(corpus.documents),
        "queries_included": len(corpus.queries),
        "selection_sha256": corpus.selection,
        "exclusions": corpus.exclusions,
        "whole_source_budget_wordpieces": TEXT_BUDGET,
        "all_queries_gold_count_gt1": sum(len(g) > 1 for _, _, g in corpus.queries),
        "encoder_model": "paraphrase-MiniLM-L3-v2",
        "encoder_startup_s": startup,
        "embedding_build_s": bank.build_time,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "morgan_index_s": ingest,
        "morgan_db_bytes": db_bytes,
        "cosine_vectors_bytes": bank.pooled.nbytes,
        "late_proxy_token_bytes": sum(t.nbytes for t in bank.words),
        **measurements(bank, results),
        "scope_controls": await scope_controls(encoder),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if resource is not None and sys.platform == "linux"
        else None,
        "per_query": results.per_query,
        "model_answer_accuracy": None,
        "relay_lm_executed": False,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.data, args.model))
