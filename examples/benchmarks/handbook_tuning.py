"""Offline dev/test tuning of Team Handbook hybrid ranking on public corpora.

Reuses examples/team-memory/handbook_full_corpus.py for the 1,200-character texts, BM25
terms, identifier rule, ONNX runtime, pooling and metrics. Adds BM25 k1/b, RRF k, a lexical
weight, the cosine floor, model prefixes, a token cap, cached vectors, BEIR dev labels and
RuBQ 2.0 (Russian; `rubq-en` asks its English question translations, cross-lingual).
Select parameters on dev splits; score test splits once.
Optional dependencies: numpy, onnxruntime and tokenizers.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import runpy
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from morgan_brain.team_handbook import IDENTIFIER

RUNNER = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "team-memory/handbook_full_corpus.py")
)
K = RUNNER["K"]
# Fusing each list's first DEPTH entries (plus exact-key matches) is exact for the top 10
# while k <= DEPTH - 20: anything deeper scores below the tenth result.
DEPTH = 1000
RUBQ = {  # ai-forever/rubq-retrieval@89e8d7cb (MTEB test); RuBQ 2.0 dev/test@fade3eae
    "corpus.jsonl.zip": "e85e25931deacb6e6406bb4431c73098a29b405d11073f0ef44f9ada5f401ca8",
    "queries.jsonl": "a301a33bd980ddbb702c70cf7fdd8dbc465bb904f61aac712c3faadcb2f7a7ac",
    "test.jsonl": "a8f525cde91f3f5f14553a4426a88a542d496601cf29d01217feea8f837b4e3b",
    "RuBQ_2.0_dev.json": "6cd20dcfad3404736691c5dcee271d19f579b6c5755a1aad4c4de644bc9dfd05",
    "RuBQ_2.0_test.json": "63d9e32a1bdefb2de713a9ccf3a0f9f0a4a48f2fdddd35b3908d6846b63dc85b",
}
METRICS = ("hit_at_1", "hit_at_3", "hit_at_10", "ndcg_at_10", "recall_at_10", "mrr_at_10")


def checked(path: Path, digest: str) -> Path:
    if RUNNER["sha256_path"](path) != digest:
        raise ValueError(f"Unexpected checksum: {path.name}")
    return path


def labels(rows) -> dict[str, dict[str, int]]:
    gold: dict[str, dict[str, int]] = defaultdict(dict)
    for query, doc, relevance in rows:
        if int(relevance) > 0:
            gold[str(query)][str(doc)] = int(relevance)
    return gold


def load_rubq(dataset: str, path: Path, split: str):
    """RuBQ; the dev split uses RuBQ 2.0 `with_answer` paragraphs as labels."""
    text = RUNNER["normalized"]
    files = {name: checked(path / name, digest) for name, digest in RUBQ.items()}
    with ZipFile(files["corpus.jsonl.zip"]) as archive, archive.open("corpus.jsonl") as raw:
        documents = {d["_id"]: text(f"{d['title']} {d['text']}") for d in map(json.loads, raw)}
    if split == "test":
        rows = files["queries.jsonl"].read_text(encoding="utf-8").splitlines()
        queries = {r["_id"]: text(r["text"]) for r in map(json.loads, rows)}
        rows = files["test.jsonl"].read_text(encoding="utf-8").splitlines()
        gold = labels((r["query-id"], r["corpus-id"], r["score"]) for r in map(json.loads, rows))
    else:
        dev = json.loads(files["RuBQ_2.0_dev.json"].read_text(encoding="utf-8"))
        queries = {str(r["uid"]): text(r["question_text"]) for r in dev}
        gold = labels(
            (r["uid"], doc, 1) for r in dev for doc in r["paragraphs_uids"]["with_answer"]
        )
    if dataset == "rubq-en":
        original = json.loads(files[f"RuBQ_2.0_{split}.json"].read_text(encoding="utf-8"))
        queries = {str(r["uid"]): text(r["question_eng"]) for r in original}
    if not gold or not gold.keys() <= queries.keys():
        raise ValueError("Invalid query references")
    return RUNNER["Corpus"](documents, queries, gold)


def load(dataset: str, path: Path, split: str):
    """Documents, queries and positive labels."""
    source = load_rubq if dataset.startswith("rubq") else RUNNER["load"]
    return source(dataset, path, split)


class Query:
    """One query's lexical and dense ranks over both top-DEPTH lists and exact-key matches."""

    def __init__(self, text: str, scores, exact, dense, semantic) -> None:
        lexical = RUNNER["positive_ranks"](scores, 0)
        self.lookup = IDENTIFIER.fullmatch(text.strip()) is not None
        tops = [lexical[:DEPTH], np.flatnonzero(exact)]
        if semantic is not None:
            tops.append(semantic[:DEPTH])
        self.ids = np.unique(np.concatenate(tops))
        self.lexical = self._positions(lexical, len(scores))
        self.semantic = None if semantic is None else self._positions(semantic, len(scores))
        self.cosine = None if dense is None else dense[self.ids]
        self.exact = exact[self.ids]

    def _positions(self, order, size: int):
        ranks = np.full(size, np.inf)
        ranks[order] = np.arange(1, len(order) + 1)
        return ranks[self.ids]

    def top(self, k: float, lexical_weight: float, floor: float | None):
        """Service order: exact key count, weighted RRF, index. floor None: lexical only."""
        scores = lexical_weight / (k + self.lexical)
        if floor is not None:
            scores = scores + np.where(self.cosine > floor, 1.0 / (k + self.semantic), 0.0)
        allowed = (scores > 0) & (self.exact > 0) if self.lookup else scores > 0
        ids, scores, exact = self.ids[allowed], scores[allowed], self.exact[allowed]
        return ids[np.lexsort((ids, -scores, -exact))[:K]]


def same_as_published(text: str, scores, exact, dense, query: Query) -> None:
    """At the service defaults, the top 10 must equal the published runner's, query by query."""
    lists = [RUNNER["positive_ranks"](scores, 0)]
    checks = [(lists[:], None)]
    if dense is not None:
        checks.append(([*lists, RUNNER["positive_ranks"](dense, 0.2)], 0.2))
    for ranks, floor in checks:
        if RUNNER["fused"](text, exact, *ranks).tolist() != query.top(60, 1, floor).tolist():
            raise RuntimeError("Ranking differs from the published runner")


def encode(texts: list[str], args, prefix: str):
    session, tokenizer = RUNNER["model"](args.model_dir, args.threads)
    tokenizer.enable_truncation(max_length=args.tokens)
    return RUNNER["embed"]([prefix + t for t in texts], session, tokenizer, args.batch)


def cached(path: Path, compute):
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors = compute()
    np.save(path, vectors)
    return vectors


def vectors(args, texts: list[str], questions: list[str]):
    """Cached document and query vectors."""
    corpus = f"{args.cache}/{args.dataset.removesuffix('-en')}-{args.name}-t{args.tokens}"
    stem = f"{args.cache}/{args.dataset}-{args.name}-t{args.tokens}"
    docs = cached(Path(f"{corpus}.docs.npy"), lambda: encode(texts, args, args.doc_prefix))
    found = cached(
        Path(f"{stem}.{args.split}.npy"), lambda: encode(questions, args, args.query_prefix)
    )
    return docs, found


def cosines(docs, found):
    # Same 32-query blocks as the published runner, so float64 cosines are identical.
    for offset in range(0, len(found), 32):
        for row in found[offset : offset + 32] @ docs.T:
            yield row.copy()


def grid(args) -> list[dict]:
    fusion = [(60.0, 1.0, None)]
    if args.model_dir:
        fusion = list(itertools.product(args.rrf_k, args.lexical_weight, args.floor))
    return [
        {"k1": k1, "b": b, "rrf_k": k, "lexical_weight": w, "floor": f}
        for k1, b, (k, w, f) in itertools.product(args.k1, args.b, fusion)
    ]


def rank_all(lexical, weights: dict, text: str, position: int | None, dense) -> dict:
    """One question's ranks for every BM25 setting; *position* is a document to leave out."""
    if dense is not None and position is not None:
        dense[position] = 0
    semantic = None if dense is None else RUNNER["positive_ranks"](dense, 0)
    ranked = {}
    for pair, posts in weights.items():
        scores, exact = lexical.rank(text, posts)
        if position is not None:
            scores[position] = 0
        ranked[pair] = Query(text, scores, exact, dense, semantic)
        if pair == (1.2, 0.75):
            same_as_published(text, scores, exact, dense, ranked[pair])
    return ranked


def measure(config: dict, ranked: list[dict], gold: list[dict], doc_ids: list[str]) -> dict:
    fusion = config["rrf_k"], config["lexical_weight"], config["floor"]
    per_query = [
        RUNNER["score"](labels, [doc_ids[i] for i in r[config["k1"], config["b"]].top(*fusion)])
        for labels, r in zip(gold, ranked, strict=True)
    ]
    return config | dict(zip(METRICS, np.mean(per_query, axis=0).tolist(), strict=True))


def run(args) -> dict:
    corpus = load(args.dataset, args.data, args.split)
    doc_ids, query_ids = sorted(corpus.documents), sorted(corpus.gold)
    # BEIR's default evaluator drops a document with the query's ID; RuBQ numbers its
    # questions and paragraphs independently, so the mask would remove unrelated text.
    positions = {} if args.dataset.startswith("rubq") else {d: i for i, d in enumerate(doc_ids)}
    texts = [f"\n\n{corpus.documents[d]}" for d in doc_ids]
    questions = [corpus.queries[q] for q in query_ids]
    lexical = RUNNER["OfflineLexical"](texts)
    result = {
        "dataset": args.dataset,
        "split": args.split,
        "documents": len(doc_ids),
        "queries": len(query_ids),
        "model": args.name,
    }
    dense = itertools.repeat(None, len(query_ids))
    if args.model_dir:
        dense = cosines(*vectors(args, texts, questions))
        result |= {
            "model_sha256": RUNNER["sha256_path"](args.model_dir / "model.onnx"),
            "tokens": args.tokens,
            "query_prefix": args.query_prefix,
            "doc_prefix": args.doc_prefix,
        }
    weights = {pair: lexical.weights(*pair) for pair in itertools.product(args.k1, args.b)}
    ranked = [
        rank_all(lexical, weights, text, positions.get(query_id), row)
        for query_id, text, row in zip(query_ids, questions, dense, strict=True)
    ]
    gold = [corpus.gold[q] for q in query_ids]
    return result | {"configs": [measure(c, ranked, gold, doc_ids) for c in grid(args)]}


def latency(args) -> dict:
    """Single-query embedding latency and one 512-chunk cold index in 16-chunk requests.

    The service embeds handbook chunks 16 per request, so per-request times are reported.
    Load averages are recorded because a shared CPU changes every timing.
    """
    corpus = load(args.dataset, args.data, args.split)
    session, tokenizer = RUNNER["model"](args.model_dir, args.threads)
    tokenizer.enable_truncation(max_length=args.tokens)
    inputs = [item.name for item in session.get_inputs()]
    embed = RUNNER["embed_batch"]
    load_before = os.getloadavg()
    timings = []
    for query in sorted(corpus.gold)[: args.samples]:
        start = perf_counter()
        embed(session, tokenizer, [args.query_prefix + corpus.queries[query]], inputs)
        timings.append((perf_counter() - start) * 1000)
    chunks = [f"{args.doc_prefix}\n\n{corpus.documents[d]}" for d in sorted(corpus.documents)[:512]]
    batches = []
    for offset in range(0, len(chunks), 16):
        start = perf_counter()
        embed(session, tokenizer, chunks[offset : offset + 16], inputs)
        batches.append(perf_counter() - start)
    return {
        "dataset": args.dataset,
        "model": args.name,
        "threads": args.threads,
        "tokens": args.tokens,
        "queries": len(timings),
        "query_ms_median": median(timings),
        "query_ms_p95": p95(timings),
        "index_512_chunks_seconds": sum(batches),
        "batch_16_seconds_median": median(batches),
        "batch_16_seconds_p95": p95(batches),
        "batch_16_seconds_max": max(batches),
        "load_average_1_5_15_before": load_before,
        "load_average_1_5_15_after": os.getloadavg(),
    }


def p95(values: list[float]) -> float:
    return sorted(values)[int(0.95 * len(values))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "latency"))
    parser.add_argument("dataset", choices=(*RUNNER["ARCHIVES"], "rubq", "rubq-en"))
    parser.add_argument("data", type=Path, help="BEIR zip, or a directory with the RUBQ files")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--model-dir", type=Path, help="model.onnx and tokenizer.json; omit: BM25")
    parser.add_argument("--name", default="bm25", help="Cache key: change it with any prefix")
    parser.add_argument("--cache", type=Path, help="Vector cache directory")
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--doc-prefix", default="")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--k1", type=float, nargs="+", default=[1.2])
    parser.add_argument("--b", type=float, nargs="+", default=[0.75])
    parser.add_argument("--rrf-k", type=float, nargs="+", default=[60.0])
    parser.add_argument("--lexical-weight", type=float, nargs="+", default=[1.0])
    parser.add_argument("--floor", type=float, nargs="+", default=[0.2])
    args = parser.parse_args()
    if args.command == "run" and args.model_dir and not args.cache:
        parser.error("--model-dir needs --cache for the vectors")
    if min(args.floor) < 0 or max(args.rrf_k) > DEPTH - 20 or min(args.lexical_weight) < 0:
        parser.error("Use floors >= 0 (masked IDs score 0), k <= 980 and weights >= 0")
    print(json.dumps(run(args) if args.command == "run" else latency(args), indent=1))


if __name__ == "__main__":
    main()
