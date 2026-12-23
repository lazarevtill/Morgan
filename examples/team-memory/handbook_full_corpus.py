"""Offline full-corpus BEIR retrieval; does not alter the team service's section limit.

Uses a pinned local ONNX model. This is ranking evaluation, not a service load test.
Optional dependencies: numpy, onnxruntime and tokenizers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from morgan_brain.team_handbook import CHUNK_CHARS, IDENTIFIER, _terms

ARCHIVES = {
    "arguana": "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b",
    "fiqa": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
}
K = 10


def normalized(value: str) -> str:
    return " ".join(value.split())[:CHUNK_CHARS]


@dataclass(frozen=True)
class Corpus:
    documents: dict[str, str]
    queries: dict[str, str]
    gold: dict[str, dict[str, int]]

    @property
    def qrels_outside_corpus(self) -> int:
        return sum(doc not in self.documents for labels in self.gold.values() for doc in labels)


def load(dataset: str, path: Path, split: str = "test") -> Corpus:
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVES[dataset]:
            raise ValueError("Expected the pinned BEIR archive")
    with ZipFile(path) as archive:
        with archive.open(f"{dataset}/corpus.jsonl") as raw:
            documents = {
                str(doc["_id"]): normalized(f"{doc['title']} {doc['text']}")
                for doc in map(json.loads, raw)
            }
        with archive.open(f"{dataset}/queries.jsonl") as raw:
            queries = {str(row["_id"]): normalized(row["text"]) for row in map(json.loads, raw)}
        gold = defaultdict(dict)
        with archive.open(f"{dataset}/qrels/{split}.tsv") as raw, io.TextIOWrapper(raw) as tsv:
            for row in csv.DictReader(tsv, delimiter="\t"):
                relevance = int(row["score"])
                if relevance > 0:
                    gold[row["query-id"]][row["corpus-id"]] = relevance
    if not gold or not gold.keys() <= queries.keys():
        raise ValueError("Invalid BEIR query references")
    return Corpus(documents, queries, gold)


class OfflineLexical:
    """Same BM25 and identifier rules as Team Handbook, using vectorized postings."""

    def __init__(self, texts: list[str]) -> None:
        self.size = len(texts)
        posts = defaultdict(list)
        self.identifiers = defaultdict(list)
        lengths = []
        for index, text in enumerate(texts):
            counts = Counter(_terms(text))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                posts[term].append((index, count))
            for identifier in set(IDENTIFIER.findall(text.casefold())):
                self.identifiers[identifier].append(index)
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.counts = {term: np.asarray(rows, dtype=np.intp).T for term, rows in posts.items()}
        self.posts = self.weights(1.2, 0.75)

    def weights(self, k1: float, b: float):
        norms = k1 * ((1 - b) + b * self.lengths / (self.lengths.mean() or 1))
        posts = {}
        for term, (indices, counts) in self.counts.items():
            idf = math.log1p((self.size - len(indices) + 0.5) / (len(indices) + 0.5))
            posts[term] = indices, idf * ((k1 + 1) * counts) / (counts + norms[indices])
        return posts

    def rank(self, query: str, posts=None):
        posts = self.posts if posts is None else posts
        scores = np.zeros(self.size, dtype=np.float64)
        exact = np.zeros(self.size, dtype=np.intp)
        for term in sorted(set(_terms(query)) & posts.keys()):
            indices, weights = posts[term]
            scores[indices] += weights
        for key in set(IDENTIFIER.findall(query.casefold())):
            exact[self.identifiers.get(key, [])] += 1
        return scores, exact


def positive_ranks(scores, floor: float):
    indices = np.flatnonzero(scores > floor)
    return indices[np.argsort(-scores[indices], kind="stable")]


def fused(query: str, exact, *ranks, k: int = 60):
    # 60 reproduces the published measurement; the service fuses with team_handbook.RRF_K.
    scores = np.zeros(len(exact), dtype=np.float64)
    for indices in ranks:
        scores[indices] += 1.0 / (k + 1.0 + np.arange(len(indices)))
    allowed = (scores > 0) & (exact > 0) if IDENTIFIER.fullmatch(query.strip()) else scores > 0
    indices = np.flatnonzero(allowed)
    return indices[np.lexsort((indices, -scores[indices], -exact[indices]))[:K]]


def embed_batch(session, tokenizer: Tokenizer, texts: list[str], inputs: list[str]):
    encoded = tokenizer.encode_batch(texts)
    mask = np.asarray([row.attention_mask for row in encoded], dtype=np.int64)
    values = {
        "attention_mask": mask,
        "input_ids": np.asarray([row.ids for row in encoded], dtype=np.int64),
        "token_type_ids": np.asarray([row.type_ids for row in encoded], dtype=np.int64),
    }
    hidden = session.run(None, {name: values[name] for name in inputs})[0]
    vectors = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or np.any(norms == 0):
        raise ValueError("Invalid model vectors")
    return vectors / norms[:, None]


def embed(texts: list[str], session, tokenizer: Tokenizer, batch: int):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    output = None
    inputs = [item.name for item in session.get_inputs()]
    for offset in range(0, len(order), batch):
        ids = order[offset : offset + batch]
        vectors = embed_batch(session, tokenizer, [texts[i] for i in ids], inputs)
        if output is None:
            output = np.empty((len(texts), vectors.shape[1]), dtype=np.float64)
        output[ids] = vectors
    if output is None:
        raise ValueError("No documents to embed")
    return output


def model(directory: Path, threads: int):
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    if tokenizer.padding is None:
        for token in ("[PAD]", "<pad>"):
            if (index := tokenizer.token_to_id(token)) is not None:
                tokenizer.enable_padding(pad_id=index)
                break
        else:
            raise ValueError("Missing padding token")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return session, tokenizer


def score(labels: dict[str, int], matches: list[str]) -> tuple[float, ...]:
    relevant = [(rank, labels[doc]) for rank, doc in enumerate(matches, 1) if doc in labels]
    positions = [rank for rank, _ in relevant]
    return (
        float(1 in positions),
        float(any(rank <= 3 for rank in positions)),
        float(bool(positions)),
        sum(r / math.log2(rank + 1) for rank, r in relevant)
        / sum(
            r / math.log2(rank + 1)
            for rank, r in enumerate(sorted(labels.values(), reverse=True)[:K], 1)
        ),
        len(relevant) / len(labels),
        1 / positions[0] if positions else 0.0,
    )


def rank_query(text, lexical, dense, self_position):
    start = perf_counter()
    lexical_scores, exact = lexical.rank(text)
    if self_position is not None:
        lexical_scores[self_position] = dense[self_position] = 0
    ordered = positive_ranks(lexical_scores, 0)
    bm25 = fused(text, exact, ordered)
    end_bm25 = perf_counter()
    hybrid = fused(text, exact, ordered, positive_ranks(dense, 0.2))
    return (bm25, end_bm25 - start), (hybrid, perf_counter() - start)


def dense_groups(query_vectors, doc_vectors):
    for offset in range(0, len(query_vectors), 32):
        start = perf_counter()
        similarities = query_vectors[offset : offset + 32] @ doc_vectors.T
        dense_seconds = (perf_counter() - start) / len(similarities)
        for row in similarities:
            yield row, dense_seconds


@dataclass
class Metrics:
    scores: list[tuple[float, ...]] = field(default_factory=list)
    milliseconds: list[float] = field(default_factory=list)

    def add(self, labels, doc_ids, timing, dense_seconds: float = 0.0) -> None:
        indices, seconds = timing
        self.scores.append(score(labels, [doc_ids[i] for i in indices]))
        self.milliseconds.append((seconds + dense_seconds) * 1000)

    def summary(self) -> dict[str, float]:
        names = ("hit_at_1", "hit_at_3", "hit_at_10", "ndcg_at_10", "recall_at_10", "mrr_at_10")
        return {
            **dict(zip(names, np.mean(self.scores, axis=0).tolist(), strict=True)),
            "median_ranking_ms": median(self.milliseconds),
        }


def compare(corpus: Corpus, lexical: OfflineLexical, doc_vectors, query_vectors):
    doc_ids = sorted(corpus.documents)
    positions = {doc: i for i, doc in enumerate(doc_ids)}
    lexical_metrics, hybrid_metrics = Metrics(), Metrics()
    for query_id, (dense, dense_seconds) in zip(
        sorted(corpus.gold), dense_groups(query_vectors, doc_vectors), strict=True
    ):
        bm25, hybrid = rank_query(corpus.queries[query_id], lexical, dense, positions.get(query_id))
        lexical_metrics.add(corpus.gold[query_id], doc_ids, bm25)
        hybrid_metrics.add(corpus.gold[query_id], doc_ids, hybrid, dense_seconds)
    return {"bm25": lexical_metrics.summary(), "hybrid": hybrid_metrics.summary()}


def evaluate(args):
    corpus = load(args.dataset, args.archive)
    doc_text = [f"\n\n{corpus.documents[doc]}" for doc in sorted(corpus.documents)]
    query_text = [corpus.queries[query] for query in sorted(corpus.gold)]
    start = perf_counter()
    lexical = OfflineLexical(doc_text)
    lexical_seconds = perf_counter() - start
    session, tokenizer = model(args.model_dir, args.threads)
    start = perf_counter()
    doc_vectors = embed(doc_text, session, tokenizer, args.batch)
    query_vectors = embed(query_text, session, tokenizer, args.batch)
    return {
        "dataset": args.dataset,
        "archive_sha256": ARCHIVES[args.dataset],
        "model": args.model,
        "model_sha256": sha256_path(args.model_dir / "model.onnx"),
        "vocabulary_file_sha256": sha256_path(args.model_dir / "tokenizer.json"),
        "documents": len(corpus.documents),
        "queries": len(corpus.gold),
        "qrels_outside_corpus": corpus.qrels_outside_corpus,
        "lexical_build_seconds": lexical_seconds,
        "embed_all_seconds": perf_counter() - start,
        "modes": compare(corpus, lexical, doc_vectors, query_vectors),
    }


def sha256_path(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
