"""Offline FTS5 ablation, no corpus or query text printed or included in metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import statistics
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from morgan_brain.memory.store import fts

BASE = fts.to_match_query
TOK = re.compile(r"\w+", re.UNICODE)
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
ARMS = ("baseline", "unique", "stop", "unique_stop")


def expression(text: str, arm: str) -> str:
    if arm == "baseline":
        return BASE(text)
    tokens = TOK.findall(text)
    if arm in {"stop", "unique_stop"}:
        tokens = [t for t in tokens if t.lower() not in STOP] or tokens
    if arm in {"unique", "unique_stop"}:
        tokens = list(dict.fromkeys(tokens))
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def load_beir(archive: Path, name: str):
    with zipfile.ZipFile(archive) as z:

        def rows(part):
            with z.open(f"{name}/{part}.jsonl") as f:
                return [json.loads(line) for line in f]

        docs = {
            str(x["_id"]): " ".join((x.get("title", ""), x["text"])).strip() for x in rows("corpus")
        }
        queries = {str(x["_id"]): x["text"] for x in rows("queries")}
        gold = defaultdict(set)
        with z.open(f"{name}/qrels/test.tsv") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t"):
                if int(row["score"]) > 0:
                    gold[row["query-id"]].add(row["corpus-id"])
    return docs, [(q, queries[q], g) for q, g in sorted(gold.items())]


def load_rubq(directory):
    with zipfile.ZipFile(directory / "corpus.jsonl.zip") as z, z.open("corpus.jsonl") as source:
        docs = {
            str(x["_id"]): " ".join((x.get("title", ""), x["text"])).strip()
            for x in map(json.loads, source)
        }
    with (directory / "queries.jsonl").open(encoding="utf-8") as source:
        queries = {str(x["_id"]): x["text"] for x in map(json.loads, source)}
    gold = defaultdict(set)
    with (directory / "test.jsonl").open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            if row["score"] > 0:
                gold[row["query-id"]].add(row["corpus-id"])
    return docs, [(q, queries[q], g) for q, g in sorted(gold.items())]


def load_probes(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["corpus"], [
        (q["id"], q["query"], set(q["expected"])) for q in data["probes"] if q["expected"]
    ]


def load_scifact(directory):
    # Reuse the published fixed filter and labels, not a new selection.
    from examples.scifact_recall import select_inputs

    docs, examples, _ = select_inputs(directory)
    return docs, [(str(q), query, set(map(str, gold))) for q, query, gold in examples]


def metrics(ranking, gold):
    values = {}
    for k in (1, 5, 10, 20):
        selected = ranking[:k]
        matches = len(set(selected) & gold)
        values[f"recall@{k}"] = matches / len(gold)
        values[f"hit@{k}"] = float(matches > 0)
        values[f"ndcg@{k}"] = sum(
            1 / math.log2(i + 2) for i, d in enumerate(selected) if d in gold
        ) / sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    values["mrr@20"] = next((1 / (i + 1) for i, d in enumerate(ranking) if d in gold), 0.0)
    return values


def aggregate(rows):
    keys = rows[0]["metrics"]
    return {
        "n": len(rows),
        "metrics": {k: statistics.mean(r["metrics"][k] for r in rows) for k in keys},
        "p50_ms": statistics.median(r["ms"] for r in rows),
        "p95_ms": sorted(r["ms"] for r in rows)[math.ceil(len(rows) * 0.95) - 1],
        "errors": sum(r["error"] for r in rows),
    }


def run(name, docs, examples):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    index = fts.FtsIndex(conn)
    conn.executemany(
        "INSERT INTO fts_memories(memory_id,user_id,project,content,status,scope,author_id) "
        "VALUES (?,?,?,?,?,?,?)",
        ((i, "benchmark", name, text, "stored", "private", "") for i, text in sorted(docs.items())),
    )
    conn.commit()
    data = {a: [] for a in ARMS}
    for j, (qid, query, gold) in enumerate(examples):
        # Rotate arm order to reduce systematic warm-cache advantage.
        order = ARMS[j % len(ARMS) :] + ARMS[: j % len(ARMS)]
        n_tokens = len(TOK.findall(query))
        for arm in order:
            start = time.perf_counter()
            error = False
            try:
                # Exercise the exact FtsIndex.search SQL with one fixed query compiler replaced.
                with patch.object(
                    fts, "to_match_query", lambda value, arm=arm: expression(value, arm)
                ):
                    ranked = index.search(query, user_id="benchmark", project=name, top_k=21)
                ranked = [d for d in ranked if d != qid][:20] if name == "arguana" else ranked[:20]
            except sqlite3.Error:
                ranked = []
                error = True
            data[arm].append(
                {
                    "qid": qid,
                    "tokens": n_tokens,
                    "metrics": metrics(ranked, gold),
                    "ms": (time.perf_counter() - start) * 1000,
                    "error": error,
                }
            )
        if (j + 1) % 100 == 0:
            print(name, j + 1, "/", len(examples), flush=True)
    results = {}
    for arm, rows in data.items():
        sums = {"all": aggregate(rows)}
        for low, high in ((0, 16), (16, 64), (64, 128), (128, 10**6)):
            subset = [r for r in rows if low <= r["tokens"] < high]
            if subset:
                sums[f"tokens_{low}_{high - 1}"] = aggregate(subset)
        wins = {}
        for metric in ("hit@10", "recall@10", "ndcg@10", "mrr@20"):
            diffs = [
                a["metrics"][metric] - b["metrics"][metric]
                for a, b in zip(rows, data["baseline"], strict=True)
            ]
            wins[metric] = {
                "better": sum(d > 1e-10 for d in diffs),
                "worse": sum(d < -1e-10 for d in diffs),
                "same": sum(abs(d) <= 1e-10 for d in diffs),
            }
        results[arm] = {"groups": sums, "paired": wins}
    conn.close()
    return {
        "documents": len(docs),
        "queries": len(examples),
        "unavailable_gold_queries": sum(not g <= docs.keys() for _, _, g in examples),
        "sqlite": sqlite3.sqlite_version,
        "arms": results,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("arguana", "fiqa", "scifact", "rubq", "probes"))
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.name == "scifact":
        docs, examples = load_scifact(args.source)
        h = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(args.source.glob("*.jsonl"))
        }
    elif args.name == "rubq":
        docs, examples = load_rubq(args.source)
        h = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(args.source.iterdir())
            if f.is_file()
        }
    elif args.name == "probes":
        docs, examples = load_probes(args.source)
        h = {args.source.name: hashlib.sha256(args.source.read_bytes()).hexdigest()}
    else:
        docs, examples = load_beir(args.source, args.name)
        h = {args.source.name: hashlib.sha256(args.source.read_bytes()).hexdigest()}
    result = run(args.name, docs, examples)
    result["source_sha256"] = h
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.name, "complete", flush=True)


if __name__ == "__main__":
    main()
