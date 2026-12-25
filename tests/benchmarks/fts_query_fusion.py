"""Fixed-vector RRF ablation; public/synthetic inputs, no external providers."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fts_query_quality import ARMS, expression, load_probes, load_rubq, load_scifact, metrics

from morgan_brain.memory.recall.fusion import reciprocal_rank_fusion
from morgan_brain.memory.store import fts


def order_key(value):
    return hashlib.sha256(value.encode()).digest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=("scifact", "rubq", "probes"))
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    runner_path = (
        Path(__file__).resolve().parents[2] / "examples/team-memory/handbook_full_corpus.py"
    )
    spec = importlib.util.spec_from_file_location("handbook_full_corpus", runner_path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the repository's offline embedding helper")
    expected = (
        (
            "7b411e18f5974428b388be5667cf76d57c2a52968e1d6b0153a30a8ccfb34204",
            "a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393",
        )
        if a.dataset == "scifact"
        else (
            "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
            "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
        )
    )
    actual = tuple(
        hashlib.sha256((a.model / file).read_bytes()).hexdigest()
        for file in ("model.onnx", "tokenizer.json")
    )
    if actual != expected:
        raise ValueError("Model or tokenizer does not match the pinned benchmark assets")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    docs, examples = {"scifact": load_scifact, "rubq": load_rubq, "probes": load_probes}[a.dataset](
        a.source
    )
    if a.dataset == "rubq":
        examples = sorted(examples, key=lambda row: order_key(row[0]))[:200]
        needed = set().union(*(gold for _, _, gold in examples))
        others = sorted(docs.keys() - needed, key=order_key)[:800]
        docs = {i: docs[i] for i in sorted(needed | set(others)) if i in docs}
    ids = sorted(docs)
    session, tokenizer = runner.model(a.model, 2)
    doc_vectors = runner.embed([docs[i] for i in ids], session, tokenizer, 48)
    query_vectors = runner.embed([q for _, q, _ in examples], session, tokenizer, 48)
    print(a.dataset, "embedded", len(ids), len(examples), flush=True)
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    index = fts.FtsIndex(conn)
    conn.executemany(
        "INSERT INTO fts_memories(memory_id,user_id,project,content,status,scope,author_id) "
        "VALUES (?,?,?,?,?,?,?)",
        ((i, "benchmark", a.dataset, docs[i], "stored", "private", "") for i in ids),
    )
    conn.commit()
    result = {arm: [] for arm in ARMS}
    for qv, (_, q, gold) in zip(query_vectors, examples, strict=True):
        scores = doc_vectors @ qv
        dense = [ids[i] for i in np.argsort(-scores, kind="stable")[:20]]
        for arm in ARMS:
            with patch.object(fts, "to_match_query", lambda value, arm=arm: expression(value, arm)):
                keywords = index.search(q, user_id="benchmark", project=a.dataset, top_k=20)
            out = reciprocal_rank_fusion([dense, keywords])[:10]
            result[arm].append(metrics(out, gold))
    summary = {}
    for arm, rows in result.items():
        summary[arm] = {
            key: float(np.mean([r[key] for r in rows]))
            for key in ("recall@1", "recall@5", "recall@10", "ndcg@10", "hit@10")
        }
        for key in ("recall@10", "ndcg@10"):
            diffs = [r[key] - base[key] for r, base in zip(rows, result["baseline"], strict=True)]
            summary[arm][f"{key}_paired"] = {
                "better": sum(d > 1e-10 for d in diffs),
                "worse": sum(d < -1e-10 for d in diffs),
                "same": sum(abs(d) <= 1e-10 for d in diffs),
            }
    out = {
        "dataset": a.dataset,
        "documents": len(ids),
        "queries": len(examples),
        "query_ids_sha256": hashlib.sha256(
            json.dumps([x[0] for x in examples]).encode()
        ).hexdigest(),
        "model_sha256": hashlib.sha256((a.model / "model.onnx").read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256((a.model / "tokenizer.json").read_bytes()).hexdigest(),
        "rrf_k": 60,
        "candidate_k": 20,
        "output_k": 10,
        "floor_disabled": True,
        "arms": summary,
    }
    a.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(a.dataset, "fusion complete", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
