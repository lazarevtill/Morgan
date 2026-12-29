"""Optional offline vector-authorization check with the already-pinned local ONNX assets.

No downloads, HTTP calls, private text, or changes to an existing database. Install the
optional ONNX dependencies separately if authorized; this script never installs them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import runpy
import sqlite3
import tempfile
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from typing import Any

from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.vectors import SqliteVectorIndex, VectorRecord

ROOT = Path(__file__).resolve().parents[2]
MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
RECEIPT = ROOT / "docs/measurements/2026-12-team-handbook-full-corpora.json"
TEXTS = [
    "How can I undo a software deployment?",
    "Restore the earlier release from the previous marker.",
    "Recovery instructions for a prior build.",
]


def _expected_model(directory: Path) -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    row = next(r for r in receipt["runs"] if r["model"] == MODEL)
    for filename, field in (
        ("model.onnx", "model_sha256"),
        ("tokenizer.json", "vocabulary_file_sha256"),
    ):
        with (directory / filename).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != row[field]:
                raise ValueError(f"Local file does not match pinned receipt: {filename}")


async def panel(vectors: list[list[float]]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="morgan-vector-authorization-") as tmp:
        conn = open_db(str(Path(tmp) / "fixture.db"))
        try:
            query, first, second = vectors
            index = SqliteVectorIndex(conn, dim=len(query))
            for name, vector in (("first", first), ("second", second)):
                await index.upsert(
                    VectorRecord(id=name, user_id="alice", project="work", vector=vector)
                )

            async def rank():
                return await index.search(user_id="alice", project="work", vector=query, top_k=2)

            before = await rank()
            if len(before) != 2 or any(hit.score >= 0.999 for hit in before):
                raise AssertionError("Fixture must contain two less-than-exact permitted hits")
            # Reuse the query's measured vector for every exact-match forbidden candidate.
            for user, scope in (("bob", "work"), ("alice", "family"), ("alice", "personal")):
                for i in range(32):
                    await index.upsert(
                        VectorRecord(
                            id=f"{user}-{scope}-{i}", user_id=user, project=scope, vector=query
                        )
                    )
            after = await rank()
            if before != after or {hit.id for hit in after} != {"first", "second"}:
                raise AssertionError("Foreign exact matches changed scoped vector results")
            return {
                "before": [{"id": hit.id, "score": hit.score} for hit in before],
                "after": [{"id": hit.id, "score": hit.score} for hit in after],
                "foreign_exact_candidates": 96,
                "dimension": len(query),
                "sqlite": sqlite3.sqlite_version,
                "sqlite_vec": version("sqlite-vec"),
                "onnxruntime": version("onnxruntime"),
                "tokenizers": version("tokenizers"),
                "numpy": version("numpy"),
                "model": MODEL,
                "model_pin": str(RECEIPT.relative_to(ROOT)),
            }
        finally:
            conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    _expected_model(args.model_dir)
    # Reuse the repository's operator-reviewed offline CPU embedding implementation.
    backend = runpy.run_path(str(ROOT / "examples/team-memory/onnx_eval_server.py"))
    tokenizer, session = backend["load_model"](args.model_dir, max_length=128, threads=2)
    rows = backend["embeddings"](tokenizer, session, TEXTS)["data"]
    result = asyncio.run(panel([row["embedding"] for row in rows]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
