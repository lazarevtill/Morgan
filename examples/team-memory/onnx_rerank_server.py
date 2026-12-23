"""Loopback-only reference reranker for the handbook benchmark. Not a production server.

Optional dependencies: onnxruntime, tokenizers and NumPy. Expects a cross-encoder export with
`model.onnx` and `tokenizer.json`; only use operator-reviewed local files.
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path
from typing import Any

SERVER = runpy.run_path(str(Path(__file__).with_name("onnx_eval_server.py")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256, help="tokens read of each pair")
    args = parser.parse_args()
    tokenizer, session = SERVER["load_model"](
        args.model_dir, max_length=args.max_length, threads=args.threads
    )

    def read_pairs(request: dict[str, Any]) -> list[tuple[str, str]]:
        documents = SERVER["texts_of"](request, "documents", model=args.model, limit=32)
        if not isinstance(request["query"], str):
            raise TypeError("Expected text")
        return [(request["query"], text) for text in documents]

    def scores(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        logits = SERVER["infer"](tokenizer, session, pairs)[0][:, -1]
        return {
            "results": [
                {"index": i, "relevance_score": float(score)} for i, score in enumerate(logits)
            ]
        }

    SERVER["serve"]("/v1/rerank", 256 * 1024, read_pairs, scores)


if __name__ == "__main__":
    main()
