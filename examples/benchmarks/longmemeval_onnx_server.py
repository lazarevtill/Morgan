"""Loopback ONNX embedding server for the LongMemEval team-notes benchmark only.

examples/team-memory/onnx_eval_server.py with three benchmark knobs: thread count,
token window, and query/passage prefixes for models trained with them (e5). Morgan
has no prefix setting, so this server adds the query prefix to inputs that are
exactly a LongMemEval question and the passage prefix to every other input. That
emulates a prefix-aware deployment; it is not configurable in Morgan today.

Optional dependencies: onnxruntime, tokenizers and NumPy. Not a production server.
"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

SERVER = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "team-memory/onnx_eval_server.py")
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Contains model.onnx and tokenizer.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--questions", type=Path, help="LongMemEval JSON; questions are queries")
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--passage-prefix", default="")
    args = parser.parse_args()
    questions: set[str] = set()
    if args.questions:
        with args.questions.open(encoding="utf-8") as source:
            questions = {q["question"] for q in json.load(source)}
    tokenizer, session = SERVER["load_model"](
        args.model_dir, max_length=args.max_length, threads=args.threads
    )

    def prefixed(text: str) -> str:
        return (args.query_prefix if text in questions else args.passage_prefix) + text

    SERVER["serve"](
        "/v1/embeddings",
        256 * 1024,
        lambda request: SERVER["texts_of"](request, "input", model=args.model, limit=16),
        lambda texts: SERVER["embeddings"](tokenizer, session, [prefixed(t) for t in texts]),
    )


if __name__ == "__main__":
    main()
