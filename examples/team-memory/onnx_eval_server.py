"""Loopback-only reference backend for the synthetic handbook benchmark.

Optional dependencies: onnxruntime, tokenizers and NumPy. Not a production server.
Only use operator-reviewed local ONNX files and the published synthetic inputs.
The other local ONNX servers in examples/ reuse the functions above `main`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def load_model(directory: Path, *, max_length: int = 128, threads: int = 2) -> tuple[Any, Any]:
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=max_length)
    if tokenizer.padding is None:
        for label in ("[PAD]", "<pad>"):
            if (index := tokenizer.token_to_id(label)) is not None:
                tokenizer.enable_padding(pad_id=index, pad_token=label)
                break
        else:
            raise ValueError("Tokenizer does not have a known padding ID")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def infer(tokenizer: Any, session: Any, rows: list[Any]) -> tuple[Any, Any]:
    """The model's first output for a batch of texts or text pairs, and the attention mask."""
    batch = tokenizer.encode_batch(rows)
    attention = np.asarray([row.attention_mask for row in batch], dtype=np.int64)
    values = {
        "attention_mask": attention,
        "input_ids": np.asarray([row.ids for row in batch], dtype=np.int64),
        "token_type_ids": np.asarray([row.type_ids for row in batch], dtype=np.int64),
    }
    output = session.run(None, {item.name: values[item.name] for item in session.get_inputs()})[0]
    return output, attention


def embeddings(tokenizer: Any, session: Any, texts: list[str]) -> dict[str, Any]:
    hidden, attention = infer(tokenizer, session, texts)
    vectors = (hidden * attention[:, :, None]).sum(1) / attention.sum(1)[:, None]
    return {"data": [{"index": i, "embedding": row.tolist()} for i, row in enumerate(vectors)]}


def texts_of(request: dict[str, Any], field: str, *, model: str, limit: int) -> list[str]:
    texts = request[field]
    if request["model"] != model or not isinstance(texts, list) or not 1 <= len(texts) <= limit:
        raise ValueError("Unsupported request")
    if not all(isinstance(text, str) for text in texts):
        raise TypeError("Expected text")
    return texts


def serve[T](
    path: str, max_body: int, read: Callable[[Any], T], answer: Callable[[T], dict[str, Any]]
) -> None:
    """Answer POST *path* on a free loopback port, which is printed. A bad request gets 400."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:  # One line per request is noise here.
            pass

        def body(self) -> bytes:
            length = int(self.headers["Content-Length"])
            if self.path != path or not 1 <= length <= max_body:
                raise ValueError("Unsupported request")
            return self.rfile.read(length)

        def do_POST(self) -> None:
            try:
                inputs = read(json.loads(self.body()))
            except (TypeError, KeyError, ValueError):
                self.send_error(400)
                return
            body = json.dumps(answer(inputs)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        print(server.server_port, flush=True)
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Contains model.onnx and tokenizer.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-length", type=int, default=128, help="tokens read of each text")
    args = parser.parse_args()
    tokenizer, session = load_model(args.model_dir, max_length=args.max_length)
    serve(
        "/v1/embeddings",
        64 * 1024,
        lambda request: texts_of(request, "input", model=args.model, limit=16),
        lambda texts: embeddings(tokenizer, session, texts),
    )


if __name__ == "__main__":
    main()
