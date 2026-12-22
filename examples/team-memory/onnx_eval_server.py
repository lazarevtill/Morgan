"""Loopback-only reference backend for the synthetic handbook benchmark.

Optional dependencies: onnxruntime, tokenizers and NumPy. Not a production server.
Only use operator-reviewed local ONNX files and the published synthetic inputs.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Contains model.onnx and tokenizer.json")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    padding = tokenizer.padding
    if padding is None:
        for label in ("[PAD]", "<pad>"):
            if (index := tokenizer.token_to_id(label)) is not None:
                tokenizer.enable_padding(pad_id=index)
                break
        else:
            raise ValueError("Tokenizer does not have a known padding ID")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.model_dir / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    class Embeddings(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            inputs = self.read_inputs()
            if inputs is None:
                self.send_error(400)
                return

            batch = tokenizer.encode_batch(inputs)
            attention = np.asarray([row.attention_mask for row in batch], dtype=np.int64)
            values = {
                "attention_mask": attention,
                "input_ids": np.asarray([row.ids for row in batch], dtype=np.int64),
                "token_type_ids": np.asarray([row.type_ids for row in batch], dtype=np.int64),
            }
            hidden = session.run(
                None, {item.name: values[item.name] for item in session.get_inputs()}
            )[0]
            vectors = (hidden * attention[:, :, None]).sum(1) / attention.sum(1)[:, None]
            body = json.dumps(
                {"data": [{"index": i, "embedding": row.tolist()} for i, row in enumerate(vectors)]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def read_inputs(self) -> list[str] | None:
            try:
                length = int(self.headers["Content-Length"])
                if self.path != "/v1/embeddings" or not 1 <= length <= 64 * 1024:
                    return None
                request = json.loads(self.rfile.read(length))
                inputs = request["input"]
                if request["model"] != args.model or not isinstance(inputs, list):
                    return None
            except (TypeError, KeyError, ValueError):
                return None
            if not 1 <= len(inputs) <= 16 or not all(isinstance(row, str) for row in inputs):
                return None
            return inputs

    with HTTPServer(("127.0.0.1", 0), Embeddings) as server:
        print(server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
