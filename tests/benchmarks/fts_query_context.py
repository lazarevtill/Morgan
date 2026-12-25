"""Synthetic wrapper ablation on the same published SciFact labels."""

from __future__ import annotations

import json
from pathlib import Path

from fts_query_quality import load_scifact, run

# A fixed generic instruction, without corpus or gold-dependent words.
WRAPPER = (
    "Please look through the information already available and identify the relevant material. "
    "We need a careful response based on the context, but do not assume that everything in the "
    "previous messages is correct. Give a clear explanation and include the details that support "
    "the conclusion. Consider the latest request and make sure the response is useful. "
    "If anything is missing, note that information without guessing. The actual question follows: "
)
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    docs, examples = load_scifact(a.source)
    result = run("scifact", docs, [(qid, WRAPPER + q, g) for qid, q, g in examples])
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
