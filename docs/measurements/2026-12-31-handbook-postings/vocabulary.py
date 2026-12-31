"""Measure one or two live lexical indexes. Run each vocabulary in a fresh process."""

import gc
import hashlib
import json
import os
import sys
import tracemalloc
from pathlib import Path

from morgan_brain import team_handbook as handbook

paired = sys.argv[1] == "paired"
exclusive = 48 if paired else int(sys.argv[1])
if (
    exclusive not in (0, 24, 48)
    or not Path(handbook.__file__).resolve().is_relative_to(Path.cwd())
    or os.environ.get("PYTHONHASHSEED") != "0"
    or tracemalloc.is_tracing()
):
    raise SystemExit("Expected a clean checkout, hash seed zero and 0, 24, 48 or paired")


def section(i, j):
    if paired:
        return i // 2
    return i if j < exclusive else 0


chunks = tuple(
    handbook.Chunk(
        "catalogue",
        "synthetic",
        "items.md",
        "List",
        i + 1,
        i + 1,
        " ".join(f"item{section(i, j):04}{j:02}" for j in range(48)),
    )
    for i in range(2048)
)

gc.collect()
tracemalloc.start()
baseline = tracemalloc.get_traced_memory()[0]
first = handbook._LexicalIndex(chunks)
gc.collect()
one, high = tracemalloc.get_traced_memory()
tracemalloc.reset_peak()
second = handbook._LexicalIndex(chunks)
gc.collect()
two, both = tracemalloc.get_traced_memory()
tracemalloc.stop()

expected = [0] if exclusive else list(range(len(chunks)))
if paired:
    expected = [0, 1]
for index in (first, second):
    if index.rank("item000000") != (expected, [0] * len(chunks)):
        raise AssertionError("unexpected item ranking")
if not 0 < one <= high or not one < two <= both:
    raise AssertionError("invalid allocation trace")
print(
    json.dumps(
        {
            "exclusive": "paired" if paired else exclusive,
            "corpus_sha256": hashlib.sha256(
                "\n".join(c.searchable for c in chunks).encode()
            ).hexdigest(),
            "retained_bytes": [one - baseline, two - baseline],
            "peak_bytes": [high - baseline, both - baseline],
        }
    )
)
