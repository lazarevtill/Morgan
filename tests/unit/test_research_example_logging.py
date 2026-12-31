"""Research examples must not mutate logging when imported."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("example", ["scifact", "scifact_hybrid", "relay_hotpot"])
def test_research_import_preserves_info_recall_logging(example: str) -> None:
    if example == "relay_hotpot":
        pytest.importorskip("numpy")
        pytest.importorskip("onnxruntime")
        pytest.importorskip("tokenizers")

    # A fresh interpreter reproduces collection, not a cached module import.
    code = """
import asyncio
import logging
import sys

import structlog
from structlog.testing import capture_logs

wrapper = structlog.make_filtering_bound_logger(logging.INFO)
structlog.configure(wrapper_class=wrapper)
sys.modules['resource'] = None  # Native Windows has no POSIX RSS module.
if sys.argv[1] == 'scifact':
    import examples.scifact_recall
elif sys.argv[1] == 'scifact_hybrid':
    import examples.scifact_hybrid_recall
elif sys.argv[1] == 'relay_hotpot':
    import examples.relay_hotpot_retrieval
else:
    raise AssertionError('Unknown test example')
assert structlog.get_config()['wrapper_class'] is wrapper

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import MemoryQuery

async def recall():
    conn = open_db(':memory:')
    try:
        module = build_memory_module(conn, embedder=FakeEmbedder(dim=16), dim=16)
        with capture_logs() as logs:
            await module.recall(MemoryQuery(user_id='fixture', project='scope', text='fruit'))
        assert sum(entry['event'] == 'recall.done' for entry in logs) == 1
    finally:
        conn.close()

asyncio.run(recall())
"""
    subprocess.run([sys.executable, "-B", "-c", code, example], check=True, timeout=30)
