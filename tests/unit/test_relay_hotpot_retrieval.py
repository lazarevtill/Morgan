"""Research helper only; optional local encoder dependencies, no model/data downloads."""

import importlib
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

research = importlib.import_module("examples.relay_hotpot_retrieval")


def test_scope_screen_and_checksum(tmp_path):
    assert research.admitted("A synthetic fruit report.")
    assert not research.admitted("An excluded password topic.")
    (tmp_path / "input").write_bytes(b"local")
    with pytest.raises(ValueError, match="checksum"):
        research.verify(tmp_path, {"input": "0" * 64})


def test_whole_prefix_never_clips_or_skips():
    assert research.whole_prefix(["a", "b", "c"], {"a": 4, "b": 9, "c": 1}, 5) == (["a"], 4)
    assert research.whole_prefix(["a"], {"a": 6}, 5) == ([], 0)


def test_stable_ranking_and_shortlist_boundary():
    assert research.order([1.0, 1.0], ["z", "a"], 2) == [1, 0]
    q = np.array([[1.0, 0.0]], dtype=np.float16)
    bank = [
        np.array([[0.0, 1.0]], dtype=np.float16),
        np.array([[1.0, 0.0]], dtype=np.float16),
        np.array([[1.0, 0.0]], dtype=np.float16),
    ]
    assert research.late_rank(q, bank, [0, 2], ["a", "excluded", "z"]) == ["z", "a"]


def test_evidence_metric_and_timing():
    result = research.stats(
        [(["a", "d", "b"], {"a", "b"})],
        [0.001],
        {"a": 1, "d": 1, "b": 1},
        {"a": 600, "d": 500, "b": 1},
    )
    assert result["recall@5"] == 1
    assert result["all_support@5"] == 1
    assert result["whole_source_budget_recall"] == 0.5
    assert result["whole_source_budget_all_support"] == 0
    assert result["whole_source_budget_mean_used"] == 600


def test_research_import_preserves_info_recall_logging():
    # A fresh interpreter reproduces pytest collection, not a cached module import.
    code = """
import asyncio
import logging
import structlog
from structlog.testing import capture_logs

wrapper = structlog.make_filtering_bound_logger(logging.INFO)
structlog.configure(wrapper_class=wrapper)
import examples.relay_hotpot_retrieval
import examples.scifact_hybrid_recall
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
    subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=30)
