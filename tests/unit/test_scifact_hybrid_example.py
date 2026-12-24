"""Local report format and strict input identity; no model or external data."""

import subprocess
import sys


def test_report_keeps_failures_and_no_text() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """from examples.scifact_hybrid_recall import pair_counts, query_receipt
examples = [(10, 'not emitted', {'a', 'b'}), (11, 'not emitted', {'c'})]
baseline = [(['a'], {'a', 'b'}), (['c'], {'c'})]
hybrid = [(['b', 'a'], {'a', 'b'}), ([], {'c'})]
assert pair_counts(baseline, hybrid)['5'] == {'wins': 1, 'ties': 0, 'losses': 1}
assert query_receipt(examples, {'fts': baseline, 'hybrid': hybrid}) == [
    {'claim_id': 10, 'gold_documents': 2, 'relevant_ranks': {'fts': [1], 'hybrid': [1, 2]}},
    {'claim_id': 11, 'gold_documents': 1, 'relevant_ranks': {'fts': [1], 'hybrid': []}},
]
""",
        ],
        check=True,
        timeout=10,
    )


def test_import_provenance_and_rss_units() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import asyncio
from examples.scifact_hybrid_recall import ingest, peak_rss_bytes
from morgan_brain.models import OriginKind, MemorySource
class Store:
    def __init__(self):
        self.rows = []
    async def store(self, row):
        self.rows.append(row)
gate = Store()
asyncio.run(ingest(gate, {'one': 'public fixture'}))
assert len(gate.rows) == 1
assert gate.rows[0].origin_kind is OriginKind.IMPORT
assert gate.rows[0].source is MemorySource.TOOL_OBSERVED
assert gate.rows[0].author_id == 'public:scifact'
assert peak_rss_bytes('linux', 200) == 204800
assert peak_rss_bytes('darwin', 204800) == 204800
assert peak_rss_bytes('freebsd', 200) is None
""",
        ],
        check=True,
        timeout=10,
    )
