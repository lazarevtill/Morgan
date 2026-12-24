"""Local report format and strict input identity; no model or external data."""

import subprocess
import sys


def test_report_preserves_empty_rankings_and_no_text() -> None:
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


def test_hybrid_queries_counts_provider_failures_and_fallback() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import asyncio
from examples.scifact_hybrid_recall import hybrid_queries, query_receipt
from morgan_brain.memory.gate import RecallOutcome
from morgan_brain.models import Memory
from morgan_brain.providers.wire import ProviderRefused, ProviderUnreachable

endpoint = 'http://127.0.0.1:1/v1'
setting = 'MORGAN_EMBEDDING_ENDPOINT'
class Gate:
    def __init__(self):
        self.requested = []

    async def recall(self, query):
        assert query.keyword_only is False
        assert query.top_k == 20
        self.requested.append(query.text)
        if query.text == 'refused':
            raise ProviderRefused(endpoint, 400, setting)
        if query.text == 'unreachable':
            raise ProviderUnreachable(endpoint, 'fixture', setting=setting)
        if query.text == 'unexpected':
            raise RuntimeError('fixture unexpected')
        record = Memory(id='a', user_id='benchmark', content='fixture')
        reason = 'keyword_only' if query.text == 'fallback' else 'no_floor'
        return RecallOutcome(memories=[record], abstained=False, reason=reason)

examples = [(10, 'refused', {'a'}), (11, 'unreachable', {'a'}),
            (12, 'fallback', {'a'}), (13, 'hybrid', {'a'})]
gate = Gate()
rows, times, failures = asyncio.run(hybrid_queries(gate, examples))
assert gate.requested == ['refused', 'unreachable', 'fallback', 'hybrid']
assert failures == [10, 11, 12]
assert rows == [([], {'a'}), ([], {'a'}), ([], {'a'}), (['a'], {'a'})]
assert len(times) == len(examples)
receipt = query_receipt(examples, {'hybrid': rows})
assert [r['claim_id'] for r in receipt] == [10, 11, 12, 13]
assert [r['relevant_ranks']['hybrid'] for r in receipt] == [[], [], [], [1]]

gate = Gate()
try:
    asyncio.run(hybrid_queries(gate, [(14, 'unexpected', {'a'}),
                                     (15, 'hybrid', {'a'})]))
except RuntimeError as exc:
    assert str(exc) == 'fixture unexpected'
else:
    raise AssertionError('unexpected error was converted into a benchmark failure')
assert gate.requested == ['unexpected']
""",
        ],
        check=True,
        timeout=10,
    )
