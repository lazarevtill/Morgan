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
