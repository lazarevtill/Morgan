"""The public benchmark harness also runs on miniature synthetic data."""

import json
import subprocess
import sys
from pathlib import Path


def test_scifact_example_smoke(tmp_path: Path) -> None:
    def write(filename: str, rows: list[dict[str, object]]) -> None:
        (tmp_path / filename).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    write(
        "corpus.jsonl",
        [
            {"doc_id": 1, "title": "Red bicycle", "abstract": ["A bicycle is red."]},
            {"doc_id": 2, "title": "Blue bicycle", "abstract": ["A bicycle is blue."]},
            {"doc_id": 3, "title": "Virus example", "abstract": ["Excluded test record."]},
        ],
    )
    write(
        "claims_dev.jsonl",
        [
            {"id": 1, "claim": "A bicycle has two colors", "evidence": {"1": [{}], "2": [{}]}},
            {"id": 2, "claim": "Excluded test", "evidence": {"3": [{}]}},
        ],
    )
    done = subprocess.run(
        [sys.executable, "-m", "examples.scifact_recall", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=12,
    )
    data = json.loads(done.stdout)
    assert (data["corpus_included"], data["included_queries"]) == (2, 1)
    for name in ("standalone_fts5_bm25", "morgan_keyword_only"):
        assert data[name]["recall@10"] == 1.0
        assert data[name]["all_evidence@10_multi"] == 1.0
