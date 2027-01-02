"""Synthetic histories only. These checks never open the public labels or collect timings."""

import sqlite3
from contextlib import closing

import pytest

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from tests.benchmarks import release_history as replay

SOURCE = """Date: Date{2020, 2, 6}, Version: Version{1, 99, 11},
 Future:   true,
Date: Date{2020, 2, 5}, Version: Version{1, 98, 0},
Date: Date{2020, 2, 4}, Version: Version{1, 99, 10},
Date: Date{2020, 2, 4}, Version: Version{1, 99, 9},
Date: Date{2020, 2, 3}, Version: Version{1, 99, 0},
Date: Date{2020, 2, 2}, Version: Version{1, 97, 0},
"""


def test_parser_preserves_ties_and_line_identity():
    events, counts = replay.parse(SOURCE, ["1.99", "1.98"])
    assert counts == {"future": 1, "outside": 1, "included": 4}
    assert [(e.line, e.name) for e in events] == [
        (6, "1.99"),
        (5, "1.99.9"),
        (4, "1.99.10"),
        (3, "1.98"),
    ]
    with pytest.raises(AssertionError):
        replay.parse(SOURCE.replace("99, 10", "99, unknown"), ["1.99"])


async def test_scoped_reads_before_during_after_and_restart(tmp_path):
    events, _ = replay.parse(SOURCE, ["1.99", "1.98"])
    questions = [("1.99", f"2020-02-0{i}") for i in (2, 3, 4, 5)] + [("1.98", "2020-02-05")]
    expected = ["", "1.99", "1.99.10", "1.99.10", "1.98"]
    clock = [events[0].start]
    for first in True, False:
        with (
            closing(sqlite3.connect(tmp_path / "sql.db")) as db,
            closing(open_db(str(tmp_path / "m.db"))) as conn,
        ):
            gate = MemoryGate(
                build_memory_module(conn, embedder=None, dim=8, clock=lambda: clock[0])
            )
            if first:
                replay.schema(db)
                replay.insert_sql(db, events)
                await replay.insert_morgan(gate, events, clock)
            raw, found = await replay.read_all(db, gate, events, questions)
            if first:
                before = raw
            else:
                assert raw == before
    assert raw["morgan"][1][0].valid_to == events[1].start
    assert raw["morgan"][2][0].valid_to is None
    result = replay.score(questions, expected, events, found)
    assert result["passed"]
    for arm in ("morgan", "sql", "keyword_date"):
        assert result["answers"][arm] == [None, *expected[1:]]
        assert result["scores"][arm]["source_hits"] == 4
    assert result["scores"]["current"]["future"] == 2
    assert result["scores"]["empty"]["correct_abstentions"] == 1
    assert result["scores"]["bm25"]["future"] == 0
    assert all(e is None or e.branch == q[0] for q, e in zip(questions, found["bm25"], strict=True))
    with pytest.raises(AssertionError):
        replay.validate(raw["morgan"][1], "morgan", *questions[2], {e.source: e for e in events})
    found["morgan"][2] = None
    broken = replay.score(questions, expected, events, found)
    assert not broken["passed"] and broken["scores"]["morgan"]["failure_indices"] == [2]
