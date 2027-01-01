"""Controlled off-panel checks for the bounded hybrid screen."""

import sqlite3
from contextlib import closing
from itertools import count

import pytest

from tests.benchmarks import bounded_eligibility as screen


async def test_trace_and_gate_off_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "tick", count().__next__)
    hashes = set()
    for style in screen.FORMATS:
        path = tmp_path / style
        inputs = await screen.cell(path, 96, style, "prepare")
        assert inputs["queries"][-1]["bytes"] == 0
        hashes.add(inputs["queries_sha256"])
        for arm in "AB":
            block = await screen.cell(path, 96, style, arm)
            assert block["answer"] == inputs["answer"]
            assert block["ns"] == [1] * 42
    assert len(hashes) == 1


def database(conn, ids):
    conn.execute("CREATE TABLE memories(id,user_id TEXT,project TEXT)")
    conn.executemany("INSERT INTO memories VALUES (?,'u','p')", [(i,) for i in ids])
    return screen.EventCandidates("SELECT id FROM memories WHERE user_id=?", ("u",))


@pytest.mark.parametrize("bad", ["é" * 32 + "x", "a\0b", b"raw", 42, None])
def test_any_unsafe_member_falls_back(bad):
    with closing(sqlite3.connect(":memory:")) as conn:
        original = database(conn, ["good", bad])
        assert screen.aggregate(conn, original, "u", "p") is original


def test_round_trip_and_physical_and_byte_caps(monkeypatch):
    ids = ["é" * 32, '\x01"\\\t\n']
    with closing(sqlite3.connect(":memory:")) as conn:
        original = database(conn, ids)
        monkeypatch.setattr(screen.reuse, "CAP", 2)
        safe = screen.aggregate(conn, original, "u", "p")
        assert safe.sql == screen.reuse.TEXT
        assert [r[0] for r in conn.execute(safe.sql, safe.params)] == ids
        with monkeypatch.context() as limit:
            limit.setattr(screen, "BYTE_LIMIT", len(safe.params[0].encode()) - 1)
            assert screen.aggregate(conn, original, "u", "p") is original
        conn.execute("INSERT INTO memories VALUES ('a','u','p')")
        assert screen.aggregate(conn, original, "u", "p") is original


def test_inclusive_mean_and_pooled_vetoes():
    inputs = {k: {"misses": [0, 1]} for k in screen.panel()}
    cells = {
        k: {a: [[v] * 42 for _ in range(8)] for a, v in (("A", 100), ("B", 80))} for k in inputs
    }
    assert screen.decision(cells, inputs)["passed"]
    for blocks in cells.values():
        for row in blocks["B"]:
            for pos in (0, 1, 16, 17, 18, 33):
                row[8 + pos] = 111
    failures = screen.decision(cells, inputs)["failed"]
    assert {
        "miss_512_total",
        "miss_4096_total",
        "punctuation_total",
        "mean",
        "512_uuid_p95",
    } <= set(failures)
