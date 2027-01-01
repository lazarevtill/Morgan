"""Off-panel controls for eligibility reuse."""

import sqlite3
from contextlib import closing
from itertools import count

from tests.benchmarks import eligibility_reuse as study


async def test_real_gate_off_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(study.family, "SIZES", (96,))
    monkeypatch.setattr(study, "tick", count().__next__)
    await study.family.worker(tmp_path, "prepare")
    path = tmp_path / "96.db"
    for floor in (None, 0, 3):
        result = await study.cell(path, 96, "trace", floor)
        entries = result["entries"]
        assert all(row["calls"]["vector"] == row["full"] for row in entries)
        assert any(row["missing"] for row in entries) == (floor != 3)
    replies = [await study.cell(path, 96, a) for a in "AOTR"]
    assert len({x["answer"] for x in replies}) == 1


def test_cap_counts_physical_scope_and_falls_back(monkeypatch):
    monkeypatch.setattr(study, "CAP", 1)
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE memories(id TEXT,user_id TEXT,project TEXT)")
        conn.executemany("INSERT INTO memories VALUES (?,?,?)", [("a", "u", "p"), ("b", "u", "x")])
        original = study.EventCandidates("SELECT id FROM memories WHERE id=?", ("a",))
        stored = study.aggregate(conn, original, "R", "u", "p")
        assert stored.params == ("[1]",)
        conn.execute("INSERT INTO memories VALUES ('c','u','p')")
        assert study.aggregate(conn, original, "R", "u", "p") is original


def test_separate_opportunity_and_reuse_gates():
    cells = {
        size: {
            arm: [[value] * 32 for _ in range(8)]
            for arm, value in zip("AOTR", [100, 70, 50, 80], strict=True)
        }
        for size in ("64", "512", "4096")
    }
    assert study.decision(cells)["passed"]
    cells["64"]["R"] = [[111] * 32 for _ in range(8)]
    assert set(study.decision(cells)["failed"]) == {"64_total", "64_p95"}
