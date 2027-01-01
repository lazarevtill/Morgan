"""Off-panel fixtures and synthetic times for family attribution."""

from itertools import count

import pytest

from tests.benchmarks import family_cost as study


async def test_physical_families_cache_and_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "SIZES", (96,))
    monkeypatch.setattr(study, "PASSES", 1)
    monkeypatch.setattr(study, "tick", count().__next__)
    prepared = await study.worker(tmp_path, "prepare")
    plain = await study.worker(tmp_path, "plain")
    traced = await study.worker(tmp_path, "instrumented")
    for key, item in prepared.items():
        # Each group excludes both multi-event families and the quarantined row.
        assert item["roots"] == 5 * (32 - 4 - 2 - 1)
        block = traced[key]["block"]
        assert block["answer_sha256"] == plain[key]["block"]["answer_sha256"]
        assert block["hits"] > block["misses"] > block["eligible"] > 0
        assert block["raw_ns"] == block["eligible"]
        assert block["clock_ns"] == 1 and block["eligible_ns"] == 0


def test_content_copies_have_disjoint_authority():
    rows = study.corpus(96)
    assert rows[0]["content"] == rows[96]["content"]
    assert rows[32]["content"] == rows[128]["content"]
    assert rows[96]["user_id"] != "owner" and rows[128]["project"] != "personal"
    assert rows[103]["revises_event_ids"] == [rows[97]["id"]]
    assert sum("wide4199x0" in r["content"] for r in rows[:96]) == 48
    qs = study.questions(rows, "keyword")
    assert len({q["text"] for q in qs}) == 16
    query = next(q for q in qs if q["text"].startswith("item"))
    with pytest.raises(AssertionError):
        study.sr.check(rows, [query], [[rows[98]["id"]]], False)


def test_thresholds_overhead_and_incomplete_pairs():
    cells = {}
    for n in study.SIZES:
        for mode in study.MODES:
            share = 0 if n == 4096 else 20 if n == 64 else 40
            cells[f"{n}_{mode}"] = {
                "n": n,
                "plain": [{"ns": [100] * 48, "answer_sha256": "ok"} for _ in range(8)],
                "instrumented": [
                    {
                        "ns": [110] * 48,
                        "eligible_ns": share * 48 * 110 // 100,
                        "hits": 16,
                        "misses": 8,
                        "eligible": 4,
                        "answer_sha256": "ok",
                    }
                    for _ in range(8)
                ],
            }
    assert study.decision(cells)["passed"]
    for block in cells["64_keyword"]["instrumented"]:
        block["eligible_ns"] -= 1
    for block in cells["4096_hybrid"]["instrumented"]:
        block["ns"] = [111] * 48
    assert set(study.decision(cells)["failed"]) == {
        "64_keyword_share",
        "primary_mean",
        "4096_hybrid_total",
        "4096_hybrid_p95",
    }
    cells["512_hybrid"]["plain"].pop()
    with pytest.raises(AssertionError):
        study.decision(cells)
