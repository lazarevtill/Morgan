"""Off-panel SQL and decision checks. No external fixture or timed trials."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from tests.benchmarks import effective_cost as study


@pytest.mark.parametrize("arm", study.CLOCKS)
async def test_worker_installs_exact_sql_conversion(arm):
    async def synthetic_worker(directory, stage):
        assert stage == "plain"
        for _ in study.SIZES:
            with closing(sqlite3.connect(":memory:", check_same_thread=False)) as db:
                db.row_factory = sqlite3.Row
                store = study.EpisodicStore(db)
                study.RevisionResolver(store, conn=db, at=study.sr.NOW)
                expected = {"B": study.constants, "I": study.integer}.get(arm, study._effective_us)
                assert db.installed is expected
                for value in (
                    None,
                    "1969-12-31T23:59:59.999999",
                    "1970-01-01T05:30:00+05:30",
                    "2028-02-29T19:59:59.999999-04:00",
                    "9999-12-31T23:59:59.999999Z",
                ):
                    result = db.execute("SELECT morgan_effective_us(?)", (value,)).fetchone()[0]
                    assert result == study._effective_us(value)
                with pytest.raises(sqlite3.OperationalError):
                    db.execute("SELECT morgan_effective_us(?)", ("invalid",))

    await study.worker(SimpleNamespace(worker=synthetic_worker), None, arm)


@pytest.mark.parametrize("arm", study.CLOCKS)
def test_registrations_and_select_preparations(arm):
    for disabled in (False, True):
        result = study.probe(arm, uncached=disabled)
        assert result["warmup"]["registrations"] == (1 if arm == "D" else study.sr.WARMUP)
        warmed = result["warmed"]
        assert warmed["registrations"] == (0 if arm == "D" else 32)
        assert warmed["select_prepares"] == (0 if arm == "D" and not disabled else 32)


def test_unknown_fixture_refused_before_loading(tmp_path):
    (tmp_path / "family_cost.py").write_text("raise RuntimeError", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected"):
        study.load_fixture(tmp_path)


def test_guard_includes_second_pass_misses_outside_primary_and_incremental_cost():
    values = {"A": 100, "D": 80, "B": 80, "I": 76}
    cells = {
        f"{n}_{m}": {a: [[v] * 32 for _ in range(8)] for a, v in values.items()}
        for n in study.SIZES
        for m in study.MODES
    }
    misses = dict.fromkeys(cells, (2, 7, 18, 23))
    assert study.decision(cells, misses)["passed"] == {"D": True, "I": True}
    for row in cells["4096_hybrid"]["D"]:
        row[23] = 111
    for row in cells["64_keyword"]["I"]:
        for pos in misses["64_keyword"]:
            row[pos] = 89
    result = study.decision(cells, misses)
    assert result["D_vs_A"]["failed"] == ["4096_hybrid_misses_p95"]
    assert result["I_vs_A"]["passed"]
    assert result["I_vs_B"]["failed"] == [
        "64_keyword_all_p95",
        "64_keyword_misses_total",
        "64_keyword_misses_p95",
    ]
    assert result["passed"] == {"D": False, "I": False}
