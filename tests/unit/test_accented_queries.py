"""Synthetic names and fixed rankings, independent of the CLDR inputs."""

import sqlite3
from contextlib import closing
from copy import deepcopy

import pytest

from tests.benchmarks import accented_queries as study


def test_native_terms_and_held_overlap_keep_all_distractors():
    entries = {
        "AA": "M\u00fcnchen",
        "BB": "M\u00dcNCHEN",
        "CC": "Munchen",
        "DD": "New-town",
        "001": "numeric",
        "EE-alt": "alias",
        "ff": "lower",
        "GG": "",
    }
    data = {"main": {"x": {"localeDisplayNames": {"territories": entries}}}}
    with closing(sqlite3.connect(":memory:")) as db:
        study.prepare(db)
        assert study.terms(db, "Mu\u0308nchen - M\u00fcnchen") == ("munchen", "munchen")
        names = study.describe(db, study.names(data, "x"))
        prior = study.describe(db, {"ZZ": "M\u00fcnchen"})
    dev = study.cohort(names, [])
    assert dev["cases"]["AA"]["gold"] == "AABB" and dev["collisions"] == [["AA", "BB"]]
    held = study.cohort(names, list(prior.values()))
    assert held["excluded"] == {"AA": "NT", "BB": "NT", "CC": "T"}
    assert held["codes"] == 4 and list(held["cases"]) == ["DD"]


def test_fresh_queries_exclude_four_languages_and_require_distinct_codes():
    controls = {chr(66 + i // 10) + chr(65 + i % 10): f"place{i}" for i in range(100)}
    inputs = {
        "fr": {"AA": "first"},
        "pt": {"AB": "second"},
        "cs": {"AC": "caf\u00e9"},
        "vi": {"AD": "fourth"},
        "es": {**controls, "AA": "first", "AB": "SECOND", "AC": "cafe", "AD": "fourth"},
        "tr": {"BA": "another"},
    }
    with closing(sqlite3.connect(":memory:")) as db:
        study.prepare(db)
        descriptions = {loc: study.describe(db, rows) for loc, rows in inputs.items()}
    fresh = study.cohorts(descriptions, True)
    assert fresh["es"]["excluded"] == {"AA": "NT", "AB": "NT", "AC": "T", "AD": "NT"}
    assert fresh["es"]["codes"] == 104 and len(fresh["es"]["cases"]) == 100
    # Two locales sharing one code cannot bring 99 independent units up to 100.
    del fresh["es"]["cases"]["KJ"]
    with pytest.raises(SystemExit, match="distinct 99"):
        study.require_size(fresh)
    descriptions["tr"] = {}
    with pytest.raises(SystemExit, match="DEFER"):
        study.cohorts(descriptions, True)


async def test_gate_and_reference_cross_storage_forms_and_preserve_or():
    with closing(sqlite3.connect(":memory:")) as db:
        study.prepare(db)
        data = study.describe(
            db,
            {
                "AA": "M\u00fcnchen",
                "BB": "Mu",
                "CC": "nchen",
                "DD": "river bridge",
                "EE": "river",
                "FF": "bridge",
            },
        )
    cases = study.cohort(data, [])["cases"]
    await study.panel("demo", data, cases)
    assert cases["AA"]["sqlite"] == ["AA"] * 4
    assert cases["AA"]["gate"][:2] == ["AA"] * 2
    assert cases["DD"]["sqlite"] == cases["DD"]["gate"]
    assert all(len(row) == 6 for row in cases["DD"]["sqlite"])


def test_hit_empty_and_nonempty_miss_are_distinct():
    results = study.summary([study.rank("AABB", r) for r in ("AACC", "CCBB", "CC", "")])
    assert results == {"n": 4, "hit1": 1, "hit8": 2, "empty": 1, "mrr8": 0.375}


def panel(gains):
    cases = {}
    for i in range(100):
        code = chr(65 + i // 10) + chr(65 + i % 10)
        cases[code] = {
            "gold": code,
            "marked": [False, i < gains],
            "words": [1, 1],
            "gate": [code, code] + (["", ""] if i < gains else [code, code]),
            "sqlite": [code] * 4,
        }
    base = {"xx": {"cases": cases}}
    new = deepcopy(base)
    for code, row in new["xx"]["cases"].items():
        row["gate"] = [code] * 4
    return base, new


def test_primary_threshold_and_unchanged_order_guard():
    base, new = panel(5)
    result = study.score(base, new)
    assert result["passed"] and result["delta"] == 0.05 and result["names"] == 100
    assert not study.score(*panel(4))["passed"]
    new["xx"]["cases"]["AA"]["gate"][0] = "AABB"
    assert not study.score(base, new)["passed"]


def test_shared_code_bootstrap_and_nfc_guard():
    base, new = panel(6)
    base["yy"] = deepcopy(base["xx"])
    new["yy"] = deepcopy(new["xx"])
    for locale in new.values():
        locale["cases"]["AA"]["gate"][2:] = ["", ""]
    result = study.score(base, new)
    assert result["codes"] == 100 and result["names"] == 200
    assert result["delta"] == 0.05 and result["lost"] == 0 and not result["passed"]
    new["xx"]["cases"]["AB"]["sqlite"][0] = ""
    with pytest.raises(AssertionError):
        study.score(base, new)
