"""Offline CLDR exact-name study. Run with PYTHONPATH=$PWD from each clean checkout.

--dev DIR --revision SHA, then --compare MAIN.json CANDIDATE.json.
--holdout DIR --revision SHA --development MAIN.json CANDIDATE.json after both repeats.
Each ranking is concatenated two-letter codes. Order CC CD DC DD is query then storage.
See docs/measurements/2026-12-31-accented-queries/compatibility.md for the prior replay gates.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import platform
import random
import re
import sqlite3
import subprocess
import unicodedata
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from unicodedata import normalize

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store import fts
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemoryQuery

BASE = "98c49391e0e689aca86d11352760b2f4be01a54f"
HASHES = {
    "LICENSE": "220ba0e1c43b99530d2d5bdb892a99dca0989414f51ab695ecd90163eaa1ec3b",
    "fr.json": "1d3958a3bc424d7793956edb9cd4cc0ab59555b058798494e85e4be17ade454a",
    "pt.json": "00ed17b43b0e82c3fa8e241fff0a0e961d7d625160f635a6bf7d58a7e52ca549",
    "cs.json": "f0273a12952a3680bc1cc86b6f0e6852b4cb3f482823084e76d54b5614a1f39d",
    "vi.json": "26444cc1ce7ea0d8a088a5017172ff17b8e0d241b8701cf228d142a1c1a3c8d0",
    "es.json": "3fc689e846a0d691972bcd8b94116423da420a1587a9984eefec8f626a44c26f",
    "tr.json": "0f3d474d0d1b94d956b4a2d6dd749358317383ef462e39c1ee0c084f47909d0d",
}
DEV, HELD = ("fr", "pt"), ("es", "tr")
PRIOR = (*DEV, "cs", "vi")
FORMS = ("NFC", "NFD")
PAIRS = ("CC", "CD", "DC", "DD")
NOW = datetime(2026, 12, 31, tzinfo=UTC)
MARK = re.compile(
    r"[\u0300-\u0304\u0306-\u030c\u030f\u0311\u031b\u0323-\u0328\u032d-\u032e\u0330-\u0331]"
)


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def names(data, locale):
    entries = data["main"][locale]["localeDisplayNames"]["territories"]
    return {k: v for k, v in sorted(entries.items()) if re.fullmatch("[A-Z]{2}", k) and v}


def terms(db, text):
    db.execute("DELETE FROM scratch")
    db.execute("INSERT INTO scratch VALUES (?)", (text,))
    return tuple(row[0] for row in db.execute("SELECT term FROM vocab ORDER BY offset"))


def prepare(db):
    db.executescript("""
        CREATE VIRTUAL TABLE temp.scratch USING fts5(
            value, tokenize='unicode61 remove_diacritics 2');
        CREATE VIRTUAL TABLE temp.vocab USING fts5vocab(scratch, instance);
    """)
    for n in range(0x300, 0x370):
        mark = chr(n)
        assert (terms(db, "x" + mark + "y") == ("xy",)) == bool(MARK.fullmatch(mark)), hex(n)


def describe(db, entries):
    result = {}
    for code, name in entries.items():
        forms = tuple(normalize(form, name) for form in FORMS)
        assert normalize("NFC", forms[1]) == forms[0]
        key = normalize("NFC", forms[0].casefold())
        result[code] = (key, forms, tuple(terms(db, x) for x in forms))
    return result


def cohort(data, development):
    aliases = defaultdict(list)
    for code, (key, _, _) in data.items():
        aliases[key].append(code)
    old_names = {key for key, _, _ in development}
    old_terms = {seq for _, _, seqs in development for seq in seqs}
    cases, excluded = {}, {}
    for code, (key, forms, seqs) in data.items():
        reason = ("N" if key in old_names else "") + ("T" if old_terms.intersection(seqs) else "")
        if reason:
            excluded[code] = reason
            continue
        cases[code] = {
            "gold": "".join(aliases[key]),
            "words": list(map(len, seqs)),
            "marked": [bool(MARK.search(q)) for q in forms],
            "gate": [""] * 4,
            "sqlite": [""] * 4,
        }
    return {
        "cases": cases,
        "excluded": excluded,
        "name_overlap": sum("N" in why for why in excluded.values()),
        "term_overlap": sum("T" in why for why in excluded.values()),
        "codes": len(data),
        "collisions": [codes for codes in aliases.values() if len(codes) > 1],
    }


def reference(db, tokens, locale):
    if not tokens:
        return ""
    expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
    rows = db.execute(
        "SELECT memory_id FROM docs WHERE docs MATCH ? AND user_id=? AND project=? "
        "ORDER BY rank LIMIT 16",
        (expr, "owner", locale),
    )
    return "".join(row[0] for row in rows.fetchmany(8))


async def panel(locale, data, cases):
    scope = {"user_id": "owner", "project": locale}
    for store in range(2):
        with closing(open_db(":memory:")) as conn, closing(sqlite3.connect(":memory:")) as db:
            gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: NOW))
            db.execute("""CREATE VIRTUAL TABLE docs USING fts5(
                memory_id UNINDEXED,user_id UNINDEXED,project UNINDEXED,content,
                status UNINDEXED,scope UNINDEXED,author_id UNINDEXED,
                tokenize='unicode61 remove_diacritics 2')""")
            for code, (_, forms, _) in data.items():
                note = Memory(
                    **scope,
                    id=code,
                    content=forms[store],
                    created_at=NOW,
                    source="tool_observed",
                    author_id="owner",
                )
                await gate.store(note)
                with db:
                    db.execute(
                        "INSERT INTO docs VALUES(?,?,?,?,?,?,?)",
                        (code, "owner", locale, note.content, "stored", "private", "owner"),
                    )
            for code, case in cases.items():
                _, forms, seqs = data[code]
                for i, text in enumerate(forms):
                    q = MemoryQuery(
                        **scope, text=text, keyword_only=True, top_k=8, effective_at=NOW
                    )
                    result = await gate.recall(q)
                    ids = []
                    for record in result.memories:
                        assert record.user_id == "owner" and record.project == locale
                        assert record.content == data[record.id][1][store]
                        ids.append(record.id)
                    assert result.abstained == (not ids) and len(set(ids)) == len(ids) <= 8
                    case["gate"][2 * i + store] = "".join(ids)
                    case["sqlite"][2 * i + store] = reference(db, seqs[i], locale)


def require_size(results):
    codes = [set(results[loc]["cases"]) for loc in HELD]
    distinct = len(set.union(*codes))
    if not all(codes) or distinct < 100:
        raise SystemExit(
            f"DEFER. Eligible es/tr counts {list(map(len, codes))}, distinct {distinct}"
        )


def cohorts(all_data, held):
    # Include the entire prior corpora, even queries excluded from the first confirmation.
    prior = PRIOR if held else ()
    previous = [v for loc in prior for v in all_data[loc].values()]
    old_codes = set().union(*(all_data[loc] for loc in prior))
    results = {}
    for locale in HELD if held else DEV:
        data = all_data[locale]
        info = results[locale] = cohort(data, previous)
        info["shared_dev_codes"] = len(old_codes.intersection(data))
        info["shared_eligible_codes"] = len(old_codes.intersection(info["cases"]))
        info["corpus_sha256"] = digest(data)
    if held:
        require_size(results)
    return results


async def study(folder, held):
    def load(file):
        raw = (folder / file).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == HASHES[file], file
        return raw

    load("LICENSE")
    with closing(sqlite3.connect(":memory:")) as db:
        prepare(db)
        all_data = {
            loc: describe(db, names(json.loads(load(loc + ".json")), loc))
            for loc in (PRIOR + HELD if held else DEV)
        }
    results = cohorts(all_data, held)
    for locale, info in results.items():
        await panel(locale, all_data[locale], info["cases"])
    return results


def rank(gold, ranking):
    """Positive for a hit, zero for an empty result and -1 for a nonempty miss."""
    assert re.fullmatch(r"(?:[A-Z]{2}){0,8}", ranking)
    if not ranking:
        return 0
    relevant = {gold[i : i + 2] for i in range(0, len(gold), 2)}
    return next(
        (1 + i // 2 for i in range(0, len(ranking), 2) if ranking[i : i + 2] in relevant), -1
    )


def bootstrap(pairs):
    # A code draw keeps all locales and both storage spellings; cluster sizes can differ.
    groups = [pairs[code] for code in sorted(pairs)]
    rng = random.Random(301)  # noqa: S311 - paired, fixed-seed bootstrap
    ratios = []
    for _ in range(10000):
        gains, counts = zip(*rng.choices(groups, k=len(groups)), strict=True)
        ratios.append(Fraction(sum(gains), sum(counts)))
    ratios.sort()
    return [ratios[249], ratios[9749]]


def summary(ranks):
    return {
        "n": len(ranks),
        "hit1": ranks.count(1),
        "hit8": sum(r > 0 for r in ranks),
        "empty": ranks.count(0),
        "mrr8": sum(1 / r for r in ranks if r > 0) / len(ranks),
    }


def score(base, candidate):
    metrics = defaultdict(lambda: defaultdict(list))
    by_code = defaultdict(lambda: [0, 0])
    disagreements = defaultdict(int)
    changed = lost = unaffected = 0
    assert base.keys() == candidate.keys()
    for locale, info in base.items():
        other = candidate[locale]
        assert {k: v for k, v in info.items() if k != "cases"} == {
            k: v for k, v in other.items() if k != "cases"
        }
        assert info["cases"].keys() == other["cases"].keys()
        for code, old in info["cases"].items():
            new = other["cases"][code]
            assert {**old, "gate": new["gate"]} == new
            for i, pair in enumerate(PAIRS):
                # NFC(main query) gives exactly the CC/CD main calls in the same database.
                outputs = {
                    "main": old["gate"][i],
                    "nfc": old["gate"][i % 2],
                    "candidate": new["gate"][i],
                    "sqlite": old["sqlite"][i],
                }
                ranks = {a: rank(old["gold"], out) for a, out in outputs.items()}
                kind = {0: "none", 1: "single"}.get(old["words"][i // 2], "multi")
                groups = [pair, kind]
                if i >= 2:
                    groups.extend(("primary", locale, "primary_" + kind))
                    by_code[code][0] += (ranks["candidate"] == 1) - (ranks["main"] == 1)
                    by_code[code][1] += 1
                for group in groups:
                    for arm, r in ranks.items():
                        metrics[group][arm].append(r)
                for arm in ("main", "nfc", "candidate"):
                    disagreements[arm] += outputs[arm] != outputs["sqlite"]
                different = outputs["main"] != outputs["candidate"]
                changed += different
                unaffected += different and not old["marked"][i // 2]
                lost += ranks["main"] == 1 and ranks["candidate"] != 1
    stats = {g: {a: summary(rs) for a, rs in arms.items()} for g, arms in metrics.items()}
    primary = stats["primary"]
    gain = primary["candidate"]["hit1"] - primary["main"]["hit1"]
    total = primary["main"]["n"]
    ci = bootstrap(by_code)
    return {
        "passed": 20 * gain >= total
        and ci[0] > 0
        and not (lost or unaffected)
        and primary["candidate"]["hit1"] >= primary["nfc"]["hit1"],
        "names": total // 2,
        "codes": len(by_code),
        "delta": gain / total,
        "ci95": list(map(float, ci)),
        "changed": changed,
        "lost": lost,
        "unaffected_changed": unaffected,
        "different_from_sqlite": dict(disagreements),
        "metrics": stats,
    }


def compare(paths, settings):
    a, b = [json.loads(p.read_text()) for p in paths]
    assert a["head"] == BASE != b["head"] and a["cpu"] == b["cpu"] and a["held"] == b["held"]
    for row in a, b:
        assert row["settings"] == settings and digest(row["data"]) == row["outcomes"]
        assert set(row["data"]) == set(HELD if row["held"] else DEV)
        if row["held"]:
            require_size(row["data"])
    return {
        "heads": [a["head"], b["head"]],
        "held": a["held"],
        "cpu": a["cpu"],
        **score(a["data"], b["data"]),
    }


def verify(head):
    assert Path(fts.__file__).resolve() == Path.cwd() / "morgan_brain/memory/store/fts.py"
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == head
    assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", type=Path)
    mode.add_argument("--holdout", type=Path)
    mode.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--development", nargs=2, type=Path)
    args = parser.parse_args()
    versions = [
        platform.python_version(),
        sqlite3.sqlite_version,
        version("sqlite-vec"),
        unicodedata.unidata_version,
    ]
    assert versions == ["3.12.3", "3.45.1", "0.1.9", "15.0.0"]
    settings = {
        "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": versions,
        "pinned_inputs": HASHES,
    }
    if args.compare:
        return compare(args.compare, settings)
    verify(args.revision)
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9) and os.environ["PYTHONHASHSEED"] == "0"
    if args.holdout:
        assert args.development
        dev = compare(args.development, settings)
        assert (
            dev["passed"]
            and not dev["held"]
            and cpu == dev["cpu"]
            and args.revision in dev["heads"]
        )
    configure_logging(logging.WARNING)
    data = asyncio.run(study(args.dev or args.holdout, bool(args.holdout)))
    verify(args.revision)
    return {
        "head": args.revision,
        "settings": settings,
        "cpu": cpu,
        "held": bool(args.holdout),
        "outcomes": digest(data),
        "data": data,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required. Remove -O.")
    print(json.dumps(main(), sort_keys=True, separators=(",", ":")))
