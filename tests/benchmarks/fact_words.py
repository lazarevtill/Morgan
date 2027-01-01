"""Linux recall replay. Use --dev FIXTURE or --holdout DEV4 DEV9, then A B C roots."""

# ruff: noqa: S311 -- seeded fixtures, schedules and bootstrap
import argparse
import asyncio
import gc
import hashlib
import itertools
import json
import logging
import os
import platform
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
import tracemalloc
from contextlib import closing
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from statistics import median

if __package__:
    from . import fact_projection as fp
    from . import scoped_recall as sr
    from . import shared_support as ss
else:
    import fact_projection as fp
    import scoped_recall as sr
    import shared_support as ss

BASE = "9226100f5596468749b3f58f12690eca59c704ae"
PUBLIC = "9fe8dd1b68d6d5efa69a584d68002da78534e2218fc6bf560d9e7aed86b6c250"
QUESTIONS = "deb2dfe9a42384f09d777932d430f7b5bcb82c79c2c8bd2f1d4599f895ffab2d"
SCRIPT = Path(__file__).resolve()
DEV, HELD = 4199, 10957
NOW = datetime(2025, 1, 1, tzinfo=UTC)
SCOPE = {"user_id": "synthetic", "project": "trivia"}
PANELS = {"primary": 48, "control": 24}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def synthetic(seed):
    rng = random.Random(seed)
    words = [
        "rivers",
        "parks",
        "trails",
        "bridges",
        "ferries",
        "gardens",
        "buyers",
        "vessels",
        "markets",
        "offices",
        "stadiums",
        "towers",
        "windows",
        "arches",
        "forests",
        "маршруты",
        "города",
        "дороги",
        "станции",
        "озёра",
        "écoles",
        "musées",
        "gares",
        "plages",
        "forêts",
        "usines",
        "hôtels",
        "banques",
        "villes",
        "théâtres",
    ]
    lengths = [5] * 205 + [7] * 614 + [9] * 205
    rng.shuffle(lengths)
    facts = [
        [sha(encode([seed, i])), f"port{i:04}", "lists", " ".join(rng.sample(words, n - 2))]
        for i, n in enumerate(lengths)
    ]
    queries = []
    for n, kind, i in itertools.product(
        (4, 7, 12), ("exact", "prefix", "miss", "collision"), range(4)
    ):
        terms = rng.sample(words, n)
        if kind == "prefix":
            terms = [w[:-1] if i % 2 else w + "s" for w in terms]
        elif kind in ("miss", "collision"):
            stem = "portx" if kind == "collision" else "void"
            terms = [stem + str(j) for j in rng.sample(range(10000), n)]
        queries.append([f"{kind}-{n}-{i}", " ".join(terms)])
    rng.shuffle(queries)
    return {"facts": facts, "queries": queries}


def queries(panel, fixture):
    from morgan_brain.models import MemoryQuery

    if panel == "primary":
        return [
            MemoryQuery(**SCOPE, text=t, effective_at=NOW, keyword_only=True, top_k=8)
            for _, t in fixture["queries"]
        ]
    return [
        MemoryQuery(
            user_id="owner",
            project="work",
            **scope,
            text=t,
            top_k=8,
            keyword_only=True,
            effective_at=fp.NOW - timedelta(microseconds=int(i == 6)),
        )
        for scope in fp.SCOPES.values()
        for i, t in enumerate(fp.TERMS)
    ]


async def populate(gate, panel, fixture, seed):
    from morgan_brain.models import TemporalFact

    if panel == "control":
        return await fp.seed_database(gate, seed, 64)
    for key, sub, pred, obj in fixture["facts"]:
        fact = TemporalFact(
            **SCOPE,
            id=key,
            subject=sub,
            predicate=pred,
            object=obj,
            source="tool_observed",
            valid_from=NOW,
        )
        assert await gate.upsert_fact(fact, now=NOW) == key
    current = await gate.current_facts(**SCOPE, effective_at=NOW)
    assert {f.id: (f.subject, f.predicate, f.object) for f in current} == {
        key: (sub, pred, obj) for key, sub, pred, obj in fixture["facts"]
    }
    return sha(encode(fixture["facts"]))


def answer(panel, q, out):
    if panel == "control":
        return fp.check(q, out)
    assert out.abstained == (not out.memories)
    assert out.reason == ("empty" if out.abstained else "keyword_only")
    assert len(out.memories) <= 8 and all(
        m.user_id == q.user_id and m.project == q.project and m.kind == "semantic"
        for m in out.memories
    )
    return sr.digest([out.reason, out.abstained, [m.model_dump(mode="json") for m in out.memories]])


async def measure(gate, panel, requests, block):
    order = list(range(len(requests)))
    if panel == "primary":
        random.Random(301 + block).shuffle(order)
    for q in requests[:4]:
        await gate.recall(q)
    times, peaks, checks = [], [], [None] * len(requests)
    for i in order:
        q = requests[i]
        start = time.monotonic_ns()
        out = await gate.recall(q)
        times.append(time.monotonic_ns() - start)
        checks[i] = answer(panel, q, out)
        del out
    for i, q in enumerate(requests[:8]):
        gc.collect()
        tracemalloc.start(1)
        initial = tracemalloc.get_traced_memory()[0]
        out = await gate.recall(q)
        peaks.append(tracemalloc.get_traced_memory()[1] - initial)
        tracemalloc.stop()
        assert answer(panel, q, out) == checks[i]
        del out
    return {"ns": times, "peak": peaks, "answers": sr.digest(checks)}


def check_packages():
    root = Path.cwd() / "morgan_brain"
    for name, mod in sys.modules.items():
        if name == "morgan_brain" or name.startswith("morgan_brain."):
            assert Path(mod.__file__).resolve().is_relative_to(root)


async def worker(directory, seed, block):
    import resource

    from morgan_brain.composition import build_memory_module
    from morgan_brain.logging_setup import configure_logging
    from morgan_brain.memory.gate import MemoryGate
    from morgan_brain.memory.store.db import open_db

    check_packages()
    configure_logging(logging.WARNING)
    assert not tracemalloc.is_tracing()
    blob = (directory / "fixture").read_bytes()
    fixture = json.loads(blob)
    result = {"input": sha(blob), "queries": sha(encode(fixture["queries"]))}
    for panel in PANELS:
        now = NOW if panel == "primary" else fp.NOW
        path = directory / panel
        assert path.exists() == (block >= 0)
        req = queries(panel, fixture)
        result[panel + "_requests"] = sr.digest([q.model_dump(mode="json") for q in req])
        start = time.monotonic_ns()
        with closing(open_db(str(path))) as conn:
            gate = MemoryGate(
                build_memory_module(conn, embedder=None, dim=16, clock=lambda now=now: now)
            )
            if block < 0:
                result[panel] = await populate(gate, panel, fixture, seed)
            else:
                conn.execute("PRAGMA query_only=ON")
                result[panel] = await measure(gate, panel, req, block)
        if block < 0:
            result[panel + "_build_ns"] = time.monotonic_ns() - start
            result[panel + "_bytes"] = path.stat().st_size
    check_packages()
    result["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert result["rss_kib"] <= 512 * 1024
    return result


def schedule(arms):
    orders = ["".join(p) for p in itertools.permutations(arms)]
    return [(seed, arm) for seed in (0, 301) for arm in orders * (6 // len(orders))]


def comparison(base, candidate, increment=False):
    savings = [1 - Fraction(sum(b), sum(a)) for a, b in zip(base, candidate, strict=True)]
    rng = random.Random(301)
    samples = sorted(median(rng.choices(savings, k=12)) for _ in range(10000))
    by_seed = [median(savings[:6]), median(savings[6:])]
    wins = sum(x > 0 for x in savings)
    threshold = Fraction(1 if increment else 2, 10)
    return {
        "saving": float(median(savings)),
        "wins": wins,
        "by_seed": list(map(float, by_seed)),
        "ci95": [float(samples[i]) for i in (249, 9749)],
        "passed": median(savings) >= threshold
        and samples[249] > 0
        and (increment or (wins >= 10 and min(by_seed) > 0)),
    }


def score(blocks, selected=None):
    arms = "AB" if selected == "B" else "ABC"
    ns, peaks, tails = {}, {}, {}
    assert len(blocks) == 12
    for panel, n in PANELS.items():
        ns[panel], peaks[panel], tails[panel] = {}, {}, {}
        for arm in arms:
            rows = [b[arm][panel] for b in blocks]
            for row in rows:
                assert len(row["ns"]) == n and len(row["peak"]) == 8
                assert all(
                    isinstance(x, int) and not isinstance(x, bool) and x > 0
                    for x in row["ns"] + row["peak"]
                )
            runs = ns[panel][arm] = [row["ns"] for row in rows]
            peaks[panel][arm] = median(median(list(map(Fraction, r["peak"]))) for r in rows)
            pooled = list(itertools.chain.from_iterable(runs))
            tails[panel][arm] = [sr.percentile(pooled, p) for p in (0.5, 0.95, 0.99)]
    results = {}
    for arm in arms[1:]:
        main = ns["primary"]
        result = results[arm] = comparison(main["A"], main[arm])
        guards = {"control_total": sr.median_total_within(ns["control"]["A"], ns["control"][arm])}
        for panel in PANELS:
            guards[panel + "_p95"] = sr.median_p95_within(ns[panel]["A"], ns[panel][arm])
            guards[panel + "_peak"] = 10 * peaks[panel][arm] <= 11 * peaks[panel]["A"]
        if arm == "C":
            result["increment"] = comparison(main["B"], main["C"], True)
            guards["increment"] = result["increment"]["passed"]
        result["guards"] = guards
        result["passed"] &= all(guards.values())
    choice = next((a for a in (selected or "CB") if results[a]["passed"]), None)
    return {"selected": choice, "results": results, "p50_p95_p99_ns": tails}


def identity(roots, heads):
    trees = {}
    assert len(set(heads.values())) == len(set(roots.values())) == 3
    for arm, root in roots.items():
        ss.verify(root, heads[arm])
        trees[arm] = subprocess.check_output(
            ["git", "rev-parse", "HEAD:morgan_brain"], cwd=root, text=True
        ).strip()
    assert len(set(trees.values())) == 3
    files = [SCRIPT, Path(fp.__file__), Path(sr.__file__), Path(ss.__file__)]
    return {"heads": heads, "trees": trees, "code": {p.name: sha(p.read_bytes()) for p in files}}


def prior(paths, manifest):
    selected = None
    answers = None
    for path, cpu in zip(paths, (4, 9), strict=True):
        dev = json.loads(path.read_bytes())
        assert dev["identity"] == manifest and dev["seed"] == DEV and dev["cpu"] == cpu
        assert dev["fixture"]["input"] == PUBLIC
        assert dev["fixture"]["queries"] == QUESTIONS
        assert [(b["hashseed"], b["order"]) for b in dev["blocks"]] == schedule("ABC")
        assert answers is None or answers == dev["answers"]
        answers = dev["answers"]
        check = score(dev["blocks"])
        assert check == dev["score"] and check["selected"]
        assert not selected or selected == check["selected"]
        selected = check["selected"]
    return selected


def run():
    import sqlite_vec

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dev", type=Path)
    modes.add_argument("--holdout", nargs=2, type=Path)
    parser.add_argument("--b-sha", required=True)
    parser.add_argument("--c-sha", required=True)
    parser.add_argument("roots", nargs=3, type=Path)
    args = parser.parse_args()
    roots = {a: p.resolve() for a, p in zip("ABC", args.roots, strict=True)}
    heads = {"A": BASE, "B": args.b_sha, "C": args.c_sha}
    manifest = identity(roots, heads)
    (cpu,) = os.sched_getaffinity(0)
    versions = (platform.python_version(), sqlite3.sqlite_version, sqlite_vec.__version__)
    assert versions == ("3.12.3", "3.45.1", "0.1.9")
    if args.dev:
        seed, selected = DEV, None
        blob = args.dev.read_bytes()
        assert len(blob) == 131847 and sha(blob) == PUBLIC
        assert sha(encode(json.loads(blob)["queries"])) == QUESTIONS
    else:
        seed, selected = HELD, prior(args.holdout, manifest)
        blob = encode(synthetic(seed))
    plan = schedule("AB" if selected == "B" else "ABC")
    blocks, answers = [], {}
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "fixture").write_bytes(blob)

        def invoke(arm, idx, hashseed):
            root = roots[arm]
            raw = subprocess.check_output(
                [sys.executable, "-B", str(SCRIPT), "worker", directory, str(seed), str(idx)],
                cwd=root,
                env=dict(os.environ, PYTHONPATH=str(root), PYTHONHASHSEED=str(hashseed)),
                timeout=600 - (time.monotonic() - start),
            )
            return json.loads(raw)

        fixture = invoke("A", -1, 0)
        assert fixture["input"] == sha(blob)
        for i, (hashseed, order) in enumerate(plan):
            block = {"order": order, "hashseed": hashseed}
            for arm in order:
                row = invoke(arm, i, hashseed)
                assert row.pop("input") == fixture["input"]
                assert row.pop("queries") == fixture["queries"]
                for panel in PANELS:
                    field = panel + "_requests"
                    assert row.pop(field) == fixture[field]
                    value = row[panel].pop("answers")
                    assert answers.setdefault(panel, value) == value
                block[arm] = row
            blocks.append(block)
    assert identity(roots, heads) == manifest
    hardware = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return {
        "identity": manifest,
        "cpu": cpu,
        "hardware": hardware,
        "platform": platform.platform(),
        "python_sqlite_vec": versions,
        "seed": seed,
        "fixture": fixture,
        "answers": answers,
        "blocks": blocks,
        "frozen": selected,
        "score": score(blocks, selected),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: assertions are required")
    if sys.argv[1:2] == ["worker"]:
        print(
            json.dumps(asyncio.run(worker(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))))
        )
    else:
        print(json.dumps(run()))
