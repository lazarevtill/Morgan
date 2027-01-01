"""Run pinned to CPU 4 or 9 with A C checkout paths. Combine with --compare CPU4 CPU9."""

import argparse
import asyncio
import itertools
import json
import logging
import os
import platform
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from statistics import median

if __package__:
    from . import fact_words as fw
else:
    import fact_words as fw

C = "1978f0c7b97fac6f51b9a10d61297c57d815d593"
TREES = {
    "A": "5748509d27dc91e2bedda633afb2a0568148e0f2",
    "C": "554244d8ffa61f69baf35d1b7fa55e7528a0c2a8",
}
CASES = ((0, 128), (1, 1), (1, 64), (1, 128), (16, 128))
SCHEDULE = tuple(itertools.product((0, 301, 0, 301), ("AC", "CA")))
SCRIPT = Path(__file__).resolve()


async def worker(cases, clock):
    import resource

    from morgan_brain.composition import build_memory_module
    from morgan_brain.logging_setup import configure_logging
    from morgan_brain.memory.gate import MemoryGate
    from morgan_brain.memory.store.db import open_db

    fw.check_packages()
    configure_logging(logging.WARNING)
    ns, answers = {}, {}
    for count, size in cases:
        identifiers = " ".join(f"user{i:04}" for i in range(size))
        fixture = {
            "facts": [[f"id{i}", f"subject{i}", "lists", identifiers] for i in range(count)],
            "queries": [("stem", "user"), ("mixed", "user profile"), ("exact", identifiers)],
        }
        with closing(open_db(":memory:")) as conn:
            gate = MemoryGate(
                build_memory_module(conn, embedder=None, dim=16, clock=lambda: fw.NOW)
            )
            await fw.populate(gate, "primary", fixture, 0)
            conn.execute("PRAGMA query_only=ON")
            for (kind, _), q in zip(
                fixture["queries"], fw.queries("primary", fixture), strict=True
            ):
                cell = f"{count}/{size}/{kind}"
                samples = ns[cell] = []
                for j in range(28):
                    start = clock()
                    out = await gate.recall(q)
                    elapsed = clock() - start
                    if j >= 4:
                        samples.append(elapsed)
                    assert len(out.memories) == min(count, 8)
                    digest = fw.answer("primary", q, out)
                    assert answers.setdefault(cell, digest) == digest
                    del out
    fw.check_packages()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert rss <= 512 * 1024
    return {"answers": answers, "rss_kib": rss, "ns": ns}


def score(blocks):
    assert [(r["seed"], r["order"]) for r in blocks] == list(SCHEDULE)
    cells = set(blocks[0]["A"]["ns"])
    for block in blocks:
        for arm in "AC":
            timings = block[arm]["ns"]
            assert cells == timings.keys()
            assert all(len(row) == 24 and all(t > 0 for t in row) for row in timings.values())
    summary = {}
    failures = []
    for cell in sorted(cells):
        for metric, fn in (
            ("mean", lambda r: Fraction(sum(r), len(r))),
            ("p95", lambda r: Fraction(fw.sr.percentile(r, 0.95))),
        ):
            a, c = [median(fn(b[arm]["ns"][cell]) for b in blocks) for arm in "AC"]
            key = cell + "/" + metric
            summary[key] = [float(a), float(c)]
            if 10 * c > 11 * a and c - a > 100000:
                failures.append(key)
    return {"median_ns_AC": summary, "failures": failures}


def combine(receipts):
    a, b = receipts
    assert [a["cpu"], b["cpu"]] == [4, 9]
    for field in ("code", "trees", "versions", "answers"):
        assert a[field] == b[field]
    for r in receipts:
        expected = {f"{n}/{s}/{k}" for n, s in CASES for k in ("stem", "mixed", "exact")}
        assert r["answers"].keys() == r["blocks"][0]["A"]["ns"].keys() == expected
        assert r["trees"] == TREES and r["score"] == score(r["blocks"])
    both = sorted(set(a["score"]["failures"]) & set(b["score"]["failures"]))
    return {"veto": both, "passed": not both}


def check(roots, heads):
    for arm, path in roots.items():
        fw.ss.verify(path, heads[arm])
        assert (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD:morgan_brain"], cwd=path, text=True
            ).strip()
            == TREES[arm]
        )


def run():
    import sqlite_vec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--c-sha", default=C)
    parser.add_argument("paths", type=Path, nargs=2)
    args = parser.parse_args()
    if args.compare:
        return combine([json.loads(p.read_bytes()) for p in args.paths])
    roots = dict(zip("AC", args.paths, strict=True))
    heads = {"A": fw.BASE, "C": args.c_sha}
    check(roots, heads)
    (cpu,) = os.sched_getaffinity(0)
    versions = (platform.python_version(), sqlite3.sqlite_version, sqlite_vec.__version__)
    assert cpu in (4, 9) and versions == ("3.12.3", "3.45.1", "0.1.9")
    blocks, answers = [], None
    deadline = time.monotonic() + 600
    for seed, order in SCHEDULE:
        block = {"seed": seed, "order": order}
        for arm in order:
            root = roots[arm].resolve()
            raw = subprocess.check_output(
                [sys.executable, "-B", str(SCRIPT), "worker"],
                cwd=root,
                env=dict(os.environ, PYTHONPATH=str(root), PYTHONHASHSEED=str(seed)),
                timeout=deadline - time.monotonic(),
            )
            row = json.loads(raw)
            expected = row.pop("answers")
            assert answers is None or answers == expected
            answers = expected
            block[arm] = row
        blocks.append(block)
    check(roots, heads)
    return {
        "cpu": cpu,
        "versions": versions,
        "heads": heads,
        "trees": TREES,
        "code": {
            p.name: fw.sha(p.read_bytes())
            for p in (SCRIPT, fw.SCRIPT, Path(fw.sr.__file__), Path(fw.ss.__file__))
        },
        "blocks": blocks,
        "score": score(blocks),
        "answers": answers,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    if sys.argv[1:] == ["worker"]:
        print(json.dumps(asyncio.run(worker(CASES, time.monotonic_ns))))
    else:
        print(json.dumps(run()))
