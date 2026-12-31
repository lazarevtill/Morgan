"""Compare two trusted, clean Morgan checkouts against the pinned SciFact dev panel on Linux."""

import asyncio
import hashlib
import json
import math
import os
import platform
import random
import sqlite3
import statistics
import subprocess
import sys
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

INPUTS = {
    "corpus.jsonl": "b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62",
    "claims_dev.jsonl": "86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217",
}


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Use clean source trees")
    return git("rev-parse", "HEAD")


def pages(conn):
    return (
        conn.execute("PRAGMA page_count").fetchone()[0]
        * conn.execute("PRAGMA page_size").fetchone()[0]
    )


async def block(data):
    import resource

    from examples import scifact_recall as panel
    from morgan_brain.memory import revisions

    for module in panel, revisions:
        if not Path(module.__file__).is_relative_to(Path.cwd()):
            raise RuntimeError("Benchmark imported sources from a different checkout")
    docs, questions, selection = panel.select_inputs(data)
    assert selection["selection_ids_sha256"] == (
        "9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde"
    )
    with closing(sqlite3.connect(":memory:")) as plain, closing(panel.open_db(":memory:")) as db:
        plain_time = panel.ingest_baseline(plain, docs)
        gate, gate_time = await panel.ingest_morgan(db, docs)
        await panel.score_queries(plain, gate, questions[:8])
        standalone, morgan = await panel.score_queries(plain, gate, questions)
        result = {
            "selection": selection,
            "empty": panel.measure([([], gold) for _, _, gold in questions]),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        for name, (rows, times), ingest, conn in (
            ("fts", standalone, plain_time, plain),
            ("gate", morgan, gate_time, db),
        ):
            ids = [ranking for ranking, _ in rows]
            assert len(ids) == len(times) == 158
            result[name] = {
                "metrics": panel.measure(rows),
                "ranking_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "db_bytes": pages(conn),
                "ingest_s": round(ingest, 5),
                "query_us": [round(t * 1e6) for t in times],
            }
        return result


def compare(roots, data):
    for filename, digest in INPUTS.items():
        if hashlib.sha256((data / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input: {filename}")
    commits = [revision(root) for root in roots]
    runs = []
    for i in range(10):
        pair = {}
        for arm in (i % 2, 1 - i % 2):
            root = roots[arm]
            pair[arm] = json.loads(
                subprocess.check_output(
                    [sys.executable, str(Path(__file__).resolve()), "--block", str(data)],
                    cwd=root,
                    env={**os.environ, "PYTHONPATH": str(root), "PYTHONHASHSEED": "0"},
                )
            )
        runs.append([pair[0], pair[1]])
    assert commits == [revision(root) for root in roots]
    reference = runs[0][0]
    common = {key: reference[key] for key in ("selection", "empty")}
    for name in ("fts", "gate"):
        common[name] = {key: reference[name][key] for key in ("metrics", "ranking_sha256")}
    for pair in runs:
        for run in pair:
            for key in ("selection", "empty"):
                if run.pop(key) != common[key]:
                    raise ValueError(f"Changed {key}")
            for name in ("fts", "gate"):
                for key, expected in common[name].items():
                    if run[name].pop(key) != expected:
                        raise ValueError(f"Changed {name} {key}")

    totals = [[sum(arm["gate"]["query_us"]) for arm in pair] for pair in runs]
    gains = [1 - after / before for before, after in totals]
    rng = random.Random(301)  # noqa: S311 - fixed bootstrap seed
    samples = sorted(statistics.median(rng.choices(gains, k=10)) for _ in range(10000))
    summary = {}
    for name, arm in (("fts", 0), ("main", 0), ("candidate", 1)):
        times = [pair[arm]["fts" if name == "fts" else "gate"]["query_us"] for pair in runs]
        summary[name] = {
            f"p{q}_ms": statistics.median(sorted(t)[math.ceil(q * len(t) / 100) - 1] for t in times)
            / 1000
            for q in (50, 95, 99)
        }
    return {
        "revisions": commits,
        "inputs": INPUTS,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "sqlite_vec": version("sqlite-vec"),
        "results": common,
        "median_block_percentiles": summary,
        "paired_savings": gains,
        "median_savings": statistics.median(gains),
        "bootstrap_95": [samples[249], samples[9749]],
        "runs_main_candidate": runs,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required for SciFact selection and parity checks")
    if sys.argv[1:2] == ["--block"]:
        print(json.dumps(asyncio.run(block(Path(sys.argv[2])))))
    else:
        main, candidate, directory = (Path(value).resolve() for value in sys.argv[1:])
        print(json.dumps(compare([main, candidate], directory), separators=(",", ":")))
