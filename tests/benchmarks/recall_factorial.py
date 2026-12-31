"""Use one pinned CPU. Run recall_factorial.py --dev M A B E with four trusted checkouts.

Use --holdout instead only after development passes. See the frozen factorial.md protocol.
"""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import sqlite3
import subprocess
import sys
import tempfile
from datetime import UTC, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import scoped_recall as sr

ORDER = ("MAEB", "ABME", "BEAM", "EMBA") * 2
ZONES = (UTC, timezone(timedelta(minutes=330)), timezone(timedelta(minutes=-210)))
ORIGINAL = sr.corpus
SCRIPT = Path(__file__).resolve()


def group_time(seed, cycle, project):
    rng = random.Random(f"{seed}-{cycle}-{project}")  # noqa: S311 - seeded fixture
    return (
        sr.NOW
        - timedelta(hours=cycle * 24 + project)
        + timedelta(microseconds=rng.randrange(10**6))
    )


def corpus(count, projects, seed):
    # Concentrate the same held-out histories in the single-project control.
    for i, row in enumerate(ORIGINAL(count, 16 if projects == 1 else projects, seed)):
        group, slot = divmod(i, 32)
        cycle, number = divmod(group, 16 if projects == 1 else projects)
        if slot == 0:
            start = group_time(seed, cycle, number)
        row["created_at"] = (start + (row["created_at"] - sr.NOW)).astimezone(ZONES[group % 3])
        if projects == 1:
            row["project"] = "personal"
        ticket = cycle if row["user_id"] == "owner" else cycle - 14
        suffix = f"{seed}n{ticket}"
        tag = ""
        if slot in (1, 7, 15, 23):
            tag = "branch" + suffix
        elif slot >= 27:
            tag = "ticket" + suffix
        row["content"] = f"area{seed}n{slot % 8} {tag} {row['id']}"
        yield row


def questions(panel):
    _, projects, seed = sr.SPLITS[sr.PANELS[panel]]
    rng = random.Random(seed)  # noqa: S311 - seeded fixture
    for cycle in range(8):
        number = rng.randrange(1, 16 if projects == 1 else projects)
        cutoff = group_time(seed, cycle, number) + timedelta(microseconds=cycle % 4 - 2)
        for term in ("ticket", "branch", "missing", "area"):
            yield {
                "user_id": "owner",
                "project": sr.project(number) if projects != 1 else "personal",
                "text": f"{term}{seed}n{cycle}",
                "effective_at": cutoff,
                "include_personal": panel == "two",
                "all_projects": panel == "all",
                "top_k": 8,
            }


def summarize(blocks, primary):
    comparisons = {}
    passed = True
    for arm, limit in (("M", Fraction(4, 5)), ("A", Fraction(19, 20)), ("B", Fraction(19, 20))):
        stats = sr.summarize([blocks[arm], blocks["E"]])
        del stats["blocks_ns"]
        comparisons[arm] = stats
        if primary:
            passed &= (
                sr.median_time_ratio(blocks[arm], blocks["E"]) <= limit
                and stats["wins"] >= 7
                and stats["paired_ci95"][0] > 0
            )
        passed &= sr.median_total_within(blocks[arm], blocks["E"])
        passed &= sr.median_p95_within(blocks[arm], blocks["E"])
    return {"pass": passed, "E_vs": comparisons, "blocks_ns": blocks}


def compare(paths, directory, stage):
    def run(arm, action):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-B", str(SCRIPT), stage, action, str(directory)],
                cwd=paths[arm],
                env={**os.environ, "PYTHONPATH": str(paths[arm]), "PYTHONHASHSEED": "0"},
            )
        )

    affinity = sorted(os.sched_getaffinity(0))
    assert len(affinity) == 1, "Pin one CPU with taskset"
    heads = {a: sr.revision(path) for a, path in paths.items()}
    assert len(set(heads.values())) == 4
    vec = run("M", "prepare")
    panels = {p: {a: [] for a in paths} for p in sr.PANELS}
    expected = {}
    for order in ORDER:
        for arm in order:
            measured = run(arm, "measure")
            for panel, split in sr.PANELS.items():
                result = measured[panel]
                if panel not in expected:
                    rows, queries = list(corpus(*sr.SPLITS[split])), list(questions(panel))
                    sr.check(rows, queries, result["ids"], panel == "hybrid")
                    expected[panel] = {
                        "corpus_sha256": sr.digest(rows),
                        "queries_sha256": sr.digest(queries),
                        "answer_sha256": result["answer_sha256"],
                    }
                assert result["answer_sha256"] == expected[panel]["answer_sha256"], (arm, panel)
                assert len(result["ns"]) == 32
                panels[panel][arm].append(result["ns"])
    assert heads == {a: sr.revision(path) for a, path in paths.items()}
    stats = {p: expected[p] | summarize(blocks, p == stage) for p, blocks in panels.items()}
    return {
        "heads": heads,
        "file_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (SCRIPT, Path(sr.__file__))
        },
        "cpu_affinity": affinity,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "sqlite_vec": vec,
        "splits": sr.SPLITS,
        "warmup": sr.WARMUP,
        "order": ORDER,
        "primary": stage,
        "panels": stats,
        "timing_gate": all(s["pass"] for s in stats.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group(required=True)
    stages.add_argument("--dev", action="store_true")
    stages.add_argument("--holdout", action="store_true")
    parser.add_argument(
        "paths", type=Path, nargs=4, metavar="CHECKOUT", help="main, project, clock, combined"
    )
    if sys.argv[1:2] in (["dev"], ["held"]):
        stage, action, directory = sys.argv[1:]
        assert action in ("prepare", "measure")
    else:
        args = parser.parse_args()
        stage = "dev" if args.dev else "held"
        action = None
    if stage == "dev":
        splits = {"dev": (4096, 8, 7217)}
        panels = {"dev": "dev"}
    else:
        splits = {"held": (8192, 16, 9613), "single": (8192, 1, 9613)}
        panels = {k: v for k, v in sr.PANELS.items() if k != "dev"}
    with patch.multiple(
        sr, PANELS=panels, SPLITS=splits, PAIRS=len(ORDER), corpus=corpus, questions=questions
    ):
        if action:
            return asyncio.run(sr.worker(Path(directory), action == "prepare"))
        paths = dict(zip("MABE", (p.resolve() for p in args.paths), strict=True))
        with tempfile.TemporaryDirectory() as tmp:
            return compare(paths, Path(tmp), stage)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    print(json.dumps(main(), separators=(",", ":")))
