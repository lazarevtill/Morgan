"""Paired Linux MemoryGate.evidence benchmark. Supply --dev or --holdout DEV_RECEIPT."""

# ruff: noqa: S311 -- deterministic synthetic fixtures and bootstrap
import argparse
import asyncio
import hashlib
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
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from statistics import median

if __package__:
    from . import scoped_recall as sr
else:
    import scoped_recall as sr

MAIN = "f2d8857d41928d60f456461b61afdf7f076c91cc"
SCRIPT = Path(__file__).resolve()
NOW = datetime(2026, 12, 1, tzinfo=UTC)
TICK = timedelta(microseconds=1)
START = NOW - timedelta(days=2)
DEV, HELD = 2633, 6269
GROUPS = {"cluster": 24, "unique": 6, "partial": 6, "mixed": 6, "single": 6}
PAIRS, PASSES = 8, 5


def history(seed, h, rng, rows, cases):
    """s0 is corrected at NOW. s1 gets a rival branch then both leaves are merged."""
    from morgan_brain.models import Memory, TemporalFact

    scope = {"user_id": f"owner{h // 2 % 2}", "project": ("work", "personal")[h % 2]}
    prefix = f"{seed}-{h}-"

    def text():
        return ("A project handoff. Проверка задач. " * 25)[: rng.randint(100, 800)]

    def event(key, *parents, at=START):
        identity = prefix + key
        rows[identity] = Memory(
            **scope,
            id=identity,
            source="user_stated",
            author_id=scope["user_id"],
            created_at=at,
            content=text(),
            revises_event_ids=list(parents),
        )
        return identity

    def fact(name, support, source="agent_inferred"):
        identity = prefix + name
        rows[identity] = TemporalFact(
            **scope,
            id=identity,
            subject=identity,
            predicate="notes",
            object=text(),
            source=source,
            support_event_ids=support,
            valid_from=START,
        )
        return identity

    def request(group, ids, at):
        cases.append(
            (group, dict(**scope, evidence_ids=rng.sample(ids, len(ids)), effective_at=at))
        )

    root = event("root")
    s = [event("s0"), event("s1", root), *(event(f"s{i}") for i in range(2, 48))]
    groups = [(4, 3)] * 4 if seed == DEV else [(3, 2), (3, 3), (2, 4)]
    cluster = []
    for g, (count, width) in enumerate(groups):
        support = [s[g], *s[4 + 3 * g : 4 + 3 * g + width - 1]]
        cluster.extend(fact(f"c{g}-{i}", support) for i in range(count))
    times = (NOW - TICK, NOW, NOW + TICK)
    for at in times:
        request("cluster", cluster, at)
    if h < 6:
        at = times[h % 3]
        n = range(len(cluster))
        request("unique", [fact(f"u{i}", s[3 * i : 3 * i + 3]) for i in n], at)
        request("partial", [fact(f"p{i}", [s[46], s[47], s[4 + i]]) for i in n], at)
        request("single", [cluster[0]], at)
        request(
            "mixed",
            [
                fact("intrinsic", [], "user_stated"),
                fact("unsupported", []),
                s[0],
                s[0],
                f"{seed}-{h ^ 2}-c0-0",
                f"{seed}-{h ^ 1}-s0",
                prefix + "missing",
            ],
            at,
        )
    event("changed", s[0], at=NOW)
    right = event("right", root, at=NOW)
    event("merged", s[1], right, at=NOW + TICK)


def fixture(seed):
    rng = random.Random(seed)
    rows, cases = {}, []
    for h in range(8):
        history(seed, h, rng, rows, cases)
    rng.shuffle(cases)
    return rows, cases


async def populate(path, rows):
    from morgan_brain.composition import build_memory_module
    from morgan_brain.memory.gate import MemoryGate
    from morgan_brain.memory.store.db import open_db
    from morgan_brain.models import Memory

    with path.open("xb"):
        pass
    with closing(open_db(str(path))) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: NOW))
        for row in rows.values():
            if isinstance(row, Memory):
                await gate.store(row)
            else:
                await gate.upsert_fact(row, now=START)


def expected(row, at):
    if hasattr(row, "content"):
        return "inactive" if at >= NOW else "active"  # only s0 is requested
    if not row.support_event_ids:
        return "intrinsic" if row.id.endswith("intrinsic") else "unsupported"
    roots = {key.split("-")[-1] for key in row.support_event_ids}
    if ("s0" in roots and at >= NOW) or ("s1" in roots and at > NOW):
        return "inactive_support"
    return "conflicted_support" if "s1" in roots and at == NOW else "current"


async def inspect(gate, rows, req, result):
    ids = list(dict.fromkeys(req["evidence_ids"]))
    assert result.requested_ids == ids and result.schema_version == "morgan.evidence.v1"
    scope = req["user_id"], req["project"]
    assert (result.user_id, result.project) == scope
    states = {
        i: expected(rows[i], req["effective_at"])
        for i in ids
        if i in rows and (rows[i].user_id, rows[i].project) == scope
    }
    assert result.missing_ids == [i for i in ids if i not in states]
    assert [r.id for r in result.records] == list(states)
    for r in result.records:
        assert (r.user_id, r.project) == scope
        assert (r.support_state or r.revision_state) == states[r.id]
        assert r.support_event_ids == rows[r.id].support_event_ids
    # Keep the independent selection checks below the 16 KiB context limit.
    return [await selection(gate, req, ids[j : j + 4], states) for j in range(0, len(ids), 4)]


async def selection(gate, req, ids, states):
    selections = [
        {
            "section": "current_facts",
            "event_id": i,
            "start": 0,
            "end": 1,
            "quote": "A" if i.endswith("-s0") else i[0],
        }
        for i in ids
    ]
    context = await gate.inspect_context(**dict(req, evidence_ids=ids), selections=selections)
    keep = [i for i in ids if states.get(i) in ("active", "current")]
    section = context["sections"]["current_facts"]
    assert context["action_authority"] == "none"
    assert [v["event_id"] for v in section["items"]] == keep
    assert [v["event_id"] for v in context["withheld"]] == [i for i in ids if i not in keep]
    assert section["status"] == (
        "contested"
        if any(states.get(i) == "conflicted_support" for i in ids)
        else "unverified"
        if keep
        else "unknown"
    )
    return sr.digest(context)


async def worker(mode, path, seed):
    import morgan_brain
    from morgan_brain.composition import open_evidence_context
    from morgan_brain.logging_setup import configure_logging

    assert Path(morgan_brain.__file__).parent == Path.cwd() / "morgan_brain"
    configure_logging(logging.WARNING)
    rows, cases = fixture(seed)
    if mode == "seed":
        await populate(path, rows)
        return sr.digest([row.model_dump(mode="json") for row in rows.values()])
    ctx = open_evidence_context(path)
    with closing(ctx.conn):
        for _, req in cases[:8]:
            await ctx.gate.evidence(**req)
        times, answers = [], []
        for _, req in cases * PASSES:
            start = time.perf_counter_ns()
            result = await ctx.gate.evidence(**req)
            times.append(time.perf_counter_ns() - start)
            answers.append(result)
        contexts = [
            await inspect(ctx.gate, rows, req, result)
            for (_, req), result in zip(cases, answers[: len(cases)], strict=True)
        ]
        hashes = [
            sr.digest(
                [
                    r.schema_version,
                    r.user_id,
                    r.project,
                    r.requested_ids,
                    r.missing_ids,
                    [m.model_dump(mode="json") for m in r.records],
                ]
            )
            for r in answers
        ]
        assert hashes == hashes[: len(cases)] * PASSES
        return {
            "times_ns": times,
            "labels": [g for g, _ in cases],
            "requests": sr.digest(cases),
            "evidence": sr.digest(hashes),
            "contexts": sr.digest(contexts),
        }


def score(labels, blocks):
    """Resample whole AB/BA pairs, keeping the five passes together within each process."""
    assert Counter(labels) == GROUPS and len(blocks) == 2
    assert all(len(arm) == PAIRS for arm in blocks)
    assert all(
        len(row) == len(labels) * PASSES
        and all(isinstance(t, int) and not isinstance(t, bool) and t > 0 for t in row)
        for arm in blocks
        for row in arm
    )

    def select(group):
        return [
            [
                [t for t, name in zip(row, labels * PASSES, strict=True) if name == group]
                for row in arm
            ]
            for arm in blocks
        ]

    base, candidate = select("cluster")
    savings = [1 - Fraction(sum(b), sum(a)) for a, b in zip(base, candidate, strict=True)]
    wins = sum(x > 0 for x in savings)
    rng = random.Random(301)
    samples = sorted(median(rng.choices(savings, k=PAIRS)) for _ in range(10000))
    guards = {g: sr.median_total_within(*select(g)) for g in GROUPS if g != "cluster"}
    guards.update(
        cluster_p95=sr.median_p95_within(base, candidate), all_p95=sr.median_p95_within(*blocks)
    )
    passed = (
        median(savings) >= Fraction(1, 5)
        and wins >= 7
        and samples[249] > 0
        and all(guards.values())
    )
    return {
        "passed": passed,
        "wins": wins,
        "saving": float(median(savings)),
        "ci95": [float(samples[i]) for i in (249, 9749)],
        "guards": guards,
    }


def verify(root, sha):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    assert git("rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert not git("status", "--porcelain", "--untracked-files=all")
    assert git("rev-parse", "HEAD") == sha


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--dev", action="store_true")
    split.add_argument("--holdout", type=Path, metavar="DEV_RECEIPT")
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("roots", type=Path, nargs=2)
    args = parser.parse_args()
    heads = [MAIN, args.candidate_sha]
    assert heads[0] != heads[1]
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (SCRIPT, Path(sr.__file__))}
    if args.holdout:
        dev = json.loads(args.holdout.read_text())
        assert dev["seed"] == DEV and dev["heads"] == heads and dev["code"] == code
        assert dev["score"] == score(dev["labels"], dev["blocks_ns"]) and dev["score"]["passed"]
    cpu = sorted(os.sched_getaffinity(0))
    assert len(cpu) == 1, "pin the driver to one CPU with taskset"
    roots = [r.resolve() for r in args.roots]
    seed = DEV if args.dev else HELD
    blocks = [[], []]
    with tempfile.TemporaryDirectory() as tmp:

        def invoke(arm, mode):
            return json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        str(SCRIPT),
                        mode,
                        str(Path(tmp) / "sources.db"),
                        str(seed),
                    ],
                    cwd=roots[arm],
                    env=dict(os.environ, PYTHONPATH=str(roots[arm]), PYTHONHASHSEED="0"),
                )
            )

        for root, sha in zip(roots, heads, strict=True):
            verify(root, sha)
        corpus = invoke(0, "seed")
        reference = None
        for pair in range(PAIRS):
            for arm in (pair % 2, 1 - pair % 2):
                result = invoke(arm, "measure")
                blocks[arm].append(result.pop("times_ns"))
                reference = reference or result
                assert reference == result
        for root, sha in zip(roots, heads, strict=True):
            verify(root, sha)
    return dict(
        **reference,
        seed=seed,
        heads=heads,
        code=code,
        corpus=corpus,
        cpu=cpu,
        platform=platform.platform(),
        python=sys.version,
        sqlite=sqlite3.sqlite_version,
        blocks_ns=blocks,
        score=score(reference["labels"], blocks),
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: assertions are required")
    if sys.argv[1:2] in (["seed"], ["measure"]):
        print(json.dumps(asyncio.run(worker(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])))))
    else:
        print(json.dumps(run()))
