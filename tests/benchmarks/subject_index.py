"""Compare two disposable SQLite images. Run from clean main with --dev on CPUs 4 and 9.

For confirmation supply both JSON receipts via --holdout --development dev4.json dev9.json.
All timings are monotonic nanoseconds. No service, installed store or model is used.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import platform
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from time import perf_counter_ns as tick

import sqlite_vec

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, TemporalFact

try:
    import resource
except ImportError:
    resource = None

BASE = "98c49391e0e689aca86d11352760b2f4be01a54f"
DDL = "CREATE INDEX idx_facts_subject_history ON facts(subject)"
SCRIPT = Path(__file__).resolve()
DEV, HOLDOUT = (8231, 2022, 128), (17389, 2024, 256)
OPS = ("selection", "full")
PAIRS = 8


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Panel:
    def __init__(self, seed, year, keys, days=32):
        self.seed, self.keys, self.days = seed, keys, days
        self.start = self.clock = datetime(year, 1, 1, tzinfo=UTC)
        self.scope = {"user_id": f"user-{seed}", "project": f"project-{seed}"}
        self.hot = 3 * keys // 4
        rng = random.Random(seed)  # noqa: S311 - synthetic fixture order
        self.orders = [rng.sample(range(keys), keys) for _ in range(days)]
        self.queries = []
        for k in range(40):
            kind = "selective" if k < 20 else "hot" if k < 36 else "absent"
            i = k if k < 20 else self.hot if k < 36 else keys + k
            boundary = 1 + (7 * (k // 4)) % (days - 1)
            at = self.time(boundary)
            when = (
                at - timedelta(hours=12),
                at,
                at - timedelta(microseconds=1),
                self.time(days) - timedelta(microseconds=1),
            )[k % 4]
            expected = [] if kind == "absent" else [self.id(i, (when - self.start).days)]
            self.queries.append((kind, self.subject(i), when, expected))
        rng.shuffle(self.queries)
        self.broad = [
            (
                "broad",
                None,
                self.time(d),
                [self.id(i, d) for i in self.orders[d] if i < keys // 2 or i == self.hot],
            )
            for d in (days // 2, days - 1)
        ]

    def time(self, day):
        return self.start + timedelta(days=day)

    def subject(self, i):
        return f"東京-é-{self.seed}-{self.hot if self.hot <= i < self.keys else i}"

    def id(self, i, day):
        return f"{self.seed}:{i}:{day}"

    def version(self, i, day):
        scope = self.scope.copy()
        if self.keys // 2 <= i < self.keys and i != self.hot:
            field = "user_id" if i % 2 else "project"
            scope[field] += f"-other-{i}"
        common = {**scope, "source": "tool_observed", "author_id": f"source-{self.seed}"}
        token = self.id(i, day)
        event = Memory(**common, id="e" + token, created_at=self.time(day), content="note " + token)
        fact = TemporalFact(
            **common,
            id=token,
            subject=self.subject(i),
            predicate="state",
            object=token,
            support_event_ids=[event.id],
        )
        return event, fact


@contextmanager
def opened(path, panel, install=False):
    start = tick()
    with closing(open_db(str(path))) as conn:
        gate = MemoryGate(
            build_memory_module(conn, embedder=None, dim=16, clock=lambda: panel.clock)
        )
        if install:
            conn.execute(DDL)
        yield conn, gate, tick() - start


async def write(gate, panel, i, day):
    panel.clock = panel.time(day)
    event, fact = panel.version(i, day)
    start = tick()
    eid = await gate.store(event)
    fid = await gate.upsert_fact(fact, now=panel.clock)
    elapsed = tick() - start
    assert (eid, fid) == (event.id, fact.id)
    return elapsed


async def read(gate, scope, query, full):
    _, subject, at, _ = query
    rows = await gate.current_facts(**scope, subject=subject, effective_at=at)
    evidence = None
    if full and rows:
        fact = rows[0]
        evidence = await gate.evidence(
            **scope, evidence_ids=[fact.id, *fact.support_event_ids], effective_at=at
        )
    return rows, evidence


def checked(panel, query, answer, full):
    kind, subject, at, expected = query
    rows, evidence = answer
    assert [r.id for r in rows] == expected, (kind, at)
    day = (at - panel.start).days
    for f in rows:
        i = int(f.id.split(":")[1])
        assert f.subject == (subject or panel.subject(i))
        replaced = day < (panel.days + 1 if kind == "new" else panel.days - 1)
        assert f.valid_to == (panel.time(day + 1) if replaced else None)
        assert f.superseded_by == (panel.id(i, day + 1) if replaced else None)
        assert f.source == "tool_observed" and f.author_id == f"source-{panel.seed}"
        assert f.user_id == panel.scope["user_id"] and f.project == panel.scope["project"]
        assert f.support_event_ids == ["e" + f.id] and f.support_state == "current"
        assert f.recorded_at == f.valid_from == panel.time(day) and f.object == f.id
    assert bool(evidence) == (full and bool(expected))
    if evidence:
        ids = [expected[0], "e" + expected[0]]
        assert evidence.requested_ids == ids and not evidence.missing_ids
        assert [m.id for m in evidence.records] == ids
        fact, event = evidence.records
        assert fact.support_state == "current" and event.revision_state == "active"
        assert event.recorded_at == event.created_at == panel.time(day)
        assert event.content == "note " + fact.id
        for key in ("recorded_at", "valid_from", "valid_to", "superseded_by", "support_event_ids"):
            assert getattr(fact, key) == getattr(rows[0], key)
        for m in evidence.records:
            assert m.user_id == panel.scope["user_id"] and m.project == panel.scope["project"]
            assert m.source == "tool_observed" and m.author_id == f"source-{panel.seed}"
    payload = [rows, vars(evidence) if evidence else None]
    return digest(json.dumps(payload, default=lambda x: x.model_dump(mode="json")).encode())


def summary(times):
    ordered = sorted(times)
    return {
        "n": len(times),
        "total": sum(times),
        **{f"p{p}": ordered[math.ceil(p * len(times) / 100) - 1] for p in (50, 95, 99)},
    }


async def reads(gate, panel, hashes, rounds=6):
    stats = {}
    for op in (*OPS, "broad"):
        probes = panel.broad if op == "broad" else panel.queries
        full = op == "full"
        times = []
        for iteration in range(rounds):
            replies = []
            for q in probes:
                start = tick()
                answer = await read(gate, panel.scope, q, full)
                elapsed = tick() - start
                if iteration >= 2:
                    times.append((q[0], elapsed))
                replies.append(answer)
            checks = [
                checked(panel, q, response, full)
                for q, response in zip(probes, replies, strict=True)
            ]
            stamp = digest("".join(checks).encode())
            assert hashes.setdefault(op, stamp) == stamp, f"{op} output changed"
        if times:
            stats[op] = summary([t for _, t in times])
            if op != "broad":
                for kind in ("hot", "selective", "absent"):
                    stats[f"{op}_{kind}"] = summary([t for group, t in times if group == kind])
                hot, selective = stats[f"{op}_hot"], stats[f"{op}_selective"]
                stats[op]["hot90_ns_per_query"] = (
                    0.9 * hot["total"] / hot["n"] + 0.1 * selective["total"] / selective["n"]
                )
    return stats


async def diagnostics(conn, gate, panel):
    """Trace a separate gate selection per class, including support resolution in VM counts."""
    profiles = {}
    for query in panel.queries + panel.broad:
        kind = query[0]
        if kind in profiles:
            continue
        steps = 0
        statements = []

        def step():
            nonlocal steps
            steps += 1
            return 0

        conn.set_trace_callback(statements.append)
        conn.set_progress_handler(step, 1)
        try:
            reply = await read(gate, panel.scope, query, False)
        finally:
            conn.set_trace_callback(None)
            conn.set_progress_handler(None, 0)
        checked(panel, query, reply, False)
        (sql,) = [s for s in statements if s.startswith("SELECT * FROM facts WHERE")]
        plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql)]
        profiles[kind] = {"plan": plan, "vm_steps": steps, "at": query[2].isoformat()}
    return profiles


async def verify_writes(gate, panel):
    hashes = []
    for d in (panel.days, panel.days + 1):
        for i in range(panel.keys, panel.keys + 32):
            q = ("new", panel.subject(i), panel.time(d), [panel.id(i, d)])
            hashes.append(checked(panel, q, await read(gate, panel.scope, q, True), True))
    return digest("".join(hashes).encode())


def sidecars(path):
    return sum(f.stat().st_size for f in path.parent.glob(path.name + "-*"))


async def measure(path, panel, install, hashes, plans, version):
    panel.clock = panel.time(panel.days)
    with opened(path, panel, install) as (conn, _, first):
        assert conn.execute("PRAGMA user_version").fetchone()[0] == version
        peak = sidecars(path)
    before = path.stat().st_size
    reopens = []
    for i in range(5):
        with opened(path, panel) as (conn, gate, ns):
            reopens.append(ns)
            if i < 4:
                continue
            stats = await reads(gate, panel, hashes)
            if not plans:
                plans.update(await diagnostics(conn, gate, panel))
            writes = [
                await write(gate, panel, j, d)
                for d in (panel.days, panel.days + 1)
                for j in range(panel.keys, panel.keys + 32)
            ]
            stats["write"] = summary(writes)
            peak = max(peak, sidecars(path))
            stamp = await verify_writes(gate, panel)
            assert hashes.setdefault("written", stamp) == stamp
    after = path.stat().st_size
    with opened(path, panel) as (conn, gate, _):
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == version
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(facts)")}
        assert "idx_facts_one_current" in indexes
        assert ("idx_facts_subject_history" in indexes) == install
        await reads(gate, panel, hashes, rounds=1)
        assert await verify_writes(gate, panel) == stamp
    return {
        "first_open": first,
        "reopens": reopens,
        "before": before,
        "after": after,
        "peak_sidecars": peak,
        "blocks": stats,
    }


async def run(panel, pairs=PAIRS):
    hashes, plans, blocks = {}, {"original": {}, "indexed": {}}, []
    with tempfile.TemporaryDirectory() as tmp:
        seed = Path(tmp) / "seed.db"
        with opened(seed, panel) as (conn, gate, _):
            for d, order in enumerate(panel.orders):
                for i in order:
                    await write(gate, panel, i, d)
            count = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            assert count == panel.keys * panel.days
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            seed_sidecars = sidecars(seed)
        assert sidecars(seed) == 0
        image = digest(seed.read_bytes())
        size = seed.stat().st_size
        disk = size + seed_sidecars
        for k in range(pairs):
            pair = {}
            for arm in reversed(plans) if k % 2 else plans:
                with tempfile.TemporaryDirectory(dir=tmp) as copy:
                    path = Path(copy) / "arm.db"
                    shutil.copyfile(seed, path)
                    assert digest(path.read_bytes()) == image
                    pair[arm] = await measure(
                        path, panel, arm == "indexed", hashes, plans[arm], version
                    )
                    disk = max(disk, size + pair[arm]["after"] + pair[arm]["peak_sidecars"])
                    assert disk <= 100 * 1024**2
            blocks.append(pair)
    return {
        "seed": panel.seed,
        "keys": panel.keys,
        "versions": panel.days,
        "schema_version": version,
        "ddl": DDL,
        "seed_bytes": size,
        "seed_sidecars": seed_sidecars,
        "peak_disk_bytes": disk,
        "input_sha256": image,
        "output_sha256": hashes,
        "plans": plans,
        "pairs": blocks,
        "queries_sha256": digest(json.dumps(panel.queries + panel.broad, default=str).encode()),
    }


def score(result):
    pairs = result["pairs"]
    assert len(pairs) == PAIRS
    cost = {}
    failed = []
    cap = 65536 + 64 * result["keys"] * result["versions"]

    def paired(metric):
        return [(metric(p["original"]), metric(p["indexed"])) for p in pairs]

    def guard(name, value, maximum):
        cost[name] = value
        if value > maximum:
            failed.append(name)

    installed = median(b - a for a, b in paired(lambda r: r["first_open"]))
    guard("added_first_open_ns", installed, 100_000_000)
    reopens = paired(lambda r: median(r["reopens"]))
    guard(
        "added_reopen_ns",
        median(b - a for a, b in reopens),
        max(1_000_000, median(a for a, _ in reopens) / 10),
    )
    for stage in ("before", "after"):
        guard("added_bytes_" + stage, max(b - a for a, b in paired(lambda r, s=stage: r[s])), cap)
    subgroups = [f"{op}_{group}" for op in OPS for group in ("hot", "absent")]
    for name in ("broad", "write", *subgroups, *OPS):
        metric = "p95" if name in OPS else "total"
        times = paired(lambda r, n=name, m=metric: r["blocks"][n][m])
        guard(name + "_" + metric + "_ratio", median(b / a for a, b in times), 1.1)

    outcomes = {}
    for op in OPS:
        times = paired(lambda r, n=op: r["blocks"][n]["total"])
        gains = [(a - b) / a for a, b in times]
        saved = median(a - b for a, b in times) / 160
        rng = random.Random(301)  # noqa: S311 - paired bootstrap
        samples = sorted(median(rng.choices(gains, k=PAIRS)) for _ in range(10000))
        wins = sum(g > 0 for g in gains)
        if median(gains) < 0.2:
            failed.append(op + "_20pct")
        if wins < 7:
            failed.append(op + "_wins")
        if samples[249] <= 0:
            failed.append(op + "_lower_bound")
        if op == "full" and result["seed"] == HOLDOUT[0] and saved < 50000:
            failed.append("full_50us")
        skew = paired(lambda r, n=op: r["blocks"][n]["hot90_ns_per_query"])
        outcomes[op] = {
            "hot90_ratio": median(b / a for a, b in skew),
            "savings": gains,
            "median": median(gains),
            "wins": wins,
            "ci95": [samples[249], samples[9749]],
            "saved_ns_per_query": saved,
            "break_even_reads": math.ceil(max(installed, 0) / saved) if saved > 0 else None,
        }
    return {"cost": cost, "primary": outcomes, "failed": failed, "passed": not failed}


def identity():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    root = Path.cwd()
    assert Path(git("rev-parse", "--show-toplevel")) == root and git("rev-parse", "HEAD") == BASE
    assert not git("status", "--porcelain"), "Use a clean main checkout"
    assert os.environ.get("PYTHONPATH") == str(root) and os.environ.get("PYTHONHASHSEED") == "0"
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "morgan_brain" and getattr(module, "__file__", None):
            assert Path(module.__file__).resolve().is_relative_to(root / "morgan_brain")
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9) and platform.system() == "Linux"
    versions = [platform.python_version(), sqlite3.sqlite_version, sqlite_vec.__version__]
    assert versions == ["3.12.3", "3.45.1", "0.1.9"]
    return {
        "source": BASE,
        "runner_sha256": digest(SCRIPT.read_bytes()),
        "cpu": cpu,
        "versions": versions,
    }


def require_development(paths, current):
    results = [json.loads(path.read_text()) for path in paths]
    assert {r["identity"]["cpu"] for r in results} == {4, 9}
    for result in results:
        assert result["identity"] == {**current, "cpu": result["identity"]["cpu"]}
        assert (result["seed"], result["keys"], result["versions"]) == (DEV[0], DEV[2], 32)
        assert result["decision"] == score(result) and result["decision"]["passed"]
        for field in ("output_sha256", "queries_sha256", "input_sha256"):
            assert result[field] == results[0][field]


def main():
    if not __debug__ or resource is None:
        raise RuntimeError("Require assertions and Linux resource accounting")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--holdout", action="store_true")
    parser.add_argument("--development", nargs=2, type=Path)
    args = parser.parse_args()
    if args.holdout != bool(args.development):
        parser.error("Only --holdout requires --development dev4.json dev9.json")
    who = identity()
    if args.holdout:
        require_development(args.development, who)
    configure_logging(logging.WARNING)
    start = tick()
    result = asyncio.run(run(Panel(*(DEV if args.dev else HOLDOUT))))
    result["identity"] = who
    result["decision"] = score(result)
    result["elapsed_ns"] = tick() - start
    result["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert result["elapsed_ns"] <= 300_000_000_000 and result["peak_kib"] <= 256 * 1024
    assert who == identity()
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
