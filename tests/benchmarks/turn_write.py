"""Measure the cost of two empty FTS replacements inside committed atomic turns."""

import asyncio
import json
import logging
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from fractions import Fraction
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic_ns as tick
from unittest.mock import patch

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db, write_transaction
from morgan_brain.memory.store.history import SessionHistoryStore
from morgan_brain.models import Memory, Message, Role

BASE = "9226100f5596468749b3f58f12690eca59c704ae"
TREE = "5748509d27dc91e2bedda633afb2a0568148e0f2"
SEED = 28157
NOW = datetime(2027, 1, 1, tzinfo=UTC)
DELETE = "DELETE FROM fts_memories WHERE memory_id = ?"
PROBE = "SELECT 1 FROM fts_memories WHERE memory_id IN (?, ?) LIMIT 1"


class Observed(sqlite3.Connection):
    def execute(self, sql, parameters=()):
        if sql != DELETE:
            return super().execute(sql, parameters)
        assert self.in_transaction
        start = tick()
        cursor = super().execute(sql, parameters)
        self.deletes.append((parameters[0], tick() - start))
        assert cursor.rowcount == 0
        return cursor


def turn(i):
    user, project = f"owner{i // 4 % 2}", f"project{i % 4}"
    events, entries = [], []
    for j, (role, size, source) in enumerate(
        ((Role.USER, 160, "user_stated"), (Role.ASSISTANT, 640, "agent_inferred"))
    ):
        key = sha256(f"{SEED}/{i}/{j}".encode()).hexdigest()[:32]
        text = f"Check Atlas 東京 café dispatch{key} "
        suffix = "inspect the release notes and confirm the support schedule "
        text += (suffix * 12)[: size - len(text.encode())]
        assert len(text.encode()) == size
        events.append(
            Memory(
                id=key,
                user_id=user,
                project=project,
                content=text,
                source=source,
                origin_kind="ask",
                session_id="chat",
                author_id=user if not j else "assistant",
            )
        )
        msg = Message(id=key, user_id=user, project=project, role=role, content=text)
        entries.append((f"{user}:chat", project, msg))
    return events, entries


def bind(conn, vector):
    def clock():
        return NOW

    module = build_memory_module(
        conn, embedder=FakeEmbedder(16) if vector else None, dim=16, clock=clock
    )
    return MemoryGate(module), SessionHistoryStore(conn, clock=clock)


def diagnostic(conn, ids):
    def steps(sql, args):
        count = 0

        def step():
            nonlocal count
            count += 1
            return 0

        conn.set_progress_handler(step, 1)
        try:
            cur = conn.execute(sql, args)
            assert not cur.fetchall()
            if sql == DELETE:
                assert cur.rowcount == 0
        finally:
            conn.set_progress_handler(None, 0)
        return count

    plans = {
        sql: [list(r) for r in conn.execute("EXPLAIN QUERY PLAN " + sql, args)]
        for sql, args in [(DELETE, ids[:1]), (PROBE, ids)]
    }
    with write_transaction(conn):
        probe = steps(PROBE, ids)
        deletes = [steps(DELETE, [identity]) for identity in ids]
    return {"plans": plans, "delete_steps": deletes, "probe_steps": probe}


async def prepare(path, n, vector):
    fixture = sha256()
    with closing(open_db(str(path))) as conn:
        gate, history = bind(conn, vector)
        for i in range(n // 2 + 18):
            events, entries = turn(i)
            for event in events:
                fixture.update(event.model_dump_json().encode())
            if i < n // 2:
                await gate.store_turn(
                    events,
                    history=history,
                    history_entries=entries,
                    expected_generation=gate.capture_erasure_generation(),
                )
        for table in ("memories", "fts_memories", "session_history"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == n  # noqa: S608
        assert conn.execute("SELECT count(*) FROM memory_entities").fetchone()[0] > 0
        pragmas = {
            k: conn.execute(f"PRAGMA {k}").fetchone()[0]
            for k in (
                "synchronous",
                "journal_mode",
                "wal_autocheckpoint",
                "page_size",
                "page_count",
            )
        }
        assert pragmas["journal_mode"] == "wal"
        assert tuple(conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()) == (0, 0, 0)
    return {
        "events": n,
        "fixture_sha256": fixture.hexdigest(),
        "pragmas": pragmas,
        "bytes": path.stat().st_size,
    }


async def block(path, n, vector, arm):
    if arm == "I":
        with patch.object(sqlite3, "connect", partial(sqlite3.connect, factory=Observed)):
            db = open_db(str(path))
    else:
        db = open_db(str(path))
    durations, deletes = [], []
    with closing(db) as conn:
        gate, history = bind(conn, vector)
        for j in range(18):
            i = n // 2 + j
            events, entries = turn(i)
            ids = [m.id for m in events]
            basis = []
            if j >= 10:
                record = events[0]
                targets = [m.id for t in (i % 8, i % 8 + 8) for m in turn(t)[0]]
                resolved = await gate.evidence(
                    user_id=record.user_id,
                    project=record.project,
                    evidence_ids=targets,
                    effective_at=NOW,
                )
                assert not resolved.missing_ids and len(resolved.records) == 4
                basis = list(resolved.records)
            generation = gate.capture_erasure_generation()
            if arm == "I":
                conn.deletes = []
            if arm == "P":
                with write_transaction(conn):
                    start = tick()
                    row = conn.execute(PROBE, ids).fetchone()
                    elapsed = tick() - start
                    assert row is None
            # Advance the probe clone through exactly the same history between probes.
            if arm != "P":
                start = tick()
            await gate.store_turn(
                events,
                history=history,
                history_entries=entries,
                expected_generation=generation,
                evidence_basis=basis,
            )
            if arm != "P":
                elapsed = tick() - start
            assert not conn.in_transaction
            if arm == "I":
                assert [k for k, _ in conn.deletes] == ids
                deletes.append([dt for _, dt in conn.deletes])
            durations.append(elapsed)
        checks = sha256()
        for sql in (
            "SELECT rowid,* FROM fts_memories ORDER BY rowid DESC LIMIT 36",
            "SELECT * FROM session_history ORDER BY id DESC LIMIT 36",
            "SELECT * FROM memories ORDER BY rowid DESC LIMIT 36",
        ):
            results = list(conn.execute(sql))
            assert len(results) == 36
            checks.update(repr(list(map(tuple, results))).encode())
    return durations[2:], deletes[2:], checks.hexdigest()


def score(blocks):
    assert len(blocks) == 8
    shares, net, overhead = [], [], []
    for sample in blocks:
        assert all(len(sample[k]) == 16 for k in "SIDP")
        assert all(len(pair) == 2 and min(pair) > 0 for pair in sample["D"])
        s, i, p = (median(map(Fraction, sample[k])) for k in "SIP")
        d = median(Fraction(sum(pair)) for pair in sample["D"])
        assert 0 < d < i and min(s, p) > 0
        shares.append(d / i)
        net.append((d - p) / i)
        overhead.append(i / s)
    share, saving, ratio = map(median, (shares, net, overhead))
    return {
        "D/I": float(share),
        "(D-P)/I": float(saving),
        "I/S": float(ratio),
        "valid": ratio <= Fraction(11, 10),
        "opportunity": share >= Fraction(1, 2) and saving >= Fraction(1, 4),
    }


async def cell(root, n, vector):
    seed = root / "seed.db"
    out = await prepare(seed, n, vector)

    def clone():
        return shutil.copyfile(seed, root / "working.db")

    with closing(open_db(str(clone()))) as conn:
        out.update(diagnostic(conn, [event.id for event in turn(n // 2)[0]]))
    assert n % 16 == 0 and n >= 32
    blocks = []
    for r in range(8):
        sample = {}
        for arm in "ISP" if r % 2 else "SIP":
            times, deletes, stamp = await block(clone(), n, vector, arm)
            assert stamp == out.setdefault("written_sha256", stamp)
            sample[arm] = times
            if arm == "I":
                sample["D"] = deletes
        blocks.append(sample)
    return dict(out, blocks=blocks, summary=score(blocks))


def environment():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    assert not git("status", "--porcelain", "--untracked-files=all")
    assert git("rev-parse", "HEAD:morgan_brain") == TREE
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "morgan_brain" and getattr(module, "__file__", None):
            assert Path(module.__file__).resolve().is_relative_to(Path.cwd() / "morgan_brain")
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9) and os.environ["PYTHONHASHSEED"] == "0"
    assert platform.python_version() == "3.12.3" and sqlite3.sqlite_version == "3.45.1"
    return {
        "head": git("rev-parse", "HEAD"),
        "base": BASE,
        "tree": TREE,
        "cpu": cpu,
        "python": sys.version,
        "platform": platform.platform(),
        "sqlite": sqlite3.sqlite_version,
        "sqlite_vec": version("sqlite-vec"),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


async def run():
    configure_logging(logging.WARNING)
    env = environment()
    cases = {}
    primary = []
    for vector in (False, True):
        for n in (32, 512, 4096):
            with TemporaryDirectory() as tmp:
                result = await cell(Path(tmp), n, vector)
            cases[f"{'fake16' if vector else 'none'}_{n}"] = result
            if n == 4096:
                primary.append(result["summary"])
    assert env == environment()
    status = "advance" if all(p["opportunity"] for p in primary) else "stop"
    if not all(p["valid"] for p in primary):
        status = "inconclusive"
    return dict(
        env,
        seed=SEED,
        clock=NOW.isoformat(),
        warmups=2,
        basis_sizes=[0] * 8 + [4] * 8,
        content_bytes=[160, 640],
        units="ns",
        cells=cases,
        decision=status,
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit("Run python -B turn_write.py from a clean baseline checkout")
    print(json.dumps(asyncio.run(run()), separators=(",", ":")))
