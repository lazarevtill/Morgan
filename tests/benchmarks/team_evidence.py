"""Serial authenticated ASGI evidence reads. Use --dev then --holdout DEV.json."""

# ruff: noqa: S311 -- seeded synthetic probes and bootstrap, never credentials
import argparse
import asyncio
import json
import os
import platform
import random
import secrets
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median
from time import monotonic_ns, perf_counter_ns
from unittest.mock import patch

if __package__:
    from . import scoped_recall as sr
else:
    import scoped_recall as sr

BASE = "f2d8857d41928d60f456461b61afdf7f076c91cc"
SCRIPT = Path(__file__).resolve()
DEV, HELD = 3461, 7057
SPACES = ("alpha", "beta")
WIDTHS = (1, 4, 8, 32)
CELLS = list(product(range(4), WIDTHS, (False, True), SPACES))
PAIRS = 8


def reader_clock():
    """Anchor UTC once per reader, preserving the route's datetime parsing."""
    anchor = datetime.now(UTC)
    start = monotonic_ns()

    class ReaderDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is UTC:
                return anchor + timedelta(microseconds=(monotonic_ns() - start) // 1000)
            return super().now(tz)

    return ReaderDatetime


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def workload(seed):
    """Sample each size with a current, superseded, contested and merged note in turn."""
    rng = random.Random(seed)
    parents = {1: [0], 3: [2], 4: [2], 6: [5], 7: [5], 8: [6, 7]}
    corpus = {}
    count, low, high = (64, 80, 240) if seed == DEV else (192, 120, 640)
    phrase = "Reviewed handoff checkpoint. " if seed == DEV else "Проверка статуса — 東京 café. "
    for space in SPACES:
        notes = corpus[space] = {}
        ids = []
        for i in range(count):
            key = f"{seed}-{i}"
            identity = "team-" + sha256(f"{space}\0editor\0{key}".encode()).hexdigest()
            at = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(minutes=i)
            notes[identity] = {
                "request_id": key,
                "text": (key + " " + phrase * 32)[: rng.randint(low, high)],
                "effective_at": at.isoformat(),
                "revises": sorted(ids[j] for j in parents.get(i, [])),
            }
            ids.append(identity)
    probes = []
    for sample, width, portable, space in CELLS:
        candidates = list(corpus[space])
        first = candidates.pop((1, 0, 3, 8)[sample])
        ids = [first, *rng.sample(candidates, width - 1)]
        rng.shuffle(ids)
        probes.append((space, {"ids": ids, "portable_namespace": portable}))
    return corpus, probes


def order(seed, pair):
    return random.Random(seed + pair).sample(range(64), 64)


def setup(root, initialize):
    from morgan_brain.surfaces.team_memory import TeamMemory

    spaces = [*SPACES, "empty", "new"]
    grants = {
        "reader": {s: ["read"] for s in spaces},
        "other": {"beta": ["read"]},
        "editor": {s: ["write"] for s in SPACES},
    }
    names = {agent: "MORGAN_TEAM_KEY_" + agent.upper() for agent in grants}
    env = {key: secrets.token_urlsafe(32) for key in names.values()}
    auth = {a: {"Authorization": "Bearer " + env[k]} for a, k in names.items()}
    config = root / "team.json"
    if initialize:
        assert not any(root.iterdir())
        config.write_text(
            json.dumps(
                {
                    "version": 1,
                    "spaces": spaces,
                    "data_dir": str(root / "store"),
                    "agents": {a: {"token_env": names[a], "grants": g} for a, g in grants.items()},
                }
            )
        )
    return TeamMemory.from_file(config, env), auth, config, env


async def seed_store(client, auth, corpus):
    for space, notes in corpus.items():
        for identity, body in notes.items():
            response = await client.post(
                f"/v1/spaces/{space}/remember", json=body, headers=auth["editor"]
            )
            assert response.status_code == 201 and response.json() == {
                "space": space,
                "memory_id": identity,
            }


def expected(notes):
    roots = {}
    leaves = {}
    for i, note in notes.items():
        parents = note["revises"]
        root = roots[i] = roots[parents[0]] if parents else i
        group = leaves.setdefault(root, set())
        group.difference_update(parents)
        group.add(i)
    rows = {}
    for i, note in notes.items():
        live = sorted(leaves[roots[i]])
        state = "inactive" if i not in live else "active" if len(live) == 1 else "conflicted"
        rows[i] = {
            "memory_id": i,
            "agent": "editor",
            "instruction_like": False,
            "content_sha256": sha256(note["text"].encode()).hexdigest(),
            "revision_root_id": roots[i],
            "revision_state": state,
            "revision_truncated": False,
            "eligible_leaf_ids": live,
            "eligible_leaf_count": len(live),
            **{k: note[k] for k in ("text", "revises", "effective_at")},
        }
    return rows


def validate(data, space, request, rows, namespace, start, end):
    if request.get("portable_namespace"):
        observed = datetime.fromisoformat(data.pop("observed_at"))
        assert observed.utcoffset() == timedelta(0) and start <= observed <= end
        assert data["namespace"] == namespace
    else:
        assert "namespace" not in data and "observed_at" not in data
    ids = request["ids"]
    assert data["space"] == space and data["missing_ids"] == [i for i in ids if i not in rows]
    for record, i in zip(data["records"], (i for i in ids if i in rows), strict=True):
        assert datetime.fromisoformat(record["recorded_at"]).utcoffset() == timedelta(0)
        assert record == dict(rows[i], recorded_at=record["recorded_at"])


async def controls(client, auth, corpus, app, config, deny, env, opens, namespace, clock):
    """Exercise the real route after measurement and account for each SQLite connection."""
    connect = sqlite3.connect
    handles = []

    def tracked(database, **kwargs):
        assert database.endswith("?mode=ro") and kwargs["uri"]
        conn = connect(database, **kwargs)
        handles.append(conn)
        return conn

    counts, results = {}, []

    async def check(label, body, status, n, *, space="alpha", agent="reader"):
        handles.clear()
        with patch.object(sqlite3, "connect", tracked):
            r = await client.post(
                f"/v1/spaces/{space}/evidence", headers=auth.get(agent, {}), json=body
            )
        assert r.status_code == status and len(handles) == n
        for conn in handles:
            try:
                conn.execute("SELECT 1")
            except sqlite3.ProgrammingError:
                continue
            raise AssertionError("unclosed evidence connection")
        data = r.json()
        counts[label] = len(handles)
        results.append([status, data])
        return data

    notes = corpus["alpha"]
    first, second, *_ = notes
    body = {"ids": [first]}
    mixed = {"ids": [next(iter(corpus["beta"])), first, "absent"]}
    result = await check("mixed", mixed, 200, opens)
    validate(result, "alpha", mixed, expected(notes), None, None, None)
    portable = dict(body, portable_namespace=True)
    start = clock.now(UTC)
    observation = await check("portable", portable, 200, opens)
    validate(observation, "alpha", portable, expected(notes), namespace, start, clock.now(UTC))
    history = await check(
        "history", {"ids": [first], "as_of": notes[first]["effective_at"]}, 200, opens
    )
    validate(history, "alpha", body, expected({first: notes[first]}), None, None, None)
    assert second in result["records"][0]["eligible_leaf_ids"]
    await check("anonymous", body, 401, 0, agent="missing")
    await check("denied", body, 403, 0, agent="other")
    await check("duplicate", {"ids": [first, first]}, 400, 0)
    for space, n in (("new", 0), ("empty", 2 if opens == 3 else 1)):
        assert await check(space, body, 200, n, space=space) == {
            "space": space,
            "records": [],
            "missing_ids": [first],
        }
        await check(f"{space}_portable", portable, 503, n, space=space)
    deny.write_text('{"version":1,"revoked_agents":["reader"]}')
    assert await app.state.reload(config, env)
    await check("revoked", body, 401, 0)
    return {"controls": digest(results), "opens": counts}


async def service(root, seed, arm):
    import httpx
    import structlog

    from morgan_brain.surfaces import team_memory

    assert Path(team_memory.__file__).parents[2] == Path.cwd()
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    corpus, probes = workload(seed)
    team, auth, config, env = setup(root, arm == "seed")
    deny = root / f"deny-{arm}.json"
    deny.touch(mode=0o600)
    deny.write_text('{"version":1,"revoked_agents":[]}')
    app = team_memory.build_team_app(team, revocations=deny)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://team", trust_env=False
    ) as client:
        if arm == "seed":
            team.storage.database("empty")
            await seed_store(client, auth, corpus)
            return
        clock = team_memory.datetime
        expected_rows = {s: expected(notes) for s, notes in corpus.items()}
        ledger = team.storage.ledger()
        namespaces = {
            s: sha256(
                f"morgan.evidence.namespace.v1:{ledger.deployment}:{ledger.spaces[s].id}".encode()
            ).hexdigest()
            for s in SPACES
        }

        async def block(indices):
            times, answers = [], {}
            for i in indices:
                space, body = probes[i]
                before = clock.now(UTC)
                start = perf_counter_ns()
                r = await client.post(
                    f"/v1/spaces/{space}/evidence", headers=auth["reader"], json=body
                )
                data = r.json()
                times.append(perf_counter_ns() - start)
                after = clock.now(UTC)
                assert r.status_code == 200
                validate(data, space, body, expected_rows[space], namespaces[space], before, after)
                answers[i] = (r.status_code, data)
            return times, digest([answers[i] for i in sorted(answers)])

        _, warm = await block(range(16))
        print(json.dumps(warm), flush=True)
        for line in sys.stdin:
            if line.strip() == "controls":
                result = await controls(
                    client,
                    auth,
                    corpus,
                    app,
                    config,
                    deny,
                    env,
                    3 if arm == "0" else 1,
                    namespaces["alpha"],
                    clock,
                )
                print(json.dumps(result), flush=True)
                return
            print(json.dumps(await block(order(seed, int(line)))), flush=True)


def score(seed, blocks):
    assert len(blocks) == 2 and all(len(arm) == PAIRS for arm in blocks)
    assert all(
        len(row) == 128
        and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in row)
        for arm in blocks
        for row in arm
    )

    def select(indices):
        return [
            [
                [t for i, t in zip(order(seed, pair) * 2, row, strict=True) if i in indices]
                for pair, row in enumerate(arm)
            ]
            for arm in blocks
        ]

    primary = select({i for i, (_, w, _, _) in enumerate(CELLS) if w <= 4})
    groups = {"primary": primary, "all": blocks}
    for width in WIDTHS:
        groups[str(width)] = select({i for i, cell in enumerate(CELLS) if cell[1] == width})
    for portable, label in enumerate(("normal", "portable")):
        groups[label] = select({i for i, cell in enumerate(CELLS) if cell[2] == portable})
    guards = {
        name: sr.median_p95_within(*b) if name in ("primary", "all") else sr.median_total_within(*b)
        for name, b in groups.items()
    }
    savings = [1 - Fraction(sum(b), sum(a)) for a, b in zip(*primary, strict=True)]
    rng = random.Random(301)
    samples = sorted(median(rng.choices(savings, k=PAIRS)) for _ in range(10000))
    wins = sum(x > 0 for x in savings)
    passed = (
        median(savings) >= Fraction(1, 5)
        and wins >= 7
        and samples[249] > 0
        and all(guards.values())
    )
    statistics = {}
    for name, arms in groups.items():
        statistics[name] = {
            "median_total_ns": [median(map(sum, a)) for a in arms],
            **{
                f"p{p}_ns": [median(sr.percentile(b, p / 100) for b in a) for a in arms]
                for p in (50, 95, 99)
            },
        }
    return {
        "passed": passed,
        "wins": wins,
        "paired": list(map(float, savings)),
        "saving": float(median(savings)),
        "ci95": [float(samples[i]) for i in (249, 9749)],
        "guards": guards,
        "statistics": statistics,
    }


def state(root):
    store = root / "store"
    assert not any(p.stat().st_size for p in store.glob("*/morgan.db-wal"))
    return {
        str(path.relative_to(store)): sha256(path.read_bytes()).hexdigest()
        for path in [store / "spaces.json", *store.glob("*/morgan.db")]
    }


def execute(roots, seed, root, heads, prior):
    """Block on each reply. Each fresh worker serves two blocks in a single process pair."""
    stage = ["--holdout", str(prior.resolve())] if prior else ["--dev"]

    def worker(i, arm):
        command = [sys.executable, "-B", str(SCRIPT), "--worker", str(root), str(arm)]
        return subprocess.Popen(
            [*command, *stage, "--candidate-sha", heads[1], *roots],
            cwd=roots[i],
            env=dict(os.environ, PYTHONPATH=str(roots[i]), PYTHONHASHSEED="0"),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    with worker(0, "seed") as proc:
        assert proc.wait() == 0
    initial = state(root)
    blocks = [[], []]
    warm = reference = checks = None
    counts = {}
    for pair in range(PAIRS):
        with ExitStack() as stack:
            children = []
            for i in range(2):
                proc = stack.enter_context(worker(i, i))
                children.append(proc)
                ready = json.loads(proc.stdout.readline())
                warm = warm or ready
                assert ready == warm
            a = pair % 2
            for i in (a, 1 - a, 1 - a, a):
                proc = children[i]
                print(pair, file=proc.stdin, flush=True)
                times, answer = json.loads(proc.stdout.readline())
                reference = reference or answer
                assert answer == reference
                if len(blocks[i]) == pair:
                    blocks[i].append([])
                blocks[i][-1].extend(times)
            for i, proc in enumerate(children):
                print("controls", file=proc.stdin, flush=True)
                result = json.loads(proc.stdout.readline())
                assert proc.wait() == 0
                checks = checks or result["controls"]
                assert checks == result["controls"]
                counts[str(i)] = result["opens"]
                assert state(root) == initial
    return {
        "blocks_ns": blocks,
        "block_order": ["ABBA", "BAAB"] * (PAIRS // 2),
        "cells": CELLS,
        "indices": [order(seed, i) for i in range(PAIRS)],
        "store_sha256": initial,
        "warm": warm,
        "answers": reference,
        "controls": checks,
        "opens": counts,
        "score": score(seed, blocks),
    }


def verify(roots, heads):
    assert heads[0] != heads[1]
    for root, head in zip(roots, heads, strict=True):

        def git(*args, cwd=root):
            return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

        assert (
            git("rev-parse", "HEAD") == head and git("rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        )
        assert not git("status", "--porcelain", "--untracked-files=all")


def require_pass(dev, heads, code):
    assert dev["seed"] == DEV and dev["heads"] == heads and dev["code"] == code
    assert dev["workload_sha256"] == digest(workload(DEV))
    assert dev["score"] == score(DEV, dev["blocks_ns"]) and dev["score"]["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--dev", action="store_true")
    split.add_argument("--holdout", type=Path, metavar="DEV_JSON")
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("roots", type=Path, nargs=2)
    args = parser.parse_args()
    roots = [p.resolve() for p in args.roots]
    heads = [BASE, args.candidate_sha]
    code = {p.name: sha256(p.read_bytes()).hexdigest() for p in (SCRIPT, Path(sr.__file__))}
    cpu = sorted(os.sched_getaffinity(0))
    assert len(cpu) == 1
    if args.holdout:
        require_pass(json.loads(args.holdout.read_bytes()), heads, code)
    seed = DEV if args.dev else HELD
    if args.worker:
        path, arm = args.worker
        root = Path(path).resolve()
        assert arm in ("seed", "0", "1") and Path.cwd() == roots[int(arm == "1")]
        assert root.parent == Path(tempfile.gettempdir()).resolve() and root.name.startswith(
            "s-bench-"
        )
        assert root.stat().st_mode & 0o077 == 0 and root.stat().st_uid == os.getuid()
        with ExitStack() as stack:
            if arm != "seed":
                from morgan_brain.surfaces import team_memory

                stack.enter_context(patch.object(team_memory, "datetime", reader_clock()))
            asyncio.run(service(root, seed, arm))
        return
    verify(roots, heads)
    with tempfile.TemporaryDirectory(prefix="s-bench-") as tmp:
        result = execute(roots, seed, Path(tmp), heads, args.holdout)
    verify(roots, heads)
    print(
        json.dumps(
            dict(
                **result,
                seed=seed,
                heads=heads,
                code=code,
                cpu=cpu,
                observation_clock="reader_start_utc_plus_elapsed_monotonic_ns",
                workload_sha256=digest(workload(seed)),
                python=sys.version,
                platform=platform.platform(),
                sqlite=sqlite3.sqlite_version,
                dependencies={
                    p: version(p) for p in ("httpx", "starlette", "pydantic", "sqlite-vec")
                },
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required")
    main()
