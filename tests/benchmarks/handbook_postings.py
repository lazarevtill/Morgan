"""Authenticated handbook recall on three clean checkouts. See the postings protocol."""

# ruff: noqa: S311 -- reproducible fixtures, schedules and bootstrap only
import argparse
import asyncio
import gc
import itertools
import json
import os
import platform
import random
import secrets
import sqlite3
import subprocess
import sys
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest.mock import AsyncMock, Mock, patch

if __package__:
    from . import handbook_requests as helper
else:
    import handbook_requests as helper

BASE = "f2d8857d41928d60f456461b61afdf7f076c91cc"
SCRIPT = Path(__file__).resolve()
DEV, HELD = 3709, 8101
ARMS = "ABC"
SPACES = ("big", "small")
CLASSES = ("sparse", "common", "unseen", "bare", "mixed", "unicode", "tie", "long")
STAGES = ("startup", "warm", "reload")
digest = helper.digest


def schedule(seed):
    rng = random.Random(seed)
    rounds = ["".join(p) for p in itertools.permutations(ARMS)] * 2
    rng.shuffle(rounds)
    return [[arms, rng.sample(range(64), 64)] for arms in rounds]


def generate(seed, space):
    """Each tie class has a fixed document length. Small-space detail tokens occur once."""
    assert seed in (DEV, HELD) and space in SPACES
    small = space == "small"
    rng = random.Random(seed + small)
    n = 128 if small else 2048 if seed == DEV else 3072
    if seed == DEV:
        prefix, detail = "OPS", "mesh"
        common = ["review", "handoff", "outage", "restore", "launch", "alert", "record", "verify"]
        facets = ["rack", "zone", "team", "pool", "desk"]
        words = ["Straße", "café", "карта", "Αθήνα", "東京", "página", "İzmir", "škola"]
    else:
        prefix, detail = "TKT", "node"
        common = ["triage", "rollout", "audit", "incident", "publish", "confirm", "queue", "resume"]
        facets = ["unit", "lane", "port", "host", "site"]
        words = ["Floß", "crème", "осень", "στόχος", "大阪", "avión", "Łódź", "équipe"]
    prefix += space[0].upper()

    def sparse(i):
        periods = (11, 13, 17, 19, 23) if small else (113, 127, 131, 137, 139)
        return [f"{word}{i % k}" for word, k in zip(facets, periods, strict=True)]

    files = {}
    terms = set()
    for i in range(n):
        slot = i % 8
        length = 21 + 5 * slot
        values = range(i * 64, i * 64 + length) if small else rng.sample(range(2048), length)
        extra = [f"{detail}{v:05}" for v in values]
        terms.update(extra)
        body = " ".join([*common, *sparse(i), words[slot], f"{detail}tie{slot}", *extra])
        piece = f"## {prefix}-{10000 + i}\n{body}"
        assert 220 <= len(piece) <= 800 and len(piece.encode()) <= 1600
        name = f"{space}{i // 32:03}.md"
        files[name] = files.get(name, "") + piece + "\n"
    assert all(len(text.encode()) <= 65536 for text in files.values())
    probes = []
    pool = sorted(terms)
    suffixes = random.Random(f"{seed}:{space}:suffixes")
    for slot in range(8):
        i = rng.randrange(n // 8) * 8 + slot
        key = f"{prefix}-{10000 + i}"
        tags = sparse(i)
        size = 30 + slot * 4
        # Keep the original draws for all other probes, including the dense slots.
        extra = rng.sample(pool, size - len(tags) - slot - 1)
        if slot % 2:
            long = [*common[: slot + 1], *tags, *extra]
        else:
            numbers = suffixes.sample(range(10000, 10000 + n), size - len(tags))
            long = [*tags, *map(str, numbers)]
        assert len(set(long)) == size
        probes += [
            " ".join(tags[: 3 + slot % 3]),
            common[slot],
            f"absent{detail}{slot}",
            key if slot < 4 else f"{prefix}-{90000 + i}",
            f"{key.lower()} {tags[0]} {tags[1]}",
            f"{words[slot].upper()} {words[slot]} {tags[0]}",
            f"{detail}tie{slot}",
            " ".join(long),
        ]
    assert len(set(probes)) == 64
    return files, probes


def snapshot(repo, seed):
    """Create the immutable inputs in the driver, outside worker startup and RSS."""
    repo.mkdir()
    helper.git(repo, "init", "-q", "--template=", "--object-format=sha1")
    files, probes, hashes = {}, {}, {}
    for space in SPACES:
        contents, probes[space] = generate(seed, space)
        files[space] = list(contents)
        for path, text in contents.items():
            (repo / path).write_bytes(text.encode())
        hashes[space] = digest(contents)
    helper.git(repo, "add", ".")
    helper.git(repo, "commit", "-qm", "Synthetic handbook postings")
    return {
        "commit": helper.git(repo, "rev-parse", "HEAD"),
        "files": files,
        "corpus_sha256": hashes,
        "queries_sha256": digest(probes),
        "schedule": schedule(seed),
    }, probes


def peak():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def verify_chunks(index, space, manifest):
    """Reconstruct the Git files in order using every citation, including unreturned rows."""
    names = manifest["files"][space]
    assert len(index.chunks) == 32 * len(names)
    contents = {}
    for i, c in enumerate(index.chunks):
        assert c.commit == manifest["commit"] and c.source == space and c.path == names[i // 32]
        assert c.first_line == 1 + 2 * (i % 32) and c.last_line == c.first_line + 1
        assert c.text.startswith(f"## {c.heading}\n")
        contents[c.path] = contents.get(c.path, "") + c.text + "\n"
    assert digest(contents) == manifest["corpus_sha256"][space]


def parity(index, space, probes, answers):
    """Verify the actual route output and hash all ranks, including ties below cutoff."""
    ranks, counts = sha256(), sha256()
    volume = []
    for i, (query, reply) in enumerate(zip(probes, answers, strict=True)):
        group = CLASSES[i % 8]
        order, exact = index._lexical.rank(query)
        assert len(exact) == len(index.chunks) and len(order) == len(set(order))
        ranks.update(json.dumps(order).encode())
        counts.update(json.dumps(exact).encode())
        target = group == "mixed" or (group == "bare" and i // 8 < 4)
        assert sum(exact) == int(target)
        if group == "unseen":
            assert not order
        if group == "tie":
            assert order == list(range(i // 8, len(index.chunks), 8))
        if group == "common" or (group == "long" and (i // 8) % 2):
            assert len(order) == len(index.chunks)
        elif group == "long" and space == "big":
            assert 0 < len(order) < len(index.chunks) // 4
        # With no semantic scores or decisions, only exact matches can move up.
        selected = sorted(order, key=lambda j: -exact[j])
        if group == "bare":
            selected = [j for j in selected if exact[j]]
        hits = [index.chunks[j].payload() for j in selected[:8]]
        if target:
            assert hits[0]["heading"] == query.split()[0].upper()
        assert json.loads(reply) == {
            "space": space,
            "memories": [],
            "handbook": {"mode": "lexical_only", "matches": hits},
        }
        volume.append([len(order), len(hits)])
    return {
        "ranks": ranks.hexdigest(),
        "identifiers": counts.hexdigest(),
        "responses": digest([digest(reply) for reply in answers]),
        "ranked_returned": volume,
        "class_totals": {
            group: [sum(v) for v in zip(*volume[j::8], strict=True)]
            for j, group in enumerate(CLASSES)
        },
    }


async def requests(root, source, manifest, probes, indices):
    import httpx
    import structlog

    from morgan_brain import team_handbook
    from morgan_brain.surfaces import team_memory, team_models

    assert all(Path(m.__file__).is_relative_to(Path.cwd()) for m in (team_memory, team_handbook))
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    path, deny = root / "team.json", root / "deny.json"
    names = {s: "MORGAN_TEAM_KEY_" + s.upper() for s in SPACES}
    keys = {name: secrets.token_urlsafe(32) for name in names.values()}
    config = {
        "version": 1,
        "data_dir": str(root / "store"),
        "spaces": list(names),
        "agents": {s: {"token_env": key, "grants": {s: ["read"]}} for s, key in names.items()},
        "handbooks": {
            s: [
                {
                    "name": s,
                    "checkout": source,
                    "commit": manifest["commit"],
                    "files": manifest["files"][s],
                }
            ]
            for s in SPACES
        },
        "handbook_embedding": {"endpoint": "http://127.0.0.1:1/v1", "model": "offline"},
    }
    path.write_text(json.dumps(config))
    deny.touch(mode=0o600)
    deny.write_text('{"version":1,"revoked_agents":[]}')
    offline = Mock(embed_batch=AsyncMock(side_effect=TimeoutError))
    costs, replies, attempts = {}, {}, {}
    with patch.object(team_models, "_handbook_embedder", return_value=offline):
        start = monotonic_ns()
        service = team_memory.TeamMemory.from_file(path, keys)
        app = team_memory.build_team_app(service, revocations=deny)
        costs["startup"] = monotonic_ns() - start
        rss = {"startup": peak()}
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://team", trust_env=False
        ) as client:

            async def post(space, query, agent=None):
                return await client.post(
                    f"/v1/spaces/{space}/recall",
                    json={"query": query, "limit": 8},
                    headers={"Authorization": f"Bearer {keys[names[agent or space]]}"},
                )

            for attempt, space in enumerate(SPACES, 1):
                warm = []
                for query in probes[space][:8]:
                    response = await post(space, query)
                    if not warm and attempt == 1:
                        costs["cold"] = monotonic_ns() - start
                    assert response.status_code == 200
                    warm.append(response.content)
                attempts[space] = [offline.embed_batch.await_count]
                assert attempts[space][0] == attempt
                times, answers = [0] * 64, [b""] * 64
                for i in indices:
                    tick = monotonic_ns()
                    response = await post(space, probes[space][i])
                    times[i] = monotonic_ns() - tick
                    assert response.status_code == 200
                    answers[i] = response.content
                attempts[space].append(offline.embed_batch.await_count)
                assert warm == answers[:8] and attempts[space][1] == attempt
                costs[space] = times
                replies[space] = answers
                del answers, warm
            rss["warm"] = peak()
            first = probes["big"][0]
            denied = await post("big", first, "small")
            assert denied.status_code == 403 and denied.json() == {"error": "space_access_denied"}
            deny.write_text('{"version":1,"revoked_agents":["big"]}')
            assert await app.state.reload(path, keys)
            rss["reload"] = peak()
            revoked = await post("big", first)
            assert revoked.status_code == 401 and revoked.json() == {
                "error": "authentication_required"
            }
            assert len(offline.mock_calls) == offline.embed_batch.await_count == 2
    # Keep verification allocations outside all three service memory observations.
    client = None
    del app, transport
    gc.collect()
    checks = {"cumulative_embed_attempts_before_after": attempts}
    for space, index in service.handbooks.items():
        verify_chunks(index, space, manifest)
        checks[space] = parity(index, space, probes[space], replies.pop(space))
    assert not replies
    return service.handbooks["big"].chunks, costs, rss, checks


def worker(source, manifest, probes, indices):
    from morgan_brain.team_handbook import _LexicalIndex

    assert os.environ["PYTHONHASHSEED"] == "0" and digest(probes) == manifest["queries_sha256"]
    with TemporaryDirectory() as tmp:
        chunks, costs, rss, checks = asyncio.run(
            requests(Path(tmp), source, manifest, probes, indices)
        )
    gc.collect()
    start = monotonic_ns()
    index = _LexicalIndex(chunks)
    rank = index.rank(probes["big"][0])
    costs["one_shot"] = monotonic_ns() - start
    rss["final"] = peak()
    checks["one_shot"] = digest(rank)
    return {"times_ns": costs, "rss_kib": rss, "checks": checks}


def metrics(row):
    ns, rss = row["times_ns"], row["rss_kib"]
    values = {k: ns[k] for k in ("startup", "cold", "one_shot")}
    assert all(type(n) is int and n > 0 for n in values.values()) and ns["cold"] >= ns["startup"]
    for space in SPACES:
        times = ns[space]
        assert len(times) == 64 and all(type(t) is int and t > 0 for t in times)
        values[space] = sum(times)
        for p in (50, 95, 99):
            values[f"{space}_p{p}"] = sorted(times)[(64 * p - 1) // 100]
    for j, group in enumerate(CLASSES):
        values[group] = sum(ns["big"][j::8])
    values["without_long_unseen"] = values["big"] - values["long"] - values["unseen"]
    peaks = [rss[k] for k in (*STAGES, "final")]
    assert all(type(n) is int and n > 0 for n in peaks) and peaks == sorted(peaks)
    return values


def compare(base, candidate, required):
    savings = [1 - Fraction(b, a) for a, b in zip(base, candidate, strict=True)]
    wins = sum(s > 0 for s in savings)
    rng = random.Random(301)
    samples = sorted(median(rng.choices(savings, k=12)) for _ in range(10000))
    passed = median(savings) >= Fraction(required, 100) and wins >= 10 and samples[249] > 0
    return {
        "passed": passed,
        "wins": wins,
        "saving": float(median(savings)),
        "paired": list(map(float, savings)),
        "ci95": [float(samples[i]) for i in (249, 9749)],
    }


def score(rounds, locked=None):
    """Compare medians exactly. Lock confirmation to the arm chosen on development."""
    assert len(rounds) == 12 and all(set(r) == set(ARMS) for r in rounds)
    assert locked in (None, "B", "C")
    rows = {a: [metrics(r[a]) for r in rounds] for a in ARMS}
    times = {
        a: {k: median(Fraction(row[k]) for row in arm) for k in arm[0]} for a, arm in rows.items()
    }
    memory = {
        a: {k: median(Fraction(r[a]["rss_kib"][k]) for r in rounds) for k in STAGES} for a in ARMS
    }
    primary = {a: [r["big"] for r in arm] for a, arm in rows.items()}
    comparisons = {
        b + "_vs_" + a: compare(primary[a], primary[b], minimum)
        for a, b, minimum in (("A", "B", 20), ("A", "C", 20), ("B", "C", 10))
    }
    cap = max(row[a]["rss_kib"]["final"] for row in rounds for a in ARMS) <= 192 * 1024
    guards, eligible = {}, []
    for arm in "BC":
        guards[arm] = {
            k: 10 * times[arm][k] <= 11 * times["A"][k]
            for k in ("startup", "cold", "one_shot", "big_p95", "small", "common", "unseen")
        }
        for k in STAGES:
            a, b = memory["A"][k], memory[arm][k]
            guards[arm]["rss_" + k] = 10 * b <= 11 * a and b - a <= 8192
        if (
            cap
            and all(guards[arm].values())
            and comparisons[arm + "_vs_A"]["passed"]
            and (arm == "B" or comparisons["C_vs_B"]["passed"])
        ):
            eligible.append(arm)
    selected = locked or (eligible[-1] if eligible else None)
    return {
        "selected": selected,
        "passed": selected in eligible,
        "eligible": eligible,
        "comparisons": comparisons,
        "guards": guards,
        "rss_cap": cap,
        "median_ns": {a: {k: float(v) for k, v in row.items()} for a, row in times.items()},
        "median_kib": {a: {k: float(v) for k, v in row.items()} for a, row in memory.items()},
    }


def require_pass(prior, identity, manifest):
    """Refuse a changed workload, source, or development decision before making holdout data."""
    assert prior["receipt_sha256"] == digest(
        {k: v for k, v in prior.items() if k != "receipt_sha256"}
    )
    assert prior["seed"] == DEV and prior["identity"] == identity and prior["manifest"] == manifest
    result = score(prior["rounds"])
    assert result == prior["score"] and result["passed"]
    return result["selected"]


def verify(roots, heads):
    assert len(set(heads.values())) == 3
    for arm, root in roots.items():
        assert helper.git(root, "rev-parse", "HEAD") == heads[arm]
        assert helper.git(root, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        assert not helper.git(root, "status", "--porcelain", "--untracked-files=all")


def collect(roots, repo, manifest, probes):
    reference = None
    results = []
    for arms, indices in manifest["schedule"]:
        triplet = {}
        data = json.dumps([str(repo), manifest, probes, indices])
        for arm in arms:
            root = roots[arm]
            raw = subprocess.check_output(
                [sys.executable, "-B", str(SCRIPT), "--worker"],
                cwd=root,
                input=data,
                text=True,
                env=dict(
                    os.environ,
                    PYTHONPATH=str(root),
                    PYTHONHASHSEED="0",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    PYTHONNOUSERSITE="1",
                ),
            )
            row = json.loads(raw)
            checks = row.pop("checks")
            reference = reference or checks
            assert checks == reference, "Ordering, exact counts, hit volume or responses changed"
            triplet[arm] = row
        results.append(triplet)
    return results, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--dev", action="store_true")
    split.add_argument("--holdout", type=Path, metavar="PASSED_DEV_JSON")
    parser.add_argument("--heads", nargs=2, required=True, metavar=("B_SHA", "C_SHA"))
    parser.add_argument(
        "roots", type=Path, nargs=3, metavar="ROOT", help="three detached checkouts in A B C order"
    )
    args = parser.parse_args()
    assert len(os.sched_getaffinity(0)) == 1
    roots = dict(zip(ARMS, (r.resolve() for r in args.roots), strict=True))
    heads = dict(zip(ARMS, [BASE, *args.heads], strict=True))
    verify(roots, heads)
    identity = {
        "heads": heads,
        "sha256": {p.name: digest(p.read_bytes()) for p in (SCRIPT, Path(helper.__file__))},
    }
    seed = DEV if args.dev else HELD
    locked = None
    with TemporaryDirectory() as tmp:
        if args.holdout:
            previous, _ = snapshot(Path(tmp) / "development", DEV)
            locked = require_pass(json.loads(args.holdout.read_bytes()), identity, previous)
        repo = Path(tmp).resolve() / "snapshot"
        manifest, probes = snapshot(repo, seed)
        rounds, checks = collect(roots, repo, manifest, probes)
        assert helper.git(repo, "rev-parse", "HEAD") == manifest["commit"]
        assert not helper.git(repo, "status", "--porcelain")
    verify(roots, heads)
    report = {
        "identity": identity,
        "seed": seed,
        "manifest": manifest,
        "parity": checks,
        "rounds": rounds,
        "score": score(rounds, locked),
        "cpu": sorted(os.sched_getaffinity(0)),
        "platform": platform.platform(),
        "python": sys.version,
        "sqlite": sqlite3.sqlite_version,
        "git": helper.git(Path.cwd(), "--version"),
        "dependencies": {
            p: version(p) for p in ("httpx", "starlette", "pydantic", "sqlite-vec", "structlog")
        },
        "query_classes": CLASSES,
    }
    report["receipt_sha256"] = digest(report)
    print(json.dumps(report))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required")
    if sys.argv[1:] == ["--worker"]:
        assert len(os.sched_getaffinity(0)) == 1
        print(json.dumps(worker(*json.load(sys.stdin))))
    else:
        main()
