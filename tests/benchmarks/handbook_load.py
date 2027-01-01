"""Compare pinned Git handbook startup and reload. Pass --dev or --held, --candidate-sha, A B."""

# ruff: noqa: S311 -- deterministic file order and resampling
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
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest.mock import Mock, patch

import structlog

if __package__:
    from . import handbook_postings as hp
else:
    import handbook_postings as hp

git, digest = hp.helper.git, hp.digest
BASE = "9226100f5596468749b3f58f12690eca59c704ae"
SCRIPT = Path(__file__).resolve()
CASES = ("primary", "one", "sixteen")
OPS = ("startup", "unchanged", "changed")


def sections(seed, path, pin):
    # The first pair intentionally shares a blob.
    file = max(1, int(Path(path).stem[1:]))
    for i in range(16):
        yield f"## OPS-{file * 100 + i}\n東京 Straße café archive{pin} phase{seed} slot{i}"


def snapshot(repo, seed, shape):
    repo.mkdir()
    git(repo, "init", "-q", "--template=", "--object-format=sha1")
    names = [f"run{j % 5}/team{j % 3}/p{j:03}.md" for j in range(sum(map(sum, shape)))]
    random.Random(seed).shuffle(names)
    panels = {}
    for case, layout in zip(CASES, (shape, [[1]], [[1] * 16]), strict=True):
        paths = iter(names)
        panels[case] = {
            f"space{k}": [[next(paths) for _ in range(count)] for count in sizes]
            for k, sizes in enumerate(layout)
        }
    pins, hashes = [], []
    for pin in range(3):
        contents = {p: "\n".join(sections(seed, p, pin)) + "\n" for p in names}
        for name, text in contents.items():
            file = repo / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(text.encode())
        (repo / names[0]).chmod(0o755)
        (repo / "run0/team0/decoy.md").write_bytes(b"unlisted\n")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", f"snapshot {seed} version {pin}")
        pins.append(git(repo, "rev-parse", "HEAD"))
        hashes.append(digest(contents))
    return {"seed": seed, "panels": panels, "commits": pins, "corpus_sha256": hashes}


def check_index(index, sources, seed, pin):
    chunks = iter(index.chunks)
    records = []
    for source in sources:
        for path in source["files"]:
            for line, text in enumerate(sections(seed, path, pin)):
                c = next(chunks)
                assert (c.source, c.commit, c.path) == (source["name"], source["commit"], path)
                assert (c.first_line, c.last_line) == (2 * line + 1, 2 * line + 2)
                assert (
                    c.heading == text.split("\n")[0][3:] and c.text == text and c.decision is None
                )
                records.append(digest(c.payload()))
    assert next(chunks, None) is None
    ranks = [
        index._lexical.rank(q) for q in (f"archive{pin}", "slot7", "OPS-100", "東京", "unknown")
    ]
    assert ranks[0][0] == list(range(len(records))) and not ranks[-1][0]
    return digest([records, ranks])


def counts(calls, books, arm):
    sources = [s for group in books.values() for s in group]
    width = 1 if arm == "A" else 32
    expected = [
        (s["commit"], s["files"][i : i + width])
        for s in sources
        for i in range(0, len(s["files"]), width)
    ]
    listed = [args for args in calls if args[0] == "ls-tree"]
    assert all(args[1] == "-zl" and args[3] == "--" for args in listed)
    assert [(args[2], list(args[4:])) for args in listed] == expected
    blobs = [args[2] for args in calls if args[:2] == ("cat-file", "blob")]
    assert len(blobs) == sum(len(s["files"]) for s in sources)
    checks = sum(args[0] == "rev-parse" for args in calls)
    assert checks == 2 * len(sources) and len(calls) == checks + len(blobs) + len(listed)
    return {
        "total": len(calls),
        "rev_parse": checks,
        "ls_tree": len(listed),
        "cat_file": len(blobs),
        "blob_order_sha256": digest(blobs),
    }


async def panel(root, repo, fixture, groups, changed_first, trace):
    from morgan_brain.surfaces import team_memory as team
    from morgan_brain.surfaces import team_storage

    path, deny, data = root / "team.json", root / "deny.json", root / "store"
    team_storage.TeamStorage.prepare(data, frozenset(groups))
    ledger = data / team_storage.LEDGER
    initial = ledger.read_bytes()
    deny.touch(mode=0o600)
    deny.write_text('{"version":1,"revoked_agents":[]}')
    names = {s: "MORGAN_TEAM_KEY_" + s.upper() for s in groups}
    env = {name: secrets.token_urlsafe(32) for name in names.values()}
    books = {
        s: [{"name": f"docs{i}", "checkout": repo, "files": files} for i, files in enumerate(lists)]
        for s, lists in groups.items()
    }
    config = {
        "version": 1,
        "data_dir": str(data),
        "spaces": list(groups),
        "handbooks": books,
        "agents": {s: {"token_env": key, "grants": {s: ["read"]}} for s, key in names.items()},
        "handbook_embedding": {"endpoint": "http://127.0.0.1:1/v1", "model": "offline"},
    }
    checks, ns, commands = {}, {}, {}
    pin = 0
    previous = {}
    order = ("startup", "changed", "unchanged") if changed_first else OPS
    for op in order:
        if op == "changed":
            pin = 1
        for sources in books.values():
            for source in sources:
                source["commit"] = fixture["commits"][pin]
        path.write_text(json.dumps(config))
        ok = True
        if trace:
            trace.reset_mock()
        else:
            start = monotonic_ns()
        if op == "startup":
            app = team.build_team_app(team.TeamMemory.from_file(path, env), revocations=deny)
        else:
            ok = await app.state.reload(path, env)
        if not trace:
            ns[op] = monotonic_ns() - start
        assert ok
        if trace:
            commands[op] = counts(
                [call.args[1:] for call in trace.call_args_list], books, trace.arm
            )
        indexes = app.state.reload.__self__._service.handbooks
        assert indexes.keys() == groups.keys() and ledger.read_bytes() == initial
        if previous:
            assert all(
                (id(idx) == previous[s]) == (op == "unchanged") for s, idx in indexes.items()
            )
        previous = {s: id(idx) for s, idx in indexes.items()}
        checks[op] = {
            s: check_index(idx, books[s], fixture["seed"], pin) for s, idx in indexes.items()
        }
        del indexes
    assert checks["startup"] != checks["changed"]
    assert checks["unchanged"] == checks["changed" if changed_first else "startup"]
    return ns, checks, commands


async def worker(repo, fixture, changed_first, arm):
    from morgan_brain import team_handbook as handbook
    from morgan_brain.surfaces import team_models

    offline = Mock()
    times, checks, commands = {}, {}, {}
    with patch.object(team_models, "_handbook_embedder", return_value=offline):
        for case, groups in fixture["panels"].items():
            with TemporaryDirectory() as tmp:
                args = Path(tmp), repo, fixture, groups, changed_first
                if arm:
                    with patch.object(handbook, "_git", wraps=handbook._git) as trace:
                        trace.arm = arm
                        times[case], checks[case], commands[case] = await panel(*args, trace)
                else:
                    times[case], checks[case], commands[case] = await panel(*args, None)
    assert not offline.mock_calls
    return {"ns": times, "rss_kib": hp.peak(), "checks": checks, "commands": commands}


def verify_package():
    for name, m in list(sys.modules.items()):
        if name.split(".")[0] == "morgan_brain" and getattr(m, "__file__", None):
            assert Path(m.__file__).resolve().is_relative_to(Path.cwd() / "morgan_brain")


def compare(a, b, primary):
    assert len(a) == len(b) == 24 and all(hp.positive_int(v) for v in a + b)
    result = {"passed": True}
    for metric, values, floor in (
        ("median", [median(seq) for seq in (a, b)], 1_000_000),
        ("p95", [sorted(seq)[22] for seq in (a, b)], 3_000_000),
    ):
        old, new = values
        result[metric] = {"ns": values, "delta_ns": new - old, "growth": new / old - 1}
        result["passed"] &= 10 * (new - old) <= max(old, 0 if primary else 10 * floor)
    if primary:
        paired = [1 - Fraction(y, x) for x, y in zip(a, b, strict=True)]
        wins = sum(v > 0 for v in paired)
        rng = random.Random(301)
        draws = sorted(median(rng.choices(paired, k=24)) for _ in range(10000))
        result["passed"] &= median(paired) >= Fraction(1, 5) and wins >= 19 and draws[249] > 0
        result.update(
            wins=wins, saving=float(median(paired)), ci95=[float(draws[i]) for i in (249, 9749)]
        )
    return result


def score(rounds):
    cells = {}
    for case in CASES:
        for op in OPS:
            samples = [[r[arm]["ns"][case][op] for r in rounds] for arm in "AB"]
            cells[f"{case}_{op}"] = compare(*samples, case == "primary")
    a, b = [max(r[arm]["rss_kib"] for r in rounds) for arm in "AB"]
    assert a > 0 and b > 0
    memory = 10 * b <= 11 * a and b - a <= 8192
    return {
        "cells": cells,
        "peak_kib": [a, b],
        "rss_ok": memory,
        "passed": memory and all(cell["passed"] for cell in cells.values()),
    }


def collect(roots, repo, fixture):
    def run(arm, changed, trace=False):
        root = roots[arm]
        raw = subprocess.check_output(
            [sys.executable, "-B", str(SCRIPT), "--worker"],
            input=json.dumps([str(repo), fixture, changed, arm if trace else None]),
            cwd=root,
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
        return json.loads(raw)

    traces = {a: run(a, False, True) for a in "AB"}
    parity = traces["A"]["checks"]
    assert parity == traces["B"]["checks"]
    calls = {a: t["commands"] for a, t in traces.items()}
    for case in CASES:
        for op in OPS:
            assert (
                calls["A"][case][op]["blob_order_sha256"]
                == calls["B"][case][op]["blob_order_sha256"]
            )
    rounds = []
    for i in range(24):
        changed = bool(i // 2 % 2)
        row = {"order": "BA" if i % 2 else "AB", "changed_first": changed}
        for arm in row["order"]:
            result = run(arm, changed)
            checked = result.pop("checks")
            assert checked.keys() == parity.keys()
            for case, item in checked.items():
                assert item == dict(
                    parity[case], unchanged=parity[case]["changed" if changed else "startup"]
                )
            assert not any(result.pop("commands").values())
            row[arm] = result
        rounds.append(row)
    return {"rounds": rounds, "parity": parity, "calls": calls, "score": score(rounds)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--dev", action="store_true")
    phase.add_argument("--held", action="store_true")
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("roots", nargs=2, type=Path, metavar="ROOT", help="detached A B checkouts")
    args = parser.parse_args()
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9)
    roots = dict(zip("AB", [p.resolve() for p in args.roots], strict=True))
    heads = {"A": BASE, "B": args.candidate_sha}
    assert heads["B"] != BASE

    def verify():
        for arm, root in roots.items():
            assert git(root, "rev-parse", "HEAD") == heads[arm]
            assert git(root, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
            assert not git(root, "status", "--porcelain", "--untracked-files=all")

    verify()
    report = {
        "stage": "dev" if args.dev else "held",
        "clock": "monotonic_ns",
        "heads": heads,
        "trees": {a: git(r, "rev-parse", "HEAD:morgan_brain") for a, r in roots.items()},
        "scripts": {
            p.name: digest(p.read_bytes())
            for p in (SCRIPT, Path(hp.__file__), Path(hp.helper.__file__))
        },
        "cpu": cpu,
        "git": git(Path.cwd(), "--version"),
        "platform": platform.platform(),
        "python": sys.version,
        "sqlite": sqlite3.sqlite_version,
        "dependencies": {
            pkg: version(pkg)
            for pkg in ("starlette", "httpx", "pydantic", "sqlite-vec", "structlog")
        },
    }
    with TemporaryDirectory() as temp:
        repo = Path(temp).resolve() / "snapshot"
        seed, shape = (17247, [[64]]) if args.dev else (31469, [[128], [65, 63]])
        fixture = snapshot(repo, seed, shape)
        report.update(fixture=fixture, **collect(roots, repo, fixture))
        assert git(repo, "rev-parse", "HEAD") == fixture["commits"][2] and not git(
            repo, "status", "--porcelain"
        )
    verify()
    report["receipt_sha256"] = digest(report)
    print(json.dumps(report))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    if sys.argv[1:] == ["--worker"]:
        assert len(os.sched_getaffinity(0)) == 1
        structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
        result = asyncio.run(worker(*json.load(sys.stdin)))
        verify_package()
        print(json.dumps(result))
    else:
        main()
