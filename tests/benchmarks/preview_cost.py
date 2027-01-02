"""Measure the second verifier inside fresh SDK previews. See preview-cost/protocol.md."""

# ruff: noqa: S311 -- deterministic synthetic bodies, order and resampling only
import argparse
import itertools
import json
import os
import platform
import random
import sqlite3
import subprocess
import tempfile
from collections import deque
from contextlib import ExitStack
from datetime import UTC
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from time import monotonic_ns
from unittest.mock import patch
from urllib.error import HTTPError

if __package__:
    from . import team_evidence as te
else:
    import team_evidence as te

DEV, HELD, SMOKE = 4783, 13729, 901
WIDTHS = (1, 5, 17, 32)
TREE = "5748509d27dc91e2bedda633afb2a0568148e0f2"
SCRIPT = Path(__file__).resolve()


def sdk(opener, key):
    from morgan_brain import team_client

    with patch.object(team_client, "build_opener", return_value=opener):
        return team_client.TeamMemoryClient("http://127.0.0.1", key)


class Wire:
    """Replace only transmission. Keep the SDK request, response and error paths."""

    def __init__(self, http):
        self.http = http
        self.calls = []

    def open(self, req, *, timeout):
        r = self.http.post(
            req.selector, headers=req.header_items(), content=req.data, follow_redirects=False
        )
        if r.status_code >= 400:
            raise HTTPError(req.full_url, r.status_code, "fixture", None, None)
        assert r.status_code == (201 if req.selector.endswith("/remember") else 200)
        self.calls.append((req.selector, req.data, r.content))
        return BytesIO(r.content)


class Replay:
    def __init__(self, calls):
        self.pending = deque(calls)

    def open(self, req, *, timeout):
        path, data, body = self.pending.popleft()
        assert (req.selector, req.data) == (path, data)
        return BytesIO(body)


def populate(client, space, seed, copies):
    from morgan_brain.team_artifacts import TeamArtifact

    rng = random.Random(f"{seed}/{space}")
    low, high, phrase = (
        (256, 1024, "Заказ — 東京 café. ") if seed == HELD else (128, 512, "Source note. ")
    )
    cases = []
    notes = {}

    def write(sources=()):
        key = f"{seed}-{space}-{len(notes)}"
        identity = "team-" + sha256(f"{space}\0editor\0{key}".encode()).hexdigest()
        text = (key + " " + phrase * 100)[: rng.randint(low, high)]
        if seed == SMOKE and sources:
            # Keep the historical discovery transcript on SDKs that combine short reads.
            text += "x" * 3073
        document = TeamArtifact(
            kind="distill" if sources else "capture",
            title="fixture",
            text=text,
            origin="fixture",
            source_ids=list(sources),
        )
        note = {
            "text": document.encode(),
            "effective_at": "2025-01-01T00:00:00+00:00",
            "request_id": key,
            "revises": [],
        }
        saved = client.remember(space, structured_artifact=True, **note)
        assert saved == {"space": space, "memory_id": identity}
        notes[identity] = note
        return identity

    for width in WIDTHS:
        for _ in range(copies):
            leaves = [write() for _ in range({1: 1, 5: 4, 17: 16, 32: 29}[width])]
            if width == 1:
                levels = [leaves]
            elif width == 32:
                middle = [write(leaves[:15]), write(leaves[15:])]
                levels = [[write(middle)], middle, leaves]
            else:
                levels = [[write(leaves)], leaves]
            cases.append((space, levels, []))
            if width > 1:
                cases.append((space, levels, [rng.choice(leaves)]))
    return te.expected(notes), cases


def validate(case, preview, calls, rows, namespace, before, after):
    """Check every request and row and replay the exact bytes without another service read."""
    from morgan_brain import team_artifacts, team_context

    space, levels, selected = case
    ids = list(itertools.chain.from_iterable(levels))
    for i, (batch, (path, data, raw)) in enumerate(zip([*levels, ids], calls, strict=True)):
        body = {"ids": batch}
        if i == len(levels):
            body["portable_namespace"] = True
        assert path == f"/v1/spaces/{space}/evidence" and json.loads(data) == body
        te.validate(json.loads(raw), space, body, rows, namespace, before, after)
    assert [x["memory_id"] for x in preview["references"]] == ids
    assert preview["included"] == [
        {k: rows[i][k] for k in ("memory_id", "text", "content_sha256")}
        for i in [ids[0], *selected]
    ]
    assert preview["current_at_export"] and preview["source_graph_complete"]
    assert preview["untrusted"] and not preview["transfer_authorized"]
    assert not preview["execution_authorized"]
    replay = Replay(calls)
    bundle = team_artifacts.export_full_artifact_observation(sdk(replay, "fixture"), space, ids[0])
    assert not replay.pending
    assert (
        team_context.project_artifact_context(
            bundle,
            selected_ids=selected,
            expected_sha256=preview["full_bundle_sha256"],
            expected_namespace=namespace,
        )
        == preview
    )
    return bundle["observation_sha256"]


def block(
    client, wire, cases, rows, namespaces, clock, indices, seen, *, instrument, now=monotonic_ns
):
    from morgan_brain import team_artifacts, team_context

    original = team_artifacts.verify_artifact_bundle
    assert team_context.verify_artifact_bundle is original
    checks, times, costs, completed = [], [], [], []

    def export(bundle, *, expected_sha256):
        original(bundle, expected_sha256=expected_sha256)
        checks.append((id(bundle), expected_sha256))

    def project(bundle, *, expected_sha256):
        start = now()
        original(bundle, expected_sha256=expected_sha256)
        costs.append(now() - start)
        assert checks == [(id(bundle), expected_sha256)]
        checks.clear()

    with ExitStack() as stack:
        if instrument:
            stack.enter_context(patch.object(team_artifacts, "verify_artifact_bundle", export))
            stack.enter_context(patch.object(team_context, "verify_artifact_bundle", project))
        for i in indices:
            space, levels, selected = cases[i]
            wire.calls = []
            before = clock.now(UTC)
            start = now()
            preview = team_context.preview_artifact_context(
                client, space, levels[0][0], selected_ids=selected
            )
            times.append(now() - start)
            completed.append((i, preview, wire.calls, before, clock.now(UTC)))
            assert not checks and len(costs) == (len(times) if instrument else 0)
    for i, out, calls, before, after in completed:
        space = cases[i][0]
        digest = validate(cases[i], out, calls, rows[space], namespaces[space], before, after)
        assert seen.setdefault(i, digest) == digest
    return times, costs, sum(len(calls) for _, _, calls, _, _ in completed)


def order(seed, pair):
    return random.Random(seed + pair).sample(range(56), 56)


def layout(copies):
    return [w for _ in te.SPACES for w in WIDTHS for _ in range(copies if w == 1 else copies * 2)]


def summarize(blocks, indices):
    columns = {
        name: [[b[name][i] for i in indices] for b in blocks]
        for name in ("ordinary", "instrumented", "second")
    }
    total = list(map(sum, columns["instrumented"]))

    def ratios(col):
        return [Fraction(sum(row), n) for row, n in zip(columns[col], total, strict=True)]

    shares = ratios("second")
    ratio = median(1 / r for r in ratios("ordinary"))
    rng = random.Random(301)
    draws = sorted(median(rng.choices(shares, k=8)) for _ in range(10000))
    return {
        "share": float(median(shares)),
        "fractions": list(map(float, shares)),
        "ci95": [float(draws[i]) for i in (249, 9749)],
        "instrumented_ratio": float(ratio),
        "pooled_p50_p95_p99_ns": {
            name: [
                te.sr.percentile(list(itertools.chain.from_iterable(col)), p)
                for p in (0.5, 0.95, 0.99)
            ]
            for name, col in columns.items()
        },
        "thresholds_met": median(shares) >= Fraction(1, 4)
        and draws[249] > Fraction(1, 5)
        and Fraction(9, 10) <= ratio <= Fraction(11, 10),
    }


def score(seed, blocks):
    """Raw rows use canonical case order. The indices describe actual execution."""
    sizes = layout(4)
    assert len(blocks) == 8
    for j, b in enumerate(blocks):
        assert b["indices"] == order(seed, j) and b["instrumented_first"] is (j % 2 == 0)
        assert b["sdk_reads"] == [176, 176]
        for key in ("ordinary", "instrumented", "second"):
            assert len(b[key]) == 56 and all(
                isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in b[key]
            )
        assert all(x < y for x, y in zip(b["second"], b["instrumented"], strict=True))
    overall = summarize(blocks, range(56))
    return {
        "passed": overall["thresholds_met"],
        "overall": overall,
        "by_size": {
            str(w): summarize(blocks, [i for i, s in enumerate(sizes) if s == w]) for w in WIDTHS
        },
    }


def measure(inputs, seen, seed, sizes):
    """Verify every replay before the next block. Neither verifier is wrapped in ordinary mode."""

    def canonical(values):
        return [v for _, v in sorted(zip(indices, values, strict=True))]

    blocks = []
    warm = [i for w in WIDTHS for i in [i for i, s in enumerate(sizes) if s == w][:4]]
    block(*inputs, warm, seen, instrument=False)
    for j in range(8):
        indices = order(seed, j)
        result = {"indices": indices, "instrumented_first": j % 2 == 0, "sdk_reads": []}
        for mode in (j % 2 == 0, j % 2 != 0):
            times, costs, calls = block(*inputs, indices, seen, instrument=mode)
            result["sdk_reads"].append(calls)
            result["instrumented" if mode else "ordinary"] = canonical(times)
            if mode:
                result["second"] = canonical(costs)
        blocks.append(result)
    return blocks


def panel(root, seed):
    from starlette.testclient import TestClient

    from morgan_brain import team_client, team_context
    from morgan_brain.surfaces import team_memory

    _, _, path, env = te.setup(root, True)
    # Only this temporary fixture writer needs read access to publish derived notes.
    config = json.loads(path.read_text())
    for rights in config["agents"]["editor"]["grants"].values():
        rights.append("read")
    path.write_text(json.dumps(config))
    service = team_memory.TeamMemory.from_file(path, env)
    clock = te.reader_clock()
    app = team_memory.build_team_app(service)
    cases, rows, seen, blocks = [], {}, {}, []
    smoke = seed == SMOKE
    with TestClient(app) as http, patch.object(team_memory, "datetime", clock):
        wire = Wire(http)
        reader = sdk(wire, env["MORGAN_TEAM_KEY_READER"])
        writer = sdk(wire, env["MORGAN_TEAM_KEY_EDITOR"])
        for space in te.SPACES:
            rows[space], group = populate(writer, space, seed, 1 if smoke else 4)
            cases.extend(group)
        initial = te.state(root)
        ledger = service.storage.ledger()
        namespaces = {
            s: sha256(
                f"morgan.evidence.namespace.v1:{ledger.deployment}:{ledger.spaces[s].id}".encode()
            ).hexdigest()
            for s in te.SPACES
        }
        try:
            team_context.preview_artifact_context(
                sdk(wire, env["MORGAN_TEAM_KEY_OTHER"]), cases[0][0], cases[0][1][0][0]
            )
        except team_client.TeamMemoryRequestError as exc:
            assert exc.status == 403
        else:
            raise AssertionError("denial required")
        sizes = [sum(map(len, case[1])) for case in cases]
        assert sizes == layout(1 if smoke else 4)
        inputs = (reader, wire, cases, rows, namespaces, clock)
        if smoke:
            for mode in (True, False):
                _, _, calls = block(
                    *inputs,
                    range(len(cases)),
                    seen,
                    instrument=mode,
                    now=itertools.count().__next__,
                )
                assert calls == 44
        else:
            blocks = measure(inputs, seen, seed, sizes)
    assert initial == te.state(root) and len(seen) == len(cases)
    return {
        "cases": len(cases),
        "workload_sha256": te.digest([rows, cases]),
        "blocks_ns": blocks,
        "score": None if smoke else score(seed, blocks),
    }


def identity():
    from importlib.metadata import version

    import morgan_brain

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    assert not git("status", "--porcelain", "--untracked-files=all")
    assert git("rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert git("rev-parse", "HEAD:morgan_brain") == TREE
    assert Path(morgan_brain.__file__).resolve().parent == Path.cwd() / "morgan_brain"
    assert (platform.python_version(), sqlite3.sqlite_version) == ("3.12.3", "3.45.1")
    return {
        "revision": git("rev-parse", "HEAD"),
        "package_tree": TREE,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "dependencies": {p: version(p) for p in ("sqlite-vec", "pydantic", "httpx", "starlette")},
        "code": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in (SCRIPT, Path(te.__file__), Path(te.sr.__file__))
        },
    }


def require_pass(paths, source):
    hashes = set()
    for cpu, path in zip((4, 9), paths, strict=True):
        dev = json.loads(path.read_bytes())
        assert dev["seed"] == DEV and dev["cpu"] == cpu and dev["source"] == source
        assert dev["score"] == score(DEV, dev["blocks_ns"]) and dev["score"]["passed"]
        hashes.add(dev["workload_sha256"])
    assert len(hashes) == 1


def main():
    import resource

    import structlog

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--dev", action="store_true")
    modes.add_argument("--holdout", type=Path, nargs=2, metavar=("DEV4", "DEV9"))
    args = parser.parse_args()
    (cpu,) = os.sched_getaffinity(0)
    source = identity()
    assert args.smoke or cpu in (4, 9)
    if args.holdout:
        require_pass(args.holdout, source)
    seed = SMOKE if args.smoke else DEV if args.dev else HELD
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    start = monotonic_ns()
    with tempfile.TemporaryDirectory() as tmp:
        result = panel(Path(tmp), seed)
        used = sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert peak <= 512 * 1024 and used <= 100 * 1024 * 1024 and monotonic_ns() - start < 600 * 10**9
    assert source == identity()
    return {
        "cpu": cpu,
        "seed": seed,
        "source": source,
        "rss_kib": peak,
        "scratch_bytes": used,
        **result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required. Run without -O.")
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
