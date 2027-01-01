"""Compare A and C with --candidate-sha SHA A C. The second timing slot remains named B."""

# ruff: noqa: S311 -- seeded ordering and resampling
import argparse
import itertools
import json
import os
import platform
import random
import sqlite3
import subprocess
import sys
import tempfile
from datetime import UTC
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import monotonic_ns
from unittest.mock import patch

if __package__:
    from . import preview_cost as pc
else:
    import preview_cost as pc

te = pc.te
BASE = "9226100f5596468749b3f58f12690eca59c704ae"
SCRIPT = Path(__file__).resolve()
DEV, HELD, SMOKE = 21187, 34123, pc.SMOKE
PAIRS = 12
GROUPS = [str(n) for n in pc.layout(4)] + ["large17"] * 8 + ["large32"] * 8
PRIMARY = ("5", "17")
FIELDS = ["ns", "requests", "request_bytes", "response_bytes"]


def build(client, seed):
    """Reuse each control graph's original short sources. Only the root is new."""
    from morgan_brain.team_artifacts import TeamArtifact

    rows, cases = {}, []
    extra = {"large17": [], "large32": []}
    phrase = "Данные — 東京 café. " if seed == HELD else "Large root. "
    for space in te.SPACES:
        # The frozen builder selects multilingual bodies by its own confirmation seed.
        with patch.object(pc, "HELD", HELD):
            table, regular = pc.populate(client, space, seed, 4)
        rows[space] = table
        cases.extend(regular)
        for label, batch in extra.items():
            width = int(label[-2:])
            chosen = [case for case in regular if case[2] and sum(map(len, case[1])) == width]
            for j, (_, levels, selected) in enumerate(chosen[:2]):
                key = f"{seed}-{space}-{label}-{j}"
                identifier = "team-" + sha256(f"{space}\0editor\0{key}".encode()).hexdigest()
                doc = TeamArtifact(
                    kind="distill",
                    title="fixture",
                    origin="fixture",
                    text=(key + " " + phrase * 900)[:9000],
                    source_ids=levels[1],
                )
                note = {
                    "text": doc.encode(),
                    "request_id": key,
                    "revises": [],
                    "effective_at": "2025-01-01T00:00:00+00:00",
                }
                saved = client.remember(space, structured_artifact=True, **note)
                assert saved == {"space": space, "memory_id": identifier}
                table.update(te.expected({identifier: note}))
                graph = [[identifier], *levels[1:]]
                batch.extend([(space, graph, []), (space, graph, selected)])
    cases.extend(itertools.chain.from_iterable(extra.values()))
    assert [sum(map(len, c[1])) for c in cases] == pc.layout(4) + [17] * 8 + [32] * 8
    return rows, cases


def plan(levels, optimized):
    """Each entry fixes the exact ordered IDs and whether this is a portable read."""
    ids = list(itertools.chain.from_iterable(levels))
    if not optimized or len(levels) == 1:
        return [(level, False) for level in levels] + [(ids, True)]
    requests = [(levels[0], False), (levels[0] + levels[1], True)]
    if len(levels) > 2:
        requests.extend([(levels[2], False), (ids, True)])
    return requests


def digest(data):
    return sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def validate(case, calls, optimized, preview, rows, namespace, before, after):
    from morgan_brain import team_artifacts as ta
    from morgan_brain import team_context as tc

    space, levels, selected = case
    requests = plan(levels, optimized)
    for (ids, portable), (path, body, raw) in zip(requests, calls, strict=True):
        expected = {"ids": ids}
        fields = {"space", "records", "missing_ids"}
        if portable:
            expected["portable_namespace"] = True
            fields.update(("observed_at", "namespace"))
        assert path == f"/v1/spaces/{space}/evidence" and json.loads(body) == expected
        response = json.loads(raw)
        assert response.keys() == fields
        te.validate(response, space, expected, rows, namespace, before, after)

    # Verify the complete export against the final snapshot, including the deep fallback.
    final = json.loads(calls[-1][2])
    ids = requests[-1][0]
    observed = {
        "space": space,
        "root": ids[0],
        "records": final["records"],
        "missing": [],
        "edges": {i: ta.TeamArtifact.decode(rows[i]["text"]).source_ids for i in ids},
        "complete": True,
    }
    source = {"namespace": namespace, "observed_at": final["observed_at"]}
    replay = pc.Replay(calls)
    bundle = ta.export_full_artifact_observation(pc.sdk(replay, "fixture"), space, ids[0])
    assert not replay.pending and bundle["source"] == source
    assert bundle["observation"] == observed and bundle["observation_sha256"] == digest(observed)
    anchor = digest({k: v for k, v in bundle.items() if k != "bundle_sha256"})
    assert anchor == bundle["bundle_sha256"] == preview["full_bundle_sha256"]
    projected = tc.project_artifact_context(
        bundle, expected_sha256=anchor, expected_namespace=namespace, selected_ids=selected
    )
    assert projected == preview and preview["source"] == source
    assert preview["preview_sha256"] == digest(
        {k: v for k, v in preview.items() if k != "preview_sha256"}
    )
    included = [ids[0], *selected]
    assert preview["references"] == [
        {
            "memory_id": i,
            "revision_state": "active",
            "disclosure": "included" if i in included else "withheld",
        }
        for i in ids
    ]
    assert preview["included"] == [
        {k: rows[i][k] for k in ("memory_id", "text", "content_sha256")} for i in included
    ]
    assert (
        preview["untrusted"] and preview["current_at_export"] and preview["source_graph_complete"]
    )
    assert not preview["transfer_authorized"] and not preview["execution_authorized"]
    # Only observed_at and the two hashes incorporating it can vary within a deployment.
    normalized = {
        k: v
        for k, v in preview.items()
        if k not in ("source", "preview_sha256", "full_bundle_sha256")
    }
    return te.digest([namespace, bundle["observation_sha256"], normalized])


def order(seed, pair):
    return random.Random(seed + pair).sample(range(72), 72)


def first_sizes(body):
    """Measure the encoded artifact and the complete compact JSON record independently."""
    (record,) = json.loads(body)["records"]
    assert record["revision_state"] == "active"
    compact = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return [len(record["text"].encode()), len(compact.encode())]


def qualifies(group, envelope, record):
    return group != "1" and envelope <= 3072 and record <= 3840


def measure(client, wire, rows, cases, namespaces, seed, arm, pair, clock):
    from morgan_brain.team_context import preview_artifact_context

    assert len(cases) == len(GROUPS)
    warm = [i for w in pc.WIDTHS for i in [i for i, g in enumerate(GROUPS) if g == str(w)][:4]]
    now = itertools.count().__next__ if seed == SMOKE else monotonic_ns
    completed = []
    for i in warm + order(seed, pair):
        space, levels, selected = cases[i]
        wire.calls = []
        before = clock.now(UTC)
        start = now()
        result = preview_artifact_context(client, space, levels[0][0], selected_ids=selected)
        elapsed = now() - start
        completed.append((i, elapsed, result, wire.calls, before, clock.now(UTC)))
    answers, samples, sizes = {}, {}, {}
    for i, elapsed, result, calls, before, after in completed:
        space = cases[i][0]
        first = first_sizes(calls[0][2])
        assert sizes.setdefault(i, first) == first
        checked = validate(
            cases[i],
            calls,
            arm == "B" and qualifies(GROUPS[i], *first),
            result,
            rows[space],
            namespaces[space],
            before,
            after,
        )
        assert answers.setdefault(i, checked) == checked
        samples[i] = [
            elapsed,
            len(calls),
            sum(len(c[1]) for c in calls),
            sum(len(c[2]) for c in calls),
        ]
    return {
        "answers": te.digest([answers[i] for i in range(72)]),
        "eligible": [qualifies(group, *sizes[i]) for i, group in enumerate(GROUPS)],
        "envelope_record_bytes": [sizes[i] for i in range(72)],
        "samples": [samples[i] for i in range(72)],
    }


def worker(root, seed, arm, pair):
    import resource

    import structlog
    from starlette.testclient import TestClient

    from morgan_brain.surfaces import team_memory

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    assert Path(team_memory.__file__).resolve().parents[2] == Path.cwd()
    assert root.parent == Path(tempfile.gettempdir()).resolve() and root.name.startswith(
        "ts-bench-"
    )
    assert root.stat().st_mode & 0o077 == 0 and root.stat().st_uid == os.getuid()
    creating = arm == "seed"
    service, _, path, env = te.setup(root, creating)
    if creating:
        config = json.loads(path.read_bytes())
        # Only the temporary writer needs read access for authenticated derivations.
        for rights in config["agents"]["editor"]["grants"].values():
            rights.append("read")
        path.write_text(json.dumps(config))
        service = team_memory.TeamMemory.from_file(path, env)
    fixture = root / "fixture.json"
    clock = te.reader_clock()
    with (
        TestClient(team_memory.build_team_app(service)) as http,
        patch.object(team_memory, "datetime", clock),
    ):
        wire = pc.Wire(http)
        if creating:
            writer = pc.sdk(wire, env["MORGAN_TEAM_KEY_EDITOR"])
            fixture.write_text(json.dumps(build(writer, seed), ensure_ascii=False))
            result = {}
        else:
            rows, cases = json.loads(fixture.read_bytes())
            ledger = service.storage.ledger()
            namespaces = {
                s: sha256(
                    f"morgan.evidence.namespace.v1:{ledger.deployment}:{ledger.spaces[s].id}".encode()
                ).hexdigest()
                for s in te.SPACES
            }
            reader = pc.sdk(wire, env["MORGAN_TEAM_KEY_READER"])
            result = measure(reader, wire, rows, cases, namespaces, seed, arm, pair, clock)
    for name, module in sys.modules.items():
        if name == "morgan_brain" or name.startswith("morgan_brain."):
            assert Path(module.__file__).resolve().is_relative_to(Path.cwd() / "morgan_brain")
    result["fixture"] = sha256(fixture.read_bytes()).hexdigest()
    result["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert result["rss_kib"] <= 512 * 1024
    return result


def summarize(blocks, indices):
    totals, arms = {}, []
    for arm in "AB":
        values = [[b[arm][i] for i in indices] for b in blocks]
        times = [[sample[0] for sample in row] for row in values]
        pooled = list(itertools.chain.from_iterable(times))
        arms.append(times)
        totals[arm] = {
            "pooled_p50_p95_p99_ns": [te.sr.percentile(pooled, p) for p in (0.5, 0.95, 0.99)],
            "median_block_total_ns": median(map(sum, times)),
            **{
                field: sum(sample[j] for sample in itertools.chain.from_iterable(values))
                for j, field in enumerate(FIELDS)
                if j
            },
        }
    savings = [1 - Fraction(sum(b), sum(a)) for a, b in zip(*arms, strict=True)]
    rng = random.Random(301)
    samples = sorted(median(rng.choices(savings, k=PAIRS)) for _ in range(10000))
    wins = sum(x > 0 for x in savings)
    return {
        "per_arm": totals,
        "paired": [float(x) for x in savings],
        "median_saving": float(median(savings)),
        "wins": wins,
        "ci95": [float(samples[j]) for j in (249, 9749)],
        "primary_met": median(savings) >= Fraction(1, 5) and wins >= 10 and samples[249] > 0,
        "total_ok": te.sr.median_total_within(*arms),
        "p95_ok": te.sr.median_p95_within(*arms),
    }


def score(seed, blocks, eligible):
    assert (
        len(blocks) == PAIRS and len(eligible) == 72 and all(isinstance(x, bool) for x in eligible)
    )
    assert not any(e for e, g in zip(eligible, GROUPS, strict=True) if g not in ("5", "17", "32"))
    veto = []
    for j, b in enumerate(blocks):
        assert b["indices"] == order(seed, j) and b["order"] == ("BA" if j % 2 else "AB")
        for i, (g, a, c) in enumerate(zip(GROUPS, b["A"], b["B"], strict=True)):
            for row in (a, c):
                assert len(row) == 4 and all(
                    isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in row
                )
            assert a[1] == (2 if g == "1" else 4 if g.endswith("32") else 3)
            assert c[1] == a[1] - int(g in PRIMARY and eligible[i])
            if g.endswith("32") and c[3] - a[3] > 4096:
                veto.append([j, i])
    results = {}
    for group in dict.fromkeys(GROUPS):
        indices = [i for i, g in enumerate(GROUPS) if g == group]
        summary = summarize(blocks, indices)
        summary["eligible"] = sum(eligible[i] for i in indices)
        summary["passed"] = (
            summary["p95_ok"] and summary["primary_met" if group in PRIMARY else "total_ok"]
        )
        results[group] = summary
    return {
        "groups": results,
        "overall": summarize(blocks, range(72)),
        "response_byte_veto_pair_case": veto,
        "passed": not veto and all(g["passed"] for g in results.values()),
    }


def identity(roots, heads):
    def git(path, *args):
        return subprocess.check_output(["git", *args], text=True, cwd=path).strip()

    trees = {}
    for arm, path in roots.items():
        assert git(path, "rev-parse", "HEAD") == heads[arm]
        assert git(path, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        assert not git(path, "status", "--porcelain", "--untracked-files=all")
        trees[arm] = git(path, "rev-parse", "HEAD:morgan_brain")
    assert trees["A"] == pc.TREE and len(set(trees.values())) == len(roots)
    files = [SCRIPT, Path(pc.__file__), Path(te.__file__), Path(te.sr.__file__)]
    return {
        "heads": heads,
        "candidate_in_slot_B": "C",
        "trees": trees,
        "code": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "dependencies": {p: version(p) for p in ("httpx", "starlette", "sqlite-vec", "pydantic")},
    }


def require_pass(paths, source):
    common = None
    for cpu, path in zip((4, 9), paths, strict=True):
        doc = json.loads(path.read_bytes())
        assert doc["cpu"] == cpu and doc["source"] == source and doc["seed"] == DEV
        assert doc["groups"] == GROUPS and doc["fields"] == FIELDS
        assert doc["eligible"] == [
            qualifies(group, *sizes)
            for group, sizes in zip(GROUPS, doc["envelope_record_bytes"], strict=True)
        ]
        identity = (doc["fixture"], doc["eligible"])
        assert common is None or common == identity
        common = identity
        assert doc["score"] == score(DEV, doc["blocks"], doc["eligible"]) and doc["score"]["passed"]


def collect(seed, invoke):
    """Keep samples in case order. Workers return only hashes and numeric observations."""
    blocks = []
    reference = None
    for pair in range(1 if seed == SMOKE else PAIRS):
        arms = "A" if seed == SMOKE else "BA" if pair % 2 else "AB"
        block = {"order": arms, "indices": order(seed, pair), "rss_kib": {}}
        for arm in arms:
            row = invoke(arm, pair)
            block[arm] = row.pop("samples")
            block["rss_kib"][arm] = row.pop("rss_kib")
            assert reference is None or reference == row
            reference = row
        blocks.append(block)
    if seed == SMOKE:
        return {
            **reference,
            "smoke_cases": len(blocks[0]["A"]),
            "reads": sum(r[1] for r in blocks[0]["A"]),
        }
    return {**reference, "blocks": blocks, "score": score(seed, blocks, reference["eligible"])}


def execute(root, seed, roots):
    deadline = monotonic_ns() + 600 * 10**9

    def invoke(arm, pair):
        path = roots["A" if arm == "seed" else arm]
        raw = subprocess.check_output(
            [sys.executable, "-B", str(SCRIPT), "_worker", str(root), str(seed), arm, str(pair)],
            cwd=path,
            env=dict(os.environ, PYTHONPATH=str(path)),
            timeout=(deadline - monotonic_ns()) / 1e9,
        )
        result = json.loads(raw)
        if arm != "seed":
            assert result["fixture"] == info["fixture"] and te.state(root) == initial
        return result

    info = invoke("seed", -1)
    initial = te.state(root)
    result = collect(seed, invoke)
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    assert used <= 100 * 1024 * 1024 and monotonic_ns() < deadline
    return {
        **result,
        "store_sha256": te.digest(initial),
        "seed_rss_kib": info["rss_kib"],
        "scratch_bytes": used,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument(
        "--smoke", action="store_true", help="Off-panel replay with a fake timer and only root A"
    )
    split.add_argument("--dev", action="store_true")
    split.add_argument("--holdout", type=Path, nargs=2, metavar=("DEV4", "DEV9"))
    parser.add_argument("--candidate-sha")
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    if not args.smoke and not args.candidate_sha:
        parser.error("Supply --candidate-sha SHA and both root paths")
    assert all(p.is_absolute() for p in args.roots)
    arms = "A" if args.smoke else "AB"
    if len(args.roots) != len(arms):
        parser.error("Supply only root A for smoke, both A and C for comparisons")
    roots = dict(zip(arms, [p.resolve() for p in args.roots], strict=True))
    heads = {"A": BASE} if args.smoke else {"A": BASE, "B": args.candidate_sha}
    (cpu,) = os.sched_getaffinity(0)
    assert args.smoke or cpu in (4, 9)
    assert platform.python_implementation() == "CPython" and platform.python_version() == "3.12.3"
    assert os.environ.get("PYTHONHASHSEED") == "0" and not sys.flags.hash_randomization
    source = identity(roots, heads)
    if args.holdout:
        require_pass(args.holdout, source)
    seed = SMOKE if args.smoke else DEV if args.dev else HELD
    with tempfile.TemporaryDirectory(prefix="ts-bench-") as tmp:
        result = execute(Path(tmp).resolve(), seed, roots)
    assert source == identity(roots, heads)
    return {
        "cpu": cpu,
        "source": source,
        "seed": seed,
        "groups": GROUPS,
        "fields": FIELDS,
        **result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required. Run without -O.")
    if sys.argv[1:2] == ["_worker"]:
        out = worker(Path(sys.argv[2]).resolve(), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    else:
        out = main()
    print(json.dumps(out, separators=(",", ":"), allow_nan=False))
