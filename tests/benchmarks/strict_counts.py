"""Offline strict packing study. Run this same script from each clean checkout with PYTHONPATH=$PWD.

Use --revision SHA --dev, then --compare MAIN.json CANDIDATE.json. Replace --dev with
--holdout MAIN.json CANDIDATE.json only after development passes on both CPUs.
See docs/measurements/2026-12-31-strict-counts/protocol.md for scope and thresholds.
"""

import argparse
import asyncio
import hashlib
import inspect
import json
import logging
import os
import platform
import random
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from morgan_brain.app import strict_context as ctx
from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemoryQuery, Message, TemporalFact
from morgan_brain.providers.context import request_fingerprint
from tests.unit.app import test_strict_context as fake

BASE = "cc91292269b1dabc168dab2a748d94d210746565"
NOW = datetime(2026, 12, 31, tzinfo=UTC)
DEV, HOLDOUT = 5741, 9413
FAMILIES = ("single", "pair", "separate", "events")
BUDGETS = (2048, 4096, 5120, 6144, 12288)
PROJECTS = 24
NOTES = (
    "Check shipment status with the local office.",
    "Маршрут проверен дежурной группой.",
    "El punto de entrega sigue abierto.",
    "The inventory includes the sealed crates.",
    "Confirm the destination before dispatch.",
)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


async def fixture(seed, family, index):
    project = f"{family}-{seed}-{index}"
    rng = random.Random(project)  # noqa: S311 - fixed synthetic projects
    scope = {"user_id": "owner", "project": project}
    text = f"Which handoff for batch {digest(project)[:10]}?"
    history = [
        Message(
            **scope,
            id=f"{project}-{i}",
            role="user" if i % 2 == 0 else "assistant",
            content=f"{project}: {line}",
        )
        for i, line in enumerate(
            ("Which site?", "The river depot.", "Any notes?", "Check dispatch records.")
        )
    ]
    ids = [digest([project, i])[:32] for i in range(8 if family in ("separate", "events") else 4)]
    matches = ids[4:] if family == "separate" else ids
    parents = {identity: [] for identity in matches}
    inputs = [text, [m.model_dump(mode="json") for m in history]]
    with closing(open_db(":memory:")) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: NOW))
        for i, identity in enumerate(ids):
            title = "handoff" if identity in matches else "routing"
            content = f"{title} {project}-{i}. " + " ".join(rng.sample(NOTES, rng.randint(1, 3)))
            assert 40 <= len(content) <= 160
            record = Memory(
                **scope,
                id=identity,
                source=("user_stated", "tool_observed")[i % 2],
                author_id="owner",
                content=content,
                created_at=NOW,
            )
            inputs.append(record.model_dump(mode="json"))
            await gate.store(record)
        if family != "events":
            for i in range(4):
                support = [ids[i], ids[(i + 1) % 4]] if family == "pair" else [ids[i]]
                fact = TemporalFact(
                    **scope,
                    id=digest([project, "fact", i])[:32],
                    subject=f"crate {i}",
                    predicate="handoff",
                    object=f"route {project}-{i}",
                    source="agent_inferred",
                    support_event_ids=support,
                    valid_from=NOW,
                )
                parents[fact.id] = support
                inputs.append(fact.model_dump(mode="json"))
                await gate.upsert_fact(fact, now=NOW)
        query = MemoryQuery(**scope, text=text, keyword_only=True, top_k=8, effective_at=NOW)
        candidates = (await gate.recall(query)).memories
        closure = await ctx.resolve_closure(
            gate,
            scope=ctx.EvidenceScope(**scope),
            candidates=candidates,
            config=ctx.StrictContextConfig(),
            effective_at=NOW,
        )
    roots = [m.id for m in candidates]
    assert (
        len(roots) == 8
        and set(roots) == parents.keys()
        and set(roots[-len(matches) :]) == set(matches)
    )
    assert closure.abstention_reason is None
    assert closure.groups == [sorted([root, *parents[root]]) for root in roots]
    records = [m.model_dump(mode="json") for m in closure.records]
    return (
        text,
        history,
        closure,
        digest(inputs),
        digest([roots, records, closure.groups, closure.fetched_ids]),
    )


async def trial(closure, history, text, budget):
    config = ctx.StrictContextConfig(total_tokens=budget)
    request = ctx.strict_request("fake", config)
    by_id = {m.id: m for m in closure.records}
    # Uncapped reference. Equal fingerprints have equal ordinals, even after halving.
    plan = [(0, [])] + ([(8, history)] if history else []) + [(n, []) for n in (8, 4, 2, 1)]
    counts, prefixes = [], []
    reference = fake.FakeExactBackend()
    for n, prior in plan:
        ids = list(dict.fromkeys(k for group in closure.groups[:n] for k in group))
        messages = ctx.render_messages([by_id[k] for k in ids], prior, text)
        assert ctx.serialized_request_bytes(messages, request) <= config.max_input_bytes
        counts.append(await ctx.count_request(reference, messages, request))
        prefixes.append(ids)
    assert ctx.fits(counts[0], config)
    backend = fake.FakeExactBackend()
    base = await ctx.count_request(backend, ctx.render_messages([], [], text), request)
    selected = "0"
    try:
        packed = await ctx.pack_context(
            closure,
            history=history,
            text=text,
            counter=ctx.CountedRequest(backend, request, base),
            config=config,
        )
    except ctx.StrictContextError as exc:
        assert exc.reason == "input_budget_exceeded"
    else:
        assert packed.counter_calls == len(backend.counted)
        assert packed.count == backend.counted[-1][2] and ctx.fits(packed.count, config)
        assert request_fingerprint(packed.messages, request) == packed.count.request_fingerprint
        i = counts.index(packed.count)
        assert i > 0 and packed.records == [by_id[k] for k in prefixes[i]]
        selected = str(i)
    assert 2 <= len(backend.counted) <= 4 and not backend.generated
    schedule = "".join(str(counts.index(c)) for c in counts)
    trace = "".join(str(counts.index(c)) for _, _, c in backend.counted)
    return [schedule, [c.input_tokens for c in counts], trace, selected], digest(
        [asdict(c) for c in counts]
    )


async def run(seed):
    inputs, closures, requests, rows = [], [], [], []
    for family in FAMILIES:
        for index in range(PROJECTS):
            text, history, closure, source, evidence = await fixture(seed, family, index)
            inputs.append(source)
            closures.append(evidence)
            for prior in ([], history):
                for budget in BUDGETS:
                    row, reference = await trial(closure, prior, text, budget)
                    rows.append(row)
                    requests.append(reference)
    return {
        "inputs": digest(inputs),
        "closures": digest(closures),
        "requests": digest(requests),
        "outcomes": digest(rows),
        "rows": rows,
    }


def observations(rows, baseline=False):
    """Decode [scheduled ordinals, template units, actual ordinals, selected or 0]."""
    assert len(rows) == 960
    results = []
    for i, (schedule, units, trace, selected) in enumerate(rows):
        assert len(schedule) == len(units) == 5 + (i // 5) % 2
        assert all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in units)
        assert schedule.startswith("0") and "0" not in schedule[1:]
        assert all(units[int(x)] == size for x, size in zip(schedule, units, strict=True))
        distinct = "".join(x for j, x in enumerate(schedule) if j == 0 or x != schedule[j - 1])
        assert 2 <= len(trace) <= 4 and (schedule.startswith(trace) or distinct.startswith(trace))
        remaining = BUDGETS[i % 5] - 256 - 32
        assert units[0] <= remaining
        fitting = {x for x in schedule[1:] if units[int(x)] <= remaining}
        target = next((x for x in schedule if x in fitting), "0")
        probes = schedule[1:3] + schedule[-1]
        # Call one is the base. Stop at the first admissible probe, even for nonmonotone costs.
        fallback, fallback_calls = next(
            ((x, call) for call, x in enumerate(probes, start=2) if x in fitting), ("0", 4)
        )
        assert not fitting.intersection(trace[1:-1])
        assert selected == (trace[-1] if trace[-1] in fitting else "0")
        assert selected != "0" or len(trace) == 4
        if baseline:
            assert trace == schedule[: min(4, schedule.index(target) + 1 if target != "0" else 4)]
        results.append(
            {
                "feasible": int(target != "0"),
                "matched": int(selected == target != "0"),
                "fallback": int(fallback == target != "0"),
                "fallback_admissions": int(fallback != "0"),
                "fallback_calls": fallback_calls,
                "calls": len(trace),
                "repeated": int(len(set(trace)) < len(trace)),
                "infeasible_refusals": int(target == "0"),
            }
        )
    return results


def summarize(results):
    def totals(group):
        return {k: sum(r[k] for r in group) for k in group[0]}

    return {
        "all": totals(results),
        **{f: totals(results[i * 240 : (i + 1) * 240]) for i, f in enumerate(FAMILIES)},
    }


def interval(deltas):
    projects = [sum(deltas[i : i + 10]) for i in range(0, 960, 10)]
    strata = [projects[i : i + 24] for i in range(0, 96, 24)]
    rng = random.Random(301)  # noqa: S311 - paired, stratified project resampling
    draws = sorted(sum(sum(rng.choices(group, k=24)) for group in strata) for _ in range(10000))
    return [draws[249], draws[9749]]


def compare_rows(base, candidate):
    a, b = observations(base, True), observations(candidate)
    deltas = []
    recovered = saved = 0
    guards = True
    for old, new, x, y in zip(base, candidate, a, b, strict=True):
        assert old[:2] == new[:2]
        guards &= (old[3] == "0" or old[3] == new[3]) and x["calls"] >= y["calls"]
        guards &= bool(x["repeated"]) or old == new
        recovered += old[3] == "0" and new[3] != "0"
        saved += x["calls"] - y["calls"]
        deltas.append(y["matched"] - x["matched"])
    ci = interval(deltas)
    fallback = sum(r["fallback"] for r in b)
    passed = guards and sum(deltas) >= 48 and ci[0] > 0 and sum(r["matched"] for r in b) >= fallback
    return {
        "passed": passed,
        "guards": guards,
        "delta_of_960": sum(deltas),
        "ci95_of_960": ci,
        "recovered": recovered,
        "calls_saved": saved,
        "main": summarize(a),
        "candidate": summarize(b),
    }


def compare(paths, settings):
    a, b = [json.loads(p.read_text()) for p in paths]
    assert a["head"] == BASE != b["head"] and a["seed"] == b["seed"] in (DEV, HOLDOUT)
    for receipt in (a, b):
        assert receipt["settings"] == settings and receipt["outcomes"] == digest(receipt["rows"])
    assert all(a[k] == b[k] for k in ("inputs", "closures", "requests", "cpu"))
    return {
        "heads": [BASE, b["head"]],
        "seed": a["seed"],
        "cpu": a["cpu"],
        **compare_rows(a["rows"], b["rows"]),
    }


def verify(head):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    assert git("rev-parse", "HEAD") == head and not git(
        "status", "--porcelain", "--untracked-files=all"
    )
    assert Path(ctx.__file__).resolve() == Path.cwd() / "morgan_brain/app/strict_context.py"
    assert Path(fake.__file__).resolve() == Path.cwd() / "tests/unit/app/test_strict_context.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dev", action="store_true")
    group.add_argument("--holdout", nargs=2, type=Path)
    group.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    settings = {
        "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "counter": digest(inspect.getsource(fake.FakeExactBackend)),
        "versions": [platform.python_version(), sqlite3.sqlite_version, version("sqlite-vec")],
    }
    assert settings["versions"] == ["3.12.3", "3.45.1", "0.1.9"]
    if args.compare:
        return compare(args.compare, settings)
    verify(args.revision)
    assert os.environ.get("PYTHONHASHSEED") == "0"
    (cpu,) = os.sched_getaffinity(0)
    if args.holdout:
        dev = compare(args.holdout, settings)
        assert (
            dev["passed"]
            and dev["seed"] == DEV
            and args.revision in dev["heads"]
            and cpu == dev["cpu"]
        )
    seed = DEV if args.dev else HOLDOUT
    configure_logging(logging.WARNING)
    data = asyncio.run(run(seed))
    verify(args.revision)
    return {
        "head": args.revision,
        "cpu": cpu,
        "seed": seed,
        "settings": settings,
        **data,
        "summary": summarize(observations(data["rows"], args.revision == BASE)),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required. Remove -O.")
    print(json.dumps(main(), sort_keys=True, separators=(",", ":")))
