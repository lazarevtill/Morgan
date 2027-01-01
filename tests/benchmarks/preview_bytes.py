"""Run --dev or --holdout from A, then add --baseline A.json --candidate-sha SHA on C."""

import argparse
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest
import structlog
from starlette.testclient import TestClient

from morgan_brain import composition
from morgan_brain import team_artifacts as ta
from morgan_brain import team_context as tc
from morgan_brain.surfaces import team_memory

if __package__:
    from . import shallow_preview as sp
else:
    import shallow_preview as sp

pc, te = sp.pc, sp.te
SPACE = "alpha"
EFFECTIVE = "2025-01-01T00:00:00+00:00"


class Clock(datetime):
    """Use fixed-width timestamps. Advance only for scripted corrections."""

    at = datetime(2026, 6, 15, 12, 0, 0, 123456, tzinfo=UTC)

    @classmethod
    def now(cls, tz=None):
        assert tz is UTC
        return cls.at


def envelope(text, sources):
    return ta.TeamArtifact(
        kind="distill" if sources else "capture",
        title="Boundary",
        text=text,
        origin="fixture",
        source_ids=list(sources),
    ).encode()


def size(record):
    return len(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode())


def padded(sources, target, split):
    # A fixed-width synthetic ID is enough to compute padding before the first write.
    if 3000 < target < 3500:
        return "x" * (target - len(envelope("x", sources).encode()) + 1)
    prefix, escape = {"dev": ("d", '"'), "holdout": ("東京\n", "\\"), "smoke": ("test\t", '"')}[
        split
    ]
    template = envelope(prefix, sources)
    if target:
        key = "team-" + "0" * 64
        row = te.expected({key: {"text": template, "effective_at": EFFECTIVE, "revises": []}})[key]
        room = target - size(dict(row, recorded_at=Clock.at.isoformat()))
        count, extra = divmod(room, 4)  # Twice escaped in the response.
    else:
        count, extra = divmod(3000 - len(template.encode()), 2)
    assert count > 0
    return prefix + escape * count + "x" * extra


def seed(put, split):
    smoke = split == "smoke"
    widths = (4, 6) if smoke else (3, 5, 17, 32)
    targets = (3071, 3075, 3835, 3844, 3847, 0) if smoke else (3072, 3073, 3839, 3840, 3841, 0)
    for width in widths:
        for target in targets:
            leaves = [put() for _ in range({3: 1, 6: 3, 32: 29}.get(width, width - 1))]
            levels = [leaves]
            if width == 3:
                levels.insert(0, [put(leaves)])
            if width in (6, 32):
                cut = (len(leaves) + 1) // 2
                levels.insert(0, [put(leaves[:cut]), put(leaves[cut:])])
            root = put(levels[0], text=padded(levels[0], target, split))
            levels.insert(0, [root])
            assert sum(map(len, levels)) == width
            for selected in ([], leaves[-1:]):
                yield target, (SPACE, levels, selected)


def observe(reader, wire, case, target, candidate, rows, namespace):
    space, levels, selected = case
    wire.calls.clear()
    verify = ta.verify_artifact_bundle
    with (
        patch.object(ta, "verify_artifact_bundle", wraps=verify) as first,
        patch.object(tc, "verify_artifact_bundle", wraps=verify) as second,
    ):
        view = tc.preview_artifact_context(reader, space, levels[0][0], selected_ids=selected)
        assert first.call_count == second.call_count == 1
    calls = wire.calls
    record = json.loads(calls[0][2])["records"][0]
    assert record["recorded_at"] == Clock.at.isoformat()
    length, encoded = len(record["text"].encode()), size(record)
    if target == 0:
        assert length <= 3072 and encoded > 4096
    elif target < 3500:
        assert length == target
    else:
        assert encoded == target and length <= 3072
    eligible = length <= 3072 and encoded <= 3840
    sp.validate(case, calls, candidate and eligible, view, rows, namespace, Clock.at, Clock.at)
    stable = {
        k: v for k, v in view.items() if k not in ("source", "preview_sha256", "full_bundle_sha256")
    }
    return {
        "width": len(view["references"]),
        "leaf": bool(selected),
        "envelope": length,
        "record": encoded,
        "eligible": eligible,
        "ordered_sha256": sp.digest(stable),
        "widths": [len(json.loads(body)["ids"]) for _, body, _ in calls],
        "portable": [bool(json.loads(body).get("portable_namespace")) for _, body, _ in calls],
        "request_bytes": sum(len(body) for _, body, _ in calls),
        "response_bytes": sum(len(raw) for _, _, raw in calls),
    }


def change(put, reader, wire, candidate, namespace, fork):
    # Publish a correction of a direct source, or a sibling of it, after the last discovery read.
    parent, leaf = put(), put()
    direct = put([leaf], revises=[parent])
    root = put([direct])
    old = tc.preview_artifact_context(reader, SPACE, root)
    assert old["current_at_export"]
    wire.calls.clear()
    send = wire.open

    def interleave(req, *, timeout):
        if len(wire.calls) == 3:
            Clock.at += timedelta(seconds=1)
            put(text="revision", revises=[parent if fork else direct])
        return send(req, timeout=timeout)

    with patch.object(wire, "open", interleave):
        fresh = tc.preview_artifact_context(reader, SPACE, root)
    plan = sp.plan([[root], [direct], [leaf]], candidate)
    for (ids, portable), (_, body, _) in zip(plan, wire.calls, strict=True):
        assert json.loads(body) == (
            {"ids": ids} | ({"portable_namespace": True} if portable else {})
        )
    discovery = json.loads(wire.calls[1][2])["records"]
    assert discovery[-1]["memory_id"] == direct and discovery[-1]["revision_state"] == "active"
    final = json.loads(wire.calls[-1][2])
    assert fresh["source"] == {"namespace": namespace, "observed_at": Clock.at.isoformat()}
    assert fresh["source"]["observed_at"] == final["observed_at"] and not fresh["current_at_export"]
    states = ["active", "conflicted" if fork else "inactive", "active"]
    for rows in (fresh["references"], final["records"]):
        assert [r["memory_id"] for r in rows] == [root, direct, leaf]
        assert [r["revision_state"] for r in rows] == states
    wire.calls.clear()
    with pytest.raises(ValueError, match="no longer matches"):
        tc.revalidate_context_preview(
            reader, SPACE, old, expected_sha256=old["preview_sha256"], expected_namespace=namespace
        )
    assert len(wire.calls) == 4
    return {"states": states, "stale_refused": True}


def panel(root, split, candidate):
    _, _, path, env = te.setup(root, True)
    config = json.loads(path.read_bytes())
    config["agents"]["editor"]["grants"][SPACE].append("read")
    path.write_text(json.dumps(config))
    service = team_memory.TeamMemory.from_file(path, env)
    notes = {}
    with (
        TestClient(team_memory.build_team_app(service)) as http,
        patch.object(composition, "datetime", Clock),
        patch.object(team_memory, "datetime", Clock),
    ):
        wire = pc.Wire(http)
        reader = pc.sdk(wire, env["MORGAN_TEAM_KEY_READER"])
        writer = pc.sdk(pc.Wire(http), env["MORGAN_TEAM_KEY_EDITOR"])

        def put(sources=(), *, text="short", revises=()):
            key = f"{split}-{len(notes)}"
            identity = "team-" + sha256(f"{SPACE}\0editor\0{key}".encode()).hexdigest()
            note = {
                "text": envelope(text, sources),
                "effective_at": EFFECTIVE,
                "request_id": key,
                "revises": list(revises),
            }
            saved = writer.remember(SPACE, structured_artifact=True, **note)
            assert saved == {"space": SPACE, "memory_id": identity}
            notes[identity] = note
            return identity

        cases = list(seed(put, split))
        rows = te.expected(notes)
        ledger = service.storage.ledger()
        origin = f"morgan.evidence.namespace.v1:{ledger.deployment}:{ledger.spaces[SPACE].id}"
        namespace = sha256(origin.encode()).hexdigest()
        before = te.state(root)
        results = [
            observe(reader, wire, case, target, candidate, rows, namespace)
            for target, case in cases
        ]
        assert te.state(root) == before and len(results) == (24 if split == "smoke" else 48)
        dynamic = {
            name: change(put, reader, wire, candidate, namespace, name == "fork")
            for name in ("correction", "fork")
        }
    return {"cases": results, "fixture_sha256": sp.digest([rows, cases]), "changes": dynamic}


def compare(report, baseline):
    assert baseline["revision"] == sp.BASE and baseline["passed"]
    for field in ("split", "fixture_sha256", "changes", "driver"):
        assert report[field] == baseline[field]
    deltas = []
    for a, c in zip(baseline["cases"], report["cases"], strict=True):
        for field in ("width", "leaf", "envelope", "record", "eligible", "ordered_sha256"):
            assert a[field] == c[field]
        if not c["eligible"]:
            assert a == c
        if len(a["widths"]) == 4:
            deltas.append(c["response_bytes"] - a["response_bytes"])
    assert len(deltas) == len(report["cases"]) // 2
    report["max_extra_deep_bytes"] = max(deltas)
    report["passed"] = max(deltas) <= 4096


def main():
    import resource

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("dev", "holdout", "smoke"):
        modes.add_argument("--" + name, dest="split", action="store_const", const=name)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate-sha")
    args = parser.parse_args()
    candidate = args.baseline is not None
    assert candidate == bool(args.candidate_sha)
    (cpu,) = os.sched_getaffinity(0)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert revision == (args.candidate_sha if candidate else sp.BASE)
    assert not subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain"])
    assert Path(team_memory.__file__).resolve().parents[2] == Path.cwd()
    assert os.environ["PYTHONHASHSEED"] == "0"
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    with tempfile.TemporaryDirectory() as directory:
        data = panel(Path(directory), args.split, candidate)
        used = sum(p.stat().st_size for p in Path(directory).rglob("*") if p.is_file())
    assert used <= 70 * 1024**2 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= 512 * 1024
    files = [Path(p) for p in (__file__, sp.__file__, pc.__file__, te.__file__, te.sr.__file__)]
    cases = data["cases"]
    report = {
        "revision": revision,
        "driver": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
        "cpu": cpu,
        "split": args.split,
        "previews": len(cases),
        "eligible": sum(c["eligible"] for c in cases),
        "reads": sum(len(c["widths"]) for c in cases),
        "request_bytes": sum(c["request_bytes"] for c in cases),
        "response_bytes": sum(c["response_bytes"] for c in cases),
        "passed": True,
        **data,
    }
    if candidate:
        compare(report, json.loads(args.baseline.read_bytes()))
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    print(json.dumps(main(), separators=(",", ":")))
