"""Linux process peaks in KiB. Pin one CPU and pass the base and integrated checkouts."""

import argparse
import asyncio
import gc
import hashlib
import json
import logging
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import tracemalloc
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import fact_projection as fixture

SCRIPT = Path(__file__).resolve()
FIXTURE = SCRIPT.with_name("fact_projection.py")
SHA = "1c50b25cf5ed6ddc6a08e73495c0faf6ccc615ed58206b652a866a0d302143dc"
HEADS = ["7fba46a7cb65dfb284112edf94a7161494351449", "6293b51420f7e36554d40e276e5dc9274c2d8455"]


def peak():
    lines = Path("/proc/self/status").read_text().splitlines()
    return next(int(line.split()[1]) for line in lines if line.startswith("VmHWM:"))


async def read(path, count):
    import morgan_brain
    from morgan_brain.composition import build_memory_module
    from morgan_brain.logging_setup import configure_logging
    from morgan_brain.memory.gate import MemoryGate
    from morgan_brain.memory.store.db import open_db
    from morgan_brain.models import MemoryQuery

    assert Path(morgan_brain.__file__).parent == Path.cwd() / "morgan_brain"
    configure_logging(logging.WARNING)
    with closing(open_db(path)) as conn:
        gate = MemoryGate(
            build_memory_module(conn, embedder=None, dim=16, clock=lambda: fixture.NOW)
        )
        conn.execute("PRAGMA query_only=ON")
        queries = [
            MemoryQuery(
                **scope,
                user_id="owner",
                project="work",
                text=text,
                top_k=8,
                effective_at=fixture.NOW - timedelta(microseconds=int(i == 6)),
            )
            for scope in fixture.SCOPES.values()
            for i, text in enumerate(fixture.TERMS)
        ]
        peaks = [peak()]
        for q in (queries[0], queries[2]):
            await gate.recall(q)
        peaks.append(peak())
        answers = hashlib.sha256()
        for i, q in enumerate(queries):
            gc.collect()
            result = await gate.recall(q)
            if count == 16 and i == 3:
                # Only seven even-numbered facts survive support filtering at this size.
                assert {m.id for m in result.memories} == {
                    f"3413:owner:work:{j}" for j in range(2, 16, 2)
                }
                q = q.model_copy(update={"top_k": 7})
            answers.update(fixture.check(q, result).encode())
            del result
        peaks.append(peak())
        assert not tracemalloc.is_tracing() and peaks == sorted(peaks)
        return {"peaks": peaks, "answers": answers.hexdigest()}


def panel(roots, count, seed):
    def run(arm, *args):
        env = {**os.environ, "PYTHONPATH": str(roots[arm]), "PYTHONHASHSEED": "0"}
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cmd = [sys.executable, "-B", *args]
        return json.loads(subprocess.check_output(cmd, cwd=roots[arm], env=env))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "facts.db"
        info = run(0, FIXTURE, "seed", path, str(seed), str(count))
        pairs = []
        for i in range(8):
            pair = {}
            for arm in (i % 2, 1 - i % 2):
                result = run(arm, SCRIPT, "--read", path, str(count))
                assert info.setdefault("answers", result["answers"]) == result["answers"]
                pair[arm] = result["peaks"]
            pairs.append([pair[0], pair[1]])
        return {**info, "seed": seed, "pairs": pairs}


def main():
    if not __debug__:
        raise SystemExit("Assertions required for source and output verification")
    assert not tracemalloc.is_tracing() and os.getenv("PYTHONMALLOC", "default") == "default"
    assert Path(fixture.__file__).resolve() == FIXTURE
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == SHA
    if sys.argv[1:2] == ["--read"]:
        assert Path(sys.argv[2]).is_file()
        return asyncio.run(read(sys.argv[2], int(sys.argv[3])))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("integrated", type=Path)
    args = parser.parse_args()
    roots = [args.base.resolve(), args.integrated.resolve()]
    cpu = sorted(os.sched_getaffinity(0))
    assert len(cpu) == 1 and list(map(fixture.revision, roots)) == HEADS
    panels = {n: panel(roots, n, seed) for n, seed in ((16, 3413), (128, 6197), (1024, 9479))}
    assert list(map(fixture.revision, roots)) == HEADS
    return {
        "heads": HEADS,
        "fixture_sha256": SHA,
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "cpu": cpu,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sqlite": sqlite3.sqlite_version,
        "peak_kib_order": ["ready", "warm", "final"],
        "panels": panels,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":")))
