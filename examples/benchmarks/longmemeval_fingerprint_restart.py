"""Does an embedding space recorded by one process pass the fingerprint check in the next?

Stores three notes in a fresh scratch database, then recalls from new processes. Each new
process's first request carries the fingerprint strings batched with a query of a
different length. Prints `recall ok` or the refusal. Companion to longmemeval_team_notes.py.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import subprocess  # nosec B404
import sys
import tempfile

import structlog

from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.models import Memory, MemoryQuery, OriginKind, Scope

NOTES = (
    "The deploy window is Tuesday.",
    "Rotate the staging key monthly.",
    "Alice owns the billing service.",
)
QUERY = "Who owns the billing service and when is the deploy window? "


async def step(args: argparse.Namespace) -> str:
    settings = Settings(
        owner_user_id="team",
        data_dir=args.data_dir,
        db_busy_timeout_ms=100,
        embedding_backend="provider",
        embedding_endpoint=args.endpoint,
        embedding_model=args.model,
        embedding_dim=args.dim,
    )
    ctx = build_memory_context(settings)
    try:
        if args.query_chars is None:
            for text in NOTES:
                memory = Memory(
                    user_id="team",
                    project="bench",
                    content=text,
                    author_id="bench-agent",
                    origin_kind=OriginKind.REMEMBER,
                    client="bench-agent",
                    scope=Scope.SHARED,
                )
                await ctx.gate.store(memory)
            return "stored"
        text = (QUERY * (args.query_chars // len(QUERY) + 1))[: args.query_chars]
        query = MemoryQuery(user_id="team", project="bench", text=text, top_k=3)
        await ctx.gate.recall(query)
    except Exception as exc:  # noqa: BLE001 -- the refusal is the result
        return f"refused: {type(exc).__name__}: {exc}"
    else:
        return "recall ok"
    finally:
        ctx.conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--data-dir", help=argparse.SUPPRESS)
    parser.add_argument("--query-chars", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if any(name.startswith("MORGAN_") for name in os.environ):
        parser.error("Unset MORGAN_* variables: Settings would read them")
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
    if args.data_dir:
        print(asyncio.run(step(args)))
        return
    common = ["--endpoint", args.endpoint, "--model", args.model, "--dim", str(args.dim)]
    with tempfile.TemporaryDirectory() as data_dir:
        for chars in (None, 20, 400, 3000):  # None stores; each recall is a new process
            extra = [] if chars is None else ["--query-chars", str(chars)]
            result = subprocess.run(  # nosec B603  # noqa: S603 -- this script, fixed arguments
                [sys.executable, "-I", __file__, *common, "--data-dir", data_dir, *extra],
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"query {chars} chars:" if chars else "store:", result.stdout.strip())


if __name__ == "__main__":
    main()
