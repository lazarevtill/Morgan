"""Operate a finite local memory-consolidation pass; no scheduler or delivery."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from typing import Any

from morgan_brain.composition import build_app_context, build_evidence_context, build_memory_context
from morgan_brain.config import settings_for
from morgan_brain.sleep_runner import SleepRunner


async def _command(args: argparse.Namespace) -> dict[str, Any]:
    settings = settings_for("cli")
    if args.command == "preview":
        evidence = build_evidence_context(settings)
        try:
            preview = await SleepRunner(evidence.conn, evidence.gate, None).preview(
                args.user, args.project, args.run_id
            )
            return {"run_id": args.run_id, "receipt": asdict(preview) if preview else None}
        finally:
            evidence.conn.close()
    if args.command == "enqueue":
        memory = build_memory_context(settings)
        try:
            inserted = await SleepRunner(memory.conn, memory.gate, None).enqueue(
                args.user, args.project, args.event_id
            )
            return {"enqueued": inserted, "requested": len(args.event_id)}
        finally:
            memory.conn.close()
    app = build_app_context(settings)
    try:
        receipt = await SleepRunner(app.conn, app.gate, app.consolidator).run(
            args.user, args.project, args.run_id, cap=args.cap
        )
        return {"run_id": args.run_id, "receipt": asdict(receipt)}
    finally:
        try:
            await app.client.aclose()
        finally:
            app.conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("enqueue", "run", "preview"):
        command = commands.add_parser(name)
        command.add_argument("--user", required=True)
        command.add_argument("--project", required=True)
        if name == "enqueue":
            command.add_argument("--event-id", action="append", required=True)
        else:
            command.add_argument("--run-id", required=True)
        if name == "run":
            command.add_argument("--cap", type=int, choices=range(1, 31), default=30)
            command.add_argument(
                "--apply", action="store_true", required=True, help="permit local memory writes"
            )
    args = parser.parse_args()
    if not args.user.strip() or not args.project.strip():
        parser.error("owner and project must not be empty")
    if args.command != "enqueue" and (not args.run_id.strip() or len(args.run_id) > 128):
        parser.error("run ID must contain 1–128 characters")
    print(json.dumps(asyncio.run(_command(args)), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
