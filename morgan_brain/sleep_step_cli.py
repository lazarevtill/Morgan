"""A bounded JSON/stdin transport for the explicit local sleep pipeline step."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, NoReturn

from morgan_brain.composition import (
    build_app_context,
    build_evidence_context,
    build_memory_context,
    sqlite_path,
)
from morgan_brain.config import settings_for
from morgan_brain.sleep_runner import SleepRunner
from morgan_brain.sleep_step import (
    MAX_REQUEST_BYTES,
    ErrorCode,
    SleepStep,
    SleepStepEnvelope,
    SleepStepRequest,
    sleep_step_wire_schema,
)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise ValueError("nonstandard JSON constant")


def _error(code: ErrorCode) -> SleepStepEnvelope:
    return SleepStepEnvelope.failure(code)


async def _execute(req: SleepStepRequest) -> SleepStepEnvelope:
    settings = settings_for("cli")
    if req.action == "preview":
        evidence = build_evidence_context(settings)
        try:
            return await SleepStep(SleepRunner(evidence.conn, evidence.gate, None)).execute(req)
        finally:
            evidence.conn.close()
    if req.action == "abandon":
        if not await asyncio.to_thread(Path(sqlite_path(settings.temporal_db_url)).is_file):
            return _error("not_pending")
        memory = build_memory_context(settings.model_copy(update={"embedding_backend": "hash"}))
        try:
            return await SleepStep(SleepRunner(memory.conn, memory.gate, None)).execute(req)
        finally:
            memory.conn.close()
    app = build_app_context(settings)
    try:
        return await SleepStep(SleepRunner(app.conn, app.gate, app.consolidator)).execute(req)
    finally:
        try:
            await app.client.aclose()
        finally:
            app.conn.close()


def _dispatch(args: list[str]) -> tuple[SleepStepEnvelope, int]:
    if args not in ([], ["--apply"]):
        return _error("invalid_arguments"), 2
    try:
        raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            return _error("request_too_large"), 2
        decoded = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_reject_constant
        )
        req = SleepStepRequest.model_validate(decoded)
    except (OSError, ValueError, RecursionError):
        return _error("invalid_request"), 2
    if req.action in ("run", "abandon") and args != ["--apply"]:
        return _error("apply_required"), 2
    if req.action == "preview" and args:
        return _error("invalid_arguments"), 2
    try:
        # The protocol owns stdout. Incidental diagnostics belong on stderr.
        with redirect_stdout(sys.stderr):
            result = asyncio.run(_execute(req))
    except Exception:  # noqa: BLE001 - keep runtime details out of the wire envelope
        # The process boundary deliberately never returns provider exceptions or
        # validation details, which may contain source material or credentials.
        return _error("step_unavailable"), 3
    return result, 0 if result.status == "ok" else 3


def main() -> None:
    if sys.argv[1:] == ["--schema"]:
        print(json.dumps(sleep_step_wire_schema(), sort_keys=True))
        return
    envelope, exit_code = _dispatch(sys.argv[1:])
    print(envelope.model_dump_json(exclude_none=True))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
