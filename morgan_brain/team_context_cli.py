"""Explicit private context review on stdin/stdout; no transfer or execution authority."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import NoReturn

from morgan_brain.team_client import TeamMemoryRequestError, client_from_env
from morgan_brain.team_context import (
    preview_artifact_context,
    revalidate_context_preview,
    verify_context_preview,
)

# Match the SDK's canonical body limit, with room for the explicit digest and LF.
_MAX_INPUT = 4 * 1024 * 1024 + 128


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON object key")
        value[key] = item
    return value


def _invalid_constant(_value: str) -> NoReturn:
    raise ValueError("Non-finite JSON constant")


def _read_preview() -> object:
    raw = sys.stdin.buffer.read(_MAX_INPUT + 1)
    if len(raw) > _MAX_INPUT:
        raise ValueError("Preview input exceeds size limit")
    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    preview = actions.add_parser("preview", help="Read a fresh private selection")
    preview.add_argument("--space", required=True)
    preview.add_argument("--root", required=True, metavar="MEMORY_ID")
    preview.add_argument("--select", action="append", default=[], metavar="MEMORY_ID")
    for name in ("verify", "revalidate"):
        command = actions.add_parser(name, help="Read a retained preview from UTF-8 stdin")
        command.add_argument("--expected-sha256", required=True)
        command.add_argument("--expected-namespace", required=True)
        if name == "revalidate":
            command.add_argument("--space", required=True)
    return parser


def _run(args: argparse.Namespace) -> dict[str, object]:
    if args.action == "preview":
        return preview_artifact_context(
            client_from_env(os.environ), args.space, args.root, selected_ids=args.select
        )
    preview = _read_preview()
    # Always check separately retained anchors before resolving credentials or making a call.
    verify_context_preview(
        preview, expected_sha256=args.expected_sha256, expected_namespace=args.expected_namespace
    )
    if args.action == "verify":
        return {"valid": True}
    return revalidate_context_preview(
        client_from_env(os.environ),
        args.space,
        preview,
        expected_sha256=args.expected_sha256,
        expected_namespace=args.expected_namespace,
    )


def _encode(result: dict[str, object]) -> bytes:
    encoded = (
        json.dumps(
            result, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        + b"\n"
    )
    if len(encoded) > _MAX_INPUT:
        raise ValueError("Preview output exceeds size limit")
    return encoded


def _failure(message: str = "Context preview refused or unavailable.") -> int:
    # A closed stderr descriptor must not fall back to the data-only stdout stream.
    if sys.stderr is not None:
        print(message, file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if sys.stdout is None or (args.action != "preview" and sys.stdin is None):
        return _failure()
    try:
        encoded = _encode(_run(args))
    except TeamMemoryRequestError as exc:
        if exc.status is None:
            return _failure("Context source unavailable.")
        return _failure(f"Context source refused or failed (HTTP {exc.status}).")
    except (ValueError, TypeError, KeyError, OSError, RecursionError):
        # Never echo input, source text, validation details, credentials or local paths.
        return _failure()
    try:
        sys.stdout.buffer.write(encoded)
        sys.stdout.buffer.flush()
    except OSError:
        # A failed flush leaves data buffered. Prevent shutdown from retrying the failed sink
        # (and reporting a traceback or exit status 120).
        with open(os.devnull, "wb") as discard:
            os.dup2(discard.fileno(), sys.stdout.fileno())
        return _failure()
    return 0


if __name__ == "__main__":
    sys.exit(main())
