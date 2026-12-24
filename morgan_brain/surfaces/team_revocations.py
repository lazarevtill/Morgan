"""Operator-owned static identity tombstones, separate from the roster."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Literal

from pydantic import Field

from morgan_brain.surfaces.team_config import SLUG, Strict, decode

MAX_REVOCATION_BYTES = 4 * 1024 * 1024
MAX_REVOKED_AGENTS = 50_000


class _Revocations(Strict):
    version: Literal[1]
    revoked_agents: list[str] = Field(max_length=MAX_REVOKED_AGENTS)


def _validated(data: bytes) -> frozenset[str]:
    decoded = decode(data)
    version = decoded.get("version") if isinstance(decoded, dict) else None
    if not isinstance(version, int) or isinstance(version, bool):
        raise TypeError("Invalid revocation version")
    entries = _Revocations.model_validate(decoded).revoked_agents
    unique = frozenset(entries)
    if len(unique) != len(entries) or not all(map(SLUG.fullmatch, unique)):
        raise ValueError("Invalid revoked agent identifiers")
    return unique


def read_revocations(path: Path) -> frozenset[str]:
    """Read a bounded private file; its entries may outlive roster membership."""
    try:
        canonical = path.parent.resolve()
    except RuntimeError:
        raise ValueError("Invalid revocation directory") from None
    if not path.is_absolute() or path.parent != canonical:
        raise ValueError("Use an absolute revocation path in a private directory")
    parent = path.parent.lstat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("Revocation directory must be owned by the service and private")
    # Refuse nonregular files rather than blocking on a FIFO; do not follow links.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        info = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            raise ValueError("Use a private regular revocation file")
        data = source.read(MAX_REVOCATION_BYTES + 1)
    if len(data) > MAX_REVOCATION_BYTES:
        raise ValueError("Revocation file is too large")
    try:
        return _validated(data)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid revocation file") from None
