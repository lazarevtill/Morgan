"""``fcntl`` for the optional local workflows, which lock and pin private files by descriptor.

Only those workflows import this. Off POSIX the import fails naming the platform, instead of a
missing module nobody can install; the memory CLI and MCP server never reach it.
"""

from __future__ import annotations

try:
    import fcntl
except ImportError as exc:
    raise ImportError(
        "this optional workflow locks private files and runs on macOS or Linux only; "
        "Morgan's memory commands and MCP server work on this platform without it"
    ) from exc

__all__ = ["fcntl"]
