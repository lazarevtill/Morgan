"""Client for the opt-in team-memory API; no Slack API calls or background capture."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.client import HTTPException, HTTPMessage
from pathlib import Path
from typing import IO, cast
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

_SPACE = re.compile(r"[a-z][a-z0-9-]{0,47}")
_MAX_RESPONSE = 2 * 1024 * 1024
# 32 bounded notes plus worst-case JSON escaping and revision metadata.
_MAX_EVIDENCE_RESPONSE = 4 * 1024 * 1024
_MAX_BODY = 64 * 1024
# Explicit loopback names only; not "localhost", which may resolve unexpectedly.
_LOOPBACK = frozenset({"127.0.0.1", "::1"})


class TeamMemoryRequestError(RuntimeError):
    """The server rejected a call or did not produce a usable response."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class SlackMemoryAccessDenied(PermissionError):
    """The authenticated Slack context is not provisioned for team memory."""


class _NoRedirects(HTTPRedirectHandler):
    def http_error_302(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage
    ) -> None:
        # Do not parse Location, and never replay the token or body elsewhere.
        raise HTTPError(req.full_url, code, msg, headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _server_url(base_url: str) -> str:
    if not base_url or any(ord(char) <= 32 or ord(char) == 127 for char in base_url):
        raise ValueError("Team memory URL must be a configured HTTPS origin.")
    try:
        parts = urlsplit(base_url)
        # urllib accepts malformed port values lazily.
        port = parts.port
    except ValueError:
        raise ValueError("Invalid team memory server origin.") from None
    if not parts.hostname or parts.username is not None or parts.password is not None:
        raise ValueError("Team memory URL must be an origin without credentials or a path.")
    if parts.path not in {"", "/"} or "?" in base_url or "#" in base_url:
        raise ValueError("Team memory URL must be an origin without credentials or a path.")
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in _LOOPBACK):
        raise ValueError("Team memory requires HTTPS except on literal loopback.")
    if port is not None and not 1 <= port <= 65_535:
        raise ValueError("Team memory URL port is out of range.")
    return base_url.rstrip("/")


def _space_id(space: str) -> str:
    if not isinstance(space, str) or _SPACE.fullmatch(space) is None:
        raise ValueError("Invalid team memory space.")
    return space


class TeamMemoryClient:
    """Synchronous client intended for a trusted process, never for model tools to configure."""

    def __init__(self, base_url: str, token: str, *, timeout: float = 10.0) -> None:
        self._base_url = _server_url(base_url)
        if not token or any(not 33 <= ord(char) <= 126 for char in token):
            raise ValueError("Missing or invalid team memory token.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Team memory timeout must be positive and finite.")
        self._token = token
        self._timeout = timeout
        # Don't route private memory or service credentials via shell proxy settings.
        self._opener = build_opener(ProxyHandler({}), _NoRedirects())

    def remember(
        self,
        space: str,
        text: str,
        *,
        request_id: str | None = None,
        revises: Sequence[str] = (),
        effective_at: str | None = None,
        structured_artifact: bool = False,
    ) -> dict[str, object]:
        """Add text to an explicitly named space with the configured agent identity.

        *revises* names notes of the space that the text replaces in later recalls.
        *effective_at* is the ISO time, with a zone, from which a reviewed older note holds.
        """
        body: dict[str, object] = {"text": text}
        if request_id is not None:
            body["request_id"] = request_id
        if revises:
            body["revises"] = list(revises)
        if effective_at is not None:
            body["effective_at"] = effective_at
        if structured_artifact:
            body["structured_artifact"] = True
        return self._request(f"/{_space_id(space)}/remember", body)

    def recall(
        self, space: str, query: str, *, limit: int | None = None, as_of: str | None = None
    ) -> dict[str, object]:
        """Search only the explicitly named space.

        With *as_of*, an ISO time with a zone: the notes in force then, and handbook sections
        only of documents whose decision metadata proves they were. The rest is counted in
        ``handbook.withheld_documents``.
        """
        body: dict[str, object] = {"query": query}
        if limit is not None:
            body["limit"] = limit
        if as_of is not None:
            body["as_of"] = as_of
        return self._request(f"/{_space_id(space)}/recall", body)

    def evidence(
        self,
        space: str,
        ids: Sequence[str],
        *,
        as_of: str | None = None,
        portable_namespace: bool = False,
    ) -> dict[str, object]:
        """Resolve exact note IDs, including earlier revisions, in one authorized space."""
        body: dict[str, object] = {"ids": list(ids)}
        if portable_namespace:
            body["portable_namespace"] = True
        if as_of is not None:
            body["as_of"] = as_of
        return self._request(
            f"/{_space_id(space)}/evidence", body, max_response=_MAX_EVIDENCE_RESPONSE
        )

    def decisions(self, space: str, *, limit: int | None = None) -> dict[str, object]:
        """The newest decisions of the space's handbook, by effective date."""
        return self._request(
            f"/{_space_id(space)}/decisions", {} if limit is None else {"limit": limit}
        )

    def catalog(self) -> dict[str, object]:
        """Discover authorized source classes without loading any source content."""
        return self._request("/catalog", None)

    def spaces(self) -> dict[str, object]:
        """List the spaces this agent may use and what it may do in each."""
        return self._request("", None)

    def _request(
        self, path: str, payload: dict[str, object] | None, *, max_response: int = _MAX_RESPONSE
    ) -> dict[str, object]:
        body = (
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        )
        if body is not None and len(body) > _MAX_BODY:
            raise ValueError("Team memory request is too large.")
        url = f"{self._base_url}/v1/spaces{path}"
        # _server_url allows HTTPS and explicit developer loopback HTTP only.
        req = Request(  # noqa: S310
            url,
            data=body,
            method="GET" if body is None else "POST",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as response:
                data = response.read(max_response + 1)
        except HTTPError as exc:
            exc.close()
            # A server can include credentials or memory in the error body. Don't echo it
            # or chain an error exposing the endpoint to this client's user.
            raise TeamMemoryRequestError(
                f"Team memory server returned HTTP {exc.code}.", status=exc.code
            ) from None
        except (OSError, HTTPException):
            raise TeamMemoryRequestError("Could not reach the team memory server.") from None
        if len(data) > max_response:
            raise TeamMemoryRequestError("Team memory response is too large.")
        try:
            value = json.loads(data)
        except (ValueError, RecursionError):
            raise TeamMemoryRequestError("Team memory server returned invalid JSON.") from None
        if not isinstance(value, dict):
            raise TeamMemoryRequestError("Team memory server returned an unexpected response.")
        return cast(dict[str, object], value)


def client_from_env(env: Mapping[str, str]) -> TeamMemoryClient:
    """The agent of ``MORGAN_TEAM_TOKEN``, or of the private file ``MORGAN_TEAM_TOKEN_FILE``."""
    token = env.get("MORGAN_TEAM_TOKEN", "")
    if not token and (path := env.get("MORGAN_TEAM_TOKEN_FILE")):
        token = _token_file(Path(path))
    return TeamMemoryClient(env.get("MORGAN_TEAM_URL", ""), token)


def _token_file(path: Path) -> str:
    with path.open(encoding="utf-8") as source:
        # Windows keeps access in ACLs, which these bits do not show.
        if os.name == "posix" and os.fstat(source.fileno()).st_mode & 0o077:
            raise ValueError("The team memory token file must be readable by its owner only.")
        return source.read(1024).strip()


@dataclass(frozen=True, slots=True)
class VerifiedSlackContext:
    """IDs obtained by the caller from an authenticated Slack invocation.

    Construct this in the upstream adapter after platform authentication and membership checks.
    The type is a trust-boundary marker, not validation of Slack signatures or membership.
    Never construct it from parameters supplied by a user, agent/model, or unverified request.
    """

    workspace_id: str
    channel_id: str
    user_id: str


@dataclass(frozen=True, slots=True)
class SlackSpaceRoute:
    """One explicitly provisioned channel/space rule; an empty user set grants nothing."""

    space: str
    allowed_users: frozenset[str]

    def __post_init__(self) -> None:
        _space_id(self.space)
        object.__setattr__(self, "allowed_users", frozenset(self.allowed_users))


class SlackMemoryBridge:
    """Use from explicit Slack agent tools, not message observers or conversation history.

    Construct one bridge with the serving agent's own restricted token and trusted routes.
    Only a verified, allowlisted workspace/channel/user can select a route. The Slack
    adapter must return reads only to the authorized requester, never post them to the
    channel by default. Backend permissions remain independently enforced.
    """

    def __init__(
        self,
        client: TeamMemoryClient,
        routes: Mapping[tuple[str, str], SlackSpaceRoute],
    ) -> None:
        self._client = client
        self._routes = dict(routes)

    def _space(self, context: VerifiedSlackContext) -> str:
        route = self._routes.get((context.workspace_id, context.channel_id))
        if route is None or not context.user_id or context.user_id not in route.allowed_users:
            raise SlackMemoryAccessDenied("Slack context is not authorized for team memory.")
        return route.space

    def remember(
        self,
        context: VerifiedSlackContext,
        text: str,
        *,
        request_id: str | None = None,
        revises: Sequence[str] = (),
    ) -> dict[str, object]:
        return self._client.remember(
            self._space(context), text, request_id=request_id, revises=revises
        )

    def recall(
        self,
        context: VerifiedSlackContext,
        query: str,
        *,
        limit: int | None = None,
        as_of: str | None = None,
    ) -> dict[str, object]:
        return self._client.recall(self._space(context), query, limit=limit, as_of=as_of)


def _read_cli_input() -> str:
    raw = sys.stdin.buffer.read(_MAX_BODY + 1)
    if len(raw) > _MAX_BODY:
        raise ValueError("Team memory input is too large.")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("Team memory input must be UTF-8.") from None


def _run_action(client: TeamMemoryClient, args: argparse.Namespace) -> dict[str, object]:
    if args.action == "spaces":
        return client.spaces()
    if args.action == "decisions":
        return client.decisions(args.space, limit=args.limit)
    if args.action == "evidence":
        return client.evidence(
            args.space, args.ids, as_of=args.as_of, portable_namespace=args.portable_namespace
        )
    if args.action == "remember":
        return client.remember(
            args.space,
            _read_cli_input(),
            request_id=args.request_id,
            revises=args.revises,
            effective_at=args.effective_at,
        )
    return client.recall(args.space, _read_cli_input(), limit=args.limit, as_of=args.as_of)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one local agent operation. Provide UTF-8 input on stdin, not the command line."""
    parser = argparse.ArgumentParser(
        description="Access Morgan team memory (MORGAN_TEAM_URL and MORGAN_TEAM_TOKEN "
        "or MORGAN_TEAM_TOKEN_FILE)."
    )
    parser.add_argument("--space", help="required by every action but spaces")
    actions = parser.add_subparsers(dest="action", required=True)
    remember = actions.add_parser("remember")
    remember.add_argument("--request-id")
    remember.add_argument(
        "--revises", action="append", default=[], metavar="MEMORY_ID", help="repeatable"
    )
    remember.add_argument("--effective-at", metavar="ISO_TIME")
    evidence = actions.add_parser("evidence")
    evidence.add_argument("ids", nargs="+", metavar="MEMORY_ID")
    evidence_time = evidence.add_mutually_exclusive_group()
    evidence_time.add_argument("--as-of", metavar="ISO_TIME")
    evidence_time.add_argument(
        "--portable-namespace",
        action="store_true",
        help="Include a verified namespace and server UTC cutoff for a current observation.",
    )
    decisions = actions.add_parser("decisions")
    decisions.add_argument("--limit", type=int)
    recall = actions.add_parser("recall")
    recall.add_argument("--limit", type=int)
    recall.add_argument("--as-of", metavar="ISO_TIME")
    actions.add_parser("spaces")
    args = parser.parse_args(argv)
    if args.space is None and args.action != "spaces":
        parser.error("--space is required")

    try:
        client = client_from_env(os.environ)
        result = _run_action(client, args)
    except (ValueError, TeamMemoryRequestError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError:
        print("Error: Cannot read the team memory token file.", file=sys.stderr)
        return 1
    # ASCII-escaped JSON remains valid even if the caller's terminal is not UTF-8.
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
