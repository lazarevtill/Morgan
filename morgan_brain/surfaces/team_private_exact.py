"""Internal exact-only ASGI experiment; not a configurable production server.

The operator supplies independent retained anchors and authority paths. No other
team route is exposed. Do not run concurrently with the legacy server or operator
restore/write commands; stop/drain serving before changing authority or content.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from morgan_brain.memory.gate import EvidenceResult
from morgan_brain.surfaces.team_memory import (
    TeamMemory,
    _agent,
    _body,
    _evidence_body,
    _LargeBody,
    _note,
    _reply,
)
from morgan_brain.team_withdrawal import WithdrawalAnchor, WithdrawalAuthority, WithdrawalConflict
from morgan_brain.team_withdrawal_fence import LocalExactRead, local_exact_render


@dataclass(frozen=True)
class ExactBinding:
    authority_path: Path
    expected: WithdrawalAnchor


def _render(result: EvidenceResult) -> JSONResponse:
    return _reply(
        200,
        {
            "space": result.project,
            "records": [
                _note(row)
                | {
                    "content_sha256": sha256(row.content.encode("utf-8")).hexdigest(),
                    "recorded_at": row.recorded_at.isoformat() if row.recorded_at else None,
                    "revision_root_id": row.revision_root_id,
                    "revision_state": row.revision_state,
                    "eligible_leaf_ids": row.eligible_leaf_ids,
                    "eligible_leaf_count": row.eligible_leaf_count,
                    "revision_truncated": row.revision_truncated,
                }
                for row in result.records
            ],
            "missing_ids": result.missing_ids,
        },
    )


class _ExactRoutes:
    def __init__(self, service: TeamMemory, bindings: Mapping[str, ExactBinding]) -> None:
        self.service = service
        if set(bindings) != service.spaces:
            raise WithdrawalConflict("Exact-only deployment requires bindings for every space.")
        if any(
            binding.authority_path.resolve().is_relative_to(service.storage.root.resolve())
            for binding in bindings.values()
        ):
            raise WithdrawalConflict("Exact authority must be outside the content directory.")
        # Copy the independently supplied expected anchors; no authority fallback from content.
        self.bindings = {
            space: ExactBinding(
                binding.authority_path, WithdrawalAnchor.model_validate(binding.expected)
            )
            for space, binding in bindings.items()
        }

    async def evidence(self, request: Request) -> JSONResponse:
        agent = _agent(self.service, request)
        if agent is None:
            return _reply(401, {"error": "authentication_required"})
        space = str(request.path_params["space"])
        if "read" not in agent.grants.get(space, frozenset()) or space not in self.bindings:
            return _reply(403, {"error": "space_access_denied"})
        if (
            request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            != "application/json"
        ):
            return _reply(415, {"error": "json_required"})
        try:
            body = _evidence_body(await _body(request))
        except _LargeBody:
            return _reply(413, {"error": "request_too_large"})
        except (ValidationError, ValueError, RecursionError, ClientDisconnect):
            return _reply(400, {"error": "invalid_request"})
        binding = self.bindings[space]
        try:
            authority = WithdrawalAuthority(binding.authority_path, binding.expected.scope)
            try:
                # Construct response bytes inside the fence, but never await transport here.
                response = await local_exact_render(
                    self.service.storage,
                    LocalExactRead(space, tuple(body.ids), body.cutoff()),
                    authority,
                    binding.expected,
                    _render,
                )
            finally:
                authority.close()
        except WithdrawalConflict:
            return _reply(503, {"error": "exact_evidence_unavailable"})
        return response


def build_private_exact_app(
    service: TeamMemory, *, bindings: Mapping[str, ExactBinding]
) -> Starlette:
    """Build a private experimental app, not exposed by the ordinary CLI/service factory."""
    routes = _ExactRoutes(service, bindings)
    app = Starlette(
        routes=[Route("/v1/spaces/{space}/evidence", routes.evidence, methods=["POST"])]
    )
    app.router.redirect_slashes = False
    return app
