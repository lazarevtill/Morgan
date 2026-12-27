"""Private, selective preview of a verified internal artifact observation.

A projection is data, not a share permit or a cross-space import. A separately trusted anchor
is required for previously retained observations; a fresh preview uses the authorized service.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from hashlib import sha256
from hmac import compare_digest
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from morgan_brain.team_artifacts import export_full_artifact_observation, verify_artifact_bundle
from morgan_brain.team_client import TeamMemoryClient

_ID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
_SHA = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
_STATE = Literal["active", "inactive", "conflicted"]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class ContextOrigin(_Strict):
    namespace: _SHA
    observed_at: str

    @model_validator(mode="after")
    def utc_cutoff(self) -> ContextOrigin:
        if datetime.fromisoformat(self.observed_at).utcoffset() != timedelta(0):
            raise ValueError("Expected UTC observation cutoff")
        return self


class ContextReference(_Strict):
    memory_id: _ID
    revision_state: _STATE
    disclosure: Literal["included", "withheld"]


class ContextContent(_Strict):
    memory_id: _ID
    text: str = Field(min_length=1, max_length=16000)
    content_sha256: _SHA

    @model_validator(mode="after")
    def exact_text(self) -> ContextContent:
        if sha256(self.text.encode("utf-8")).hexdigest() != self.content_sha256:
            raise ValueError("Context content digest mismatch")
        return self


class ContextPreview(_Strict):
    version: Literal["morgan.context-preview.v1"] = "morgan.context-preview.v1"
    source: ContextOrigin
    root_id: _ID
    full_bundle_sha256: _SHA
    current_at_export: bool
    references: list[ContextReference] = Field(min_length=1, max_length=32)
    included: list[ContextContent] = Field(min_length=1, max_length=32)
    source_graph_complete: Literal[True] = True
    transfer_authorized: Literal[False] = False
    execution_authorized: Literal[False] = False
    untrusted: Literal[True] = True
    preview_sha256: _SHA

    @model_validator(mode="after")
    def exact_selection(self) -> ContextPreview:
        ids = [ref.memory_id for ref in self.references]
        included_ids = [item.memory_id for item in self.included]
        declared_ids = [ref.memory_id for ref in self.references if ref.disclosure == "included"]
        if len(ids) != len(set(ids)) or ids[0] != self.root_id:
            raise ValueError("Invalid context references")
        if included_ids != declared_ids or included_ids[0] != self.root_id:
            raise ValueError("Invalid context content selection")
        current = all(ref.revision_state == "active" for ref in self.references)
        if self.current_at_export is not current:
            raise ValueError("Invalid context currentness")
        return self


def _digest(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    if len(encoded) > 4 * 1024 * 1024:
        raise ValueError("Context preview exceeds size limit")
    return sha256(encoded).hexdigest()


def _selection(selected_ids: Sequence[str], *, root: str, available: set[str]) -> set[str]:
    if isinstance(selected_ids, (str, bytes)) or len(selected_ids) > 31:
        raise ValueError("Invalid context selection")
    if any(not isinstance(identity, str) for identity in selected_ids):
        raise ValueError("Invalid context selection")
    selected = set(selected_ids)
    if len(selected) != len(selected_ids) or root in selected:
        raise ValueError("Duplicate or root ID in context selection")
    if not selected.issubset(available):
        raise ValueError("Unknown context selection ID")
    return selected | {root}


def _project(
    rows: list[dict[str, object]], selected: set[str]
) -> tuple[list[ContextReference], list[ContextContent]]:
    references: list[ContextReference] = []
    included: list[ContextContent] = []
    for row in rows:
        identity = str(row["memory_id"])
        disclose = identity in selected
        references.append(
            ContextReference.model_validate(
                {
                    "memory_id": identity,
                    "revision_state": row["revision_state"],
                    "disclosure": "included" if disclose else "withheld",
                }
            )
        )
        if disclose:
            included.append(
                ContextContent.model_validate(
                    {
                        "memory_id": identity,
                        "text": row["text"],
                        "content_sha256": row["content_sha256"],
                    }
                )
            )
    return references, included


def project_artifact_context(
    full: dict[str, object],
    *,
    expected_sha256: str,
    expected_namespace: str,
    selected_ids: Sequence[str] = (),
) -> dict[str, object]:
    """Project a retained, independently anchored full observation without issuing writes.

    Both trusted inputs must originate independently of the candidate bundle. The verifier
    cannot determine whether a caller obtained them from a trusted channel. The result is a
    private preview, not approval to share with a recipient.
    """
    verify_artifact_bundle(full, expected_sha256=expected_sha256)
    source = ContextOrigin.model_validate(full["source"])
    if source.namespace != expected_namespace:
        raise ValueError("Context source namespace mismatch")
    observation = full["observation"]
    # The full observation verifier has checked graph closure, unique rows and all hashes.
    if not isinstance(observation, dict):
        raise TypeError("Invalid full observation")
    rows = observation["records"]
    root = observation["root"]
    selected = _selection(selected_ids, root=root, available={row["memory_id"] for row in rows})
    references, included = _project(rows, selected)
    body = {
        "version": "morgan.context-preview.v1",
        "source": source.model_dump(mode="json"),
        "root_id": root,
        "full_bundle_sha256": expected_sha256,
        "current_at_export": full["current_at_export"],
        "references": [ref.model_dump(mode="json") for ref in references],
        "included": [item.model_dump(mode="json") for item in included],
        "source_graph_complete": True,
        "transfer_authorized": False,
        "execution_authorized": False,
        "untrusted": True,
    }
    body["preview_sha256"] = _digest(body)
    return ContextPreview.model_validate(body).model_dump(mode="json")


def preview_artifact_context(
    client: TeamMemoryClient,
    space: str,
    memory_id: str,
    *,
    selected_ids: Sequence[str] = (),
) -> dict[str, object]:
    """Obtain a fresh authorized observation and prepare a private root-only preview by default."""
    full = export_full_artifact_observation(client, space, memory_id)
    # Fresh authenticated service read; do not accept a caller-asserted origin or digest.
    source = ContextOrigin.model_validate(full["source"])
    return project_artifact_context(
        full,
        expected_sha256=str(full["bundle_sha256"]),
        expected_namespace=source.namespace,
        selected_ids=selected_ids,
    )


def verify_context_preview(
    preview: object, *, expected_sha256: str, expected_namespace: str
) -> None:
    """Verify a private preview relative to a separately trusted digest and source namespace."""
    validated = ContextPreview.model_validate(preview)
    if validated.source.namespace != expected_namespace:
        raise ValueError("Context source namespace mismatch")
    # Require explicit fields even where model defaults help trusted construction.
    body = validated.model_dump(mode="json", exclude={"preview_sha256"})
    if not isinstance(preview, dict) or set(preview) != set(body) | {"preview_sha256"}:
        raise ValueError("Invalid context preview fields")
    raw_body = {key: value for key, value in preview.items() if key != "preview_sha256"}
    digest = _digest(raw_body)
    if digest != _digest(body):
        raise ValueError("Noncanonical context preview fields")
    if (
        not isinstance(expected_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
        or digest != validated.preview_sha256
        or not compare_digest(digest, expected_sha256)
    ):
        raise ValueError("Context preview digest mismatch")


def revalidate_context_preview(
    client: TeamMemoryClient,
    space: str,
    preview: object,
    *,
    expected_sha256: str,
    expected_namespace: str,
) -> dict[str, object]:
    """Reread the same private selection at its authorized source, never transfer it.

    Reject stale or changed context rather than substituting newer revisions. The caller
    retains fresh anchors separately; a successful observation is not a delivery or access
    lease, nor proof of the withheld bytes that the original preview did not contain.
    """
    verify_context_preview(
        preview, expected_sha256=expected_sha256, expected_namespace=expected_namespace
    )
    original = ContextPreview.model_validate(preview)
    if not original.current_at_export:
        raise ValueError("Context preview was not current")
    result = preview_artifact_context(
        client,
        space,
        original.root_id,
        selected_ids=[item.memory_id for item in original.included[1:]],
    )
    fresh = ContextPreview.model_validate(result)
    verify_context_preview(
        result, expected_sha256=fresh.preview_sha256, expected_namespace=expected_namespace
    )
    if (
        not fresh.current_at_export
        or fresh.root_id != original.root_id
        or fresh.references != original.references
        or fresh.included != original.included
        or datetime.fromisoformat(fresh.source.observed_at)
        < datetime.fromisoformat(original.source.observed_at)
    ):
        raise ValueError("Context preview no longer matches current evidence")
    return result
