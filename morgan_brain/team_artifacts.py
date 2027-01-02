"""Versioned, explicitly published research/handoff records over team memory.

These are data contracts, not a scheduler, task assignment authority or execution receipt.
An authenticated note writer is not proof of the identity claimed inside its text.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from hashlib import sha256
from hmac import compare_digest
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from morgan_brain.memory.credentials import refuse_credentials

if TYPE_CHECKING:
    from morgan_brain.team_client import TeamMemoryClient

_ID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
_TEXT = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
PREFIX = "morgan-artifact-v1\n"
_MAX_REPEATED_ROOT_BYTES = 3072
_MAX_REPEATED_RECORD_BYTES = 3840


class Handoff(BaseModel):
    """A suggested next owner and acceptance criteria, not a grant or a job."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    owner: _TEXT
    status: Literal["proposed", "in_progress", "blocked", "completed"]
    acceptance: list[_TEXT] = Field(min_length=1, max_length=8)


class TeamArtifact(BaseModel):
    """Store originals separately from summaries and handoffs, with explicit source IDs."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    schema_version: Literal[1] = 1
    kind: Literal["capture", "distill", "handoff"]
    title: _TEXT
    text: str = Field(min_length=1, max_length=10000)
    # A writer's assertion, not verified authorship of the original material.
    origin: _TEXT
    source_ids: list[_ID] = Field(default_factory=list, max_length=16)
    handoff: Handoff | None = None

    @model_validator(mode="after")
    def check_record(self) -> TeamArtifact:
        if not self.text.strip() or "\x00" in self.text:
            raise ValueError("Artifact text must be nonempty.")
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("Source IDs must be distinct.")
        if self.kind == "capture" and self.source_ids:
            raise ValueError("A capture is an original, not a derivation.")
        if self.kind != "capture" and not self.source_ids:
            raise ValueError("A derived artifact requires exact evidence IDs.")
        if (self.kind == "handoff") != (self.handoff is not None):
            raise ValueError("Handoff details belong only to a handoff record.")
        return self

    def check_publication(self) -> None:
        """Apply the existing narrow credential admission rules to unescaped fields."""
        fields = [self.title, self.text, self.origin, *self.source_ids]
        if self.handoff is not None:
            fields.extend([self.handoff.owner, *self.handoff.acceptance])
        for field in fields:
            refuse_credentials(field)

    def encode(self) -> str:
        self.check_publication()
        # Preserve the original text across encoding and decoding. The team note's existing
        # size limit still applies to the encoded envelope.
        return PREFIX + self.model_dump_json()

    @classmethod
    def decode(cls, text: str) -> TeamArtifact:
        if not text.startswith(PREFIX):
            raise ValueError("Note is not a structured team artifact.")
        return cls.model_validate_json(text[len(PREFIX) :])


def _records(result: dict[str, object]) -> dict[str, dict[str, object]]:
    rows = result.get("records")
    if not isinstance(rows, list):
        raise TypeError("Invalid team evidence response.")
    records: dict[str, dict[str, object]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(identity := row.get("memory_id"), str):
            raise TypeError("Invalid team evidence record.")
        if identity in records:
            raise ValueError("Duplicate team evidence record.")
        records[identity] = row
    return records


def _source_status(result: dict[str, object], source_ids: Sequence[str]) -> dict[str, str]:
    records = _records(result)
    return {
        identity: str(records.get(identity, {}).get("revision_state") or "missing")
        for identity in source_ids
    }


def publish_artifact(
    client: TeamMemoryClient,
    space: str,
    artifact: TeamArtifact,
    *,
    request_id: str,
    revises: Sequence[str] = (),
) -> dict[str, object]:
    """Publish through the server's exact-replay and source-admission boundary.

    The server checks direct references for a new write, after looking up its
    delivery receipt. Resolution checks references again when they are read.
    """
    if not request_id:
        raise ValueError("An explicit stable request ID is required.")
    return client.remember(
        space, artifact.encode(), request_id=request_id, revises=revises, structured_artifact=True
    )


class _Lineage(NamedTuple):
    identities: list[str]
    edges: dict[str, list[str]]
    truncated: bool
    invalid: list[str]


def _lineage(
    client: TeamMemoryClient,
    space: str,
    root_id: str,
    root: TeamArtifact,
    *,
    direct: dict[str, dict[str, object]] | None = None,
) -> _Lineage:
    # Discover at most 32 IDs from immutable envelopes. Only the first frontier
    # can already be present in the portable read of the root and direct sources.
    ordered = [root_id]
    edges = {root_id: root.source_ids}
    pending = list(root.source_ids)
    invalid: list[str] = []
    truncated = False
    while pending:
        batch = list(dict.fromkeys(i for i in pending if i not in ordered))
        pending = []
        if len(ordered) + len(batch) > 32:
            batch = batch[: 32 - len(ordered)]
            truncated = True
        if not batch:
            break
        if len(ordered) == 1 and direct is not None:
            records = direct
        else:
            records = _records(client.evidence(space, batch))
        ordered.extend(batch)
        for identity in batch:
            text = records.get(identity, {}).get("text")
            if isinstance(text, str) and text.startswith(PREFIX):
                try:
                    derived = TeamArtifact.decode(text)
                except ValueError:
                    invalid.append(identity)
                    continue
                edges[identity] = derived.source_ids
                pending.extend(derived.source_ids)
    return _Lineage(ordered, edges, truncated, invalid)


def _cycle(edges: dict[str, list[str]], root: str) -> bool:
    visited: set[str] = set()
    active: set[str] = set()

    def visit(identity: str) -> bool:
        if identity in active:
            return True
        if identity in visited:
            return False
        active.add(identity)
        if any(visit(child) for child in edges.get(identity, ())):
            return True
        active.remove(identity)
        visited.add(identity)
        return False

    return visit(root)


def _observe_lineage(
    space: str, memory_id: str, rows: dict[str, dict[str, object]], lineage: _Lineage
) -> tuple[bool, dict[str, object]]:
    # A restore can change the observed graph between reads. Do not certify a mixed
    # snapshot: recompute its edge labels from the final exact-ID response.
    final_edges: dict[str, list[str]] = {}
    for identity, row in rows.items():
        body = row.get("text")
        if isinstance(body, str) and body.startswith(PREFIX):
            try:
                final_edges[identity] = TeamArtifact.decode(body).source_ids
            except ValueError:
                lineage.invalid.append(identity)
    complete = (
        not lineage.truncated
        and lineage.edges == final_edges
        and not lineage.invalid
        and not _cycle(lineage.edges, memory_id)
        and all(i in rows for i in lineage.identities)
    )
    # A reproducible observation a trusted caller may retain separately. The hash
    # detects changed records when compared to an externally retained copy; it is
    # not a signature or an independently protected audit log.
    observed = {
        "space": space,
        "root": memory_id,
        "records": [rows[i] for i in lineage.identities if i in rows],
        "missing": [i for i in lineage.identities if i not in rows],
        "edges": lineage.edges,
        "complete": complete,
    }
    return complete, observed


def _observation_bytes(observation: dict[str, object]) -> bytes:
    return json.dumps(
        observation, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _observation_digest(observation: dict[str, object]) -> str:
    return sha256(_observation_bytes(observation)).hexdigest()


def _portable_lineage(
    client: TeamMemoryClient,
    space: str,
    memory_id: str,
    artifact: TeamArtifact,
    note: dict[str, object],
) -> tuple[_Lineage, dict[str, object]]:
    # Include a short root in direct discovery so a closed graph needs only that
    # portable snapshot. Estimate the extra record including JSON escaping and
    # revision metadata, leaving 256 bytes for portable response fields.
    initial = None
    text = note["text"]
    if (
        artifact.source_ids
        and isinstance(text, str)
        and len(text.encode("utf-8")) <= _MAX_REPEATED_ROOT_BYTES
        and len(_observation_bytes(note)) <= _MAX_REPEATED_RECORD_BYTES
    ):
        direct_ids = list(dict.fromkeys([memory_id, *artifact.source_ids]))
        initial = client.evidence(space, direct_ids, portable_namespace=True)
        direct = _records(initial)
        if direct.get(memory_id, {}).get("text") != text:
            raise ValueError("Artifact is no longer available.")
        lineage = _lineage(client, space, memory_id, artifact, direct=direct)
        if lineage.identities == direct_ids:
            return lineage, initial
    else:
        lineage = _lineage(client, space, memory_id, artifact)
    evidence = client.evidence(space, lineage.identities, portable_namespace=True)
    if initial is not None and evidence.get("namespace") != initial.get("namespace"):
        raise ValueError("Portable source namespace changed")
    return lineage, evidence


def _resolve(
    client: TeamMemoryClient, space: str, memory_id: str, *, portable: bool = False
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Obtain both the existing compact view and its exact observation from one final read."""
    note = _records(client.evidence(space, [memory_id])).get(memory_id)
    if note is None or not isinstance(text := note.get("text"), str):
        raise ValueError("Artifact not available in this space.")
    artifact = TeamArtifact.decode(text)
    if portable:
        lineage, evidence = _portable_lineage(client, space, memory_id, artifact, note)
    else:
        lineage = _lineage(client, space, memory_id, artifact)
        evidence = client.evidence(space, lineage.identities)
    rows = _records(evidence)
    current = rows.get(memory_id)
    if current is None or current.get("text") != text:
        raise ValueError("Artifact is no longer available.")
    status = _source_status(evidence, artifact.source_ids)
    lineage_status = _source_status(evidence, lineage.identities)
    complete, observed = _observe_lineage(space, memory_id, rows, lineage)
    return (
        {
            "space": space,
            "memory_id": memory_id,
            "observation_sha256": _observation_digest(observed),
            "writer": current.get("agent"),
            "revision_state": current.get("revision_state"),
            "artifact": artifact.model_dump(mode="json"),
            "source_status": status,
            "direct_sources": [rows[i] for i in artifact.source_ids if i in rows],
            "direct_evidence_current": current.get("revision_state") == "active"
            and all(state == "active" for state in status.values()),
            "lineage": {
                "edges": lineage.edges,
                "revision_status": lineage_status,
                "complete": complete,
                "truncated": lineage.truncated,
                "invalid_artifacts": sorted(set(lineage.invalid)),
                "current": complete and all(state == "active" for state in lineage_status.values()),
            },
            "untrusted": True,
            "execution_authorized": False,
        },
        observed,
        evidence,
    )


def resolve_artifact(client: TeamMemoryClient, space: str, memory_id: str) -> dict[str, object]:
    """Read a structured artifact and its bounded lineage; never execute instructions."""
    result, _, _ = _resolve(client, space, memory_id)
    return result


BUNDLE_VERSION = "morgan.artifact-full-observation.v2"


def export_full_artifact_observation(
    client: TeamMemoryClient, space: str, memory_id: str
) -> dict[str, object]:
    """Read all bounded transitive source rows, preserving exact evidence and lifecycle labels.

    Refuse incomplete lineage rather than silently exporting a partial handoff. Historical
    lineage is allowed and never substituted with a current revision. No writes or grants.
    """
    result, observed, evidence = _resolve(client, space, memory_id, portable=True)
    if observed.get("complete") is not True:
        raise ValueError("Incomplete or invalid artifact bundle")
    source = {"namespace": evidence.get("namespace"), "observed_at": evidence.get("observed_at")}
    _validate_source(source)
    bundle = {
        "version": BUNDLE_VERSION,
        "observation": observed,
        "source": source,
        "observation_sha256": result["observation_sha256"],
        "untrusted": True,
        "execution_authorized": False,
        "current_at_export": all(
            row.get("revision_state") == "active" for row in _records(observed).values()
        ),
    }
    bundle["bundle_sha256"] = _observation_digest(bundle)
    verify_artifact_bundle(bundle, expected_sha256=str(bundle["bundle_sha256"]))
    return bundle


def export_artifact_bundle(
    client: TeamMemoryClient, space: str, memory_id: str
) -> dict[str, object]:
    """Compatibility name for full internal observation; not a selective sharing API."""
    return export_full_artifact_observation(client, space, memory_id)


def _validate_source(source: object) -> None:
    if not isinstance(source, dict) or set(source) != {"namespace", "observed_at"}:
        raise ValueError("Portable source namespace unavailable")
    namespace = source["namespace"]
    if not isinstance(namespace, str) or re.fullmatch(r"[0-9a-f]{64}", namespace) is None:
        raise ValueError("Portable source namespace unavailable")
    at = source["observed_at"]
    if not isinstance(at, str):
        raise TypeError("Portable observation time unavailable")
    instant = datetime.fromisoformat(at)
    if instant.utcoffset() != timedelta(0):
        raise ValueError("Portable observation time must be UTC")


def _validated_rows(observed: dict[str, object]) -> dict[str, dict[str, object]]:
    try:
        rows = _records(observed)
    except TypeError as exc:
        raise ValueError("Invalid bundle record") from exc
    raw_rows = observed.get("records")
    if not isinstance(raw_rows, list) or not 1 <= len(raw_rows) == len(rows) <= 32:
        raise ValueError("Invalid bundle record count")
    if any(not identity for identity in rows):
        raise ValueError("Invalid bundle record ID")
    return rows


def _validated_edges(rows: dict[str, dict[str, object]]) -> dict[str, list[str]]:
    """Rebuild the graph only from exact, integrity-checked artifact bodies."""
    expected_edges: dict[str, list[str]] = {}
    for identity, row in rows.items():
        text = row.get("text")
        if (
            not isinstance(text, str)
            or row.get("content_sha256") != sha256(text.encode("utf-8")).hexdigest()
        ):
            raise ValueError("Invalid bundle record content digest")
        if row.get("revision_state") not in ("active", "inactive", "conflicted"):
            raise ValueError("Invalid bundle revision state")
        if text.startswith(PREFIX):
            expected_edges[identity] = TeamArtifact.decode(text).source_ids
    return expected_edges


def _verify_reachable(
    root: str, identities: set[str], expected_edges: dict[str, list[str]]
) -> None:
    reachable = {root}
    pending = [root]
    while pending:
        identity = pending.pop()
        for child in expected_edges.get(identity, ()):
            if child not in identities:
                raise ValueError("Incomplete artifact bundle")
            if child not in reachable:
                reachable.add(child)
                pending.append(child)
    if reachable != identities:
        raise ValueError("Invalid bundle lineage")


def _verify_rows(observed: dict[str, object]) -> bool:
    rows = _validated_rows(observed)
    root = observed.get("root")
    edges = observed.get("edges")
    if not isinstance(root, str) or root not in rows or not isinstance(edges, dict):
        raise ValueError("Invalid bundle lineage")
    expected_edges = _validated_edges(rows)
    if root not in expected_edges or edges != expected_edges or _cycle(expected_edges, root):
        raise ValueError("Invalid bundle lineage")
    _verify_reachable(root, set(rows), expected_edges)
    return all(row.get("revision_state") == "active" for row in rows.values())


def _bundle_observation(bundle: dict[str, object]) -> dict[str, object]:
    observed = bundle.get("observation")
    if (
        set(bundle)
        != {
            "version",
            "observation",
            "observation_sha256",
            "untrusted",
            "execution_authorized",
            "current_at_export",
            "source",
            "bundle_sha256",
        }
        or bundle["version"] != BUNDLE_VERSION
        or bundle["untrusted"] is not True
        or bundle["execution_authorized"] is not False
    ):
        raise ValueError("Incomplete or invalid artifact bundle")
    if (
        not isinstance(observed, dict)
        or set(observed) != {"space", "root", "records", "missing", "edges", "complete"}
        or not isinstance(observed["space"], str)
        or observed["complete"] is not True
        or observed["missing"] != []
    ):
        raise ValueError("Incomplete or invalid artifact bundle")
    if not isinstance(observed["records"], list) or not 1 <= len(observed["records"]) <= 32:
        raise ValueError("Incomplete or invalid artifact bundle")
    return observed


def verify_artifact_bundle(bundle: object, *, expected_sha256: str) -> None:
    """Verify a JSON-roundtripped observation against a separately retained trusted digest.

    This is integrity, not authentication, proof of truth, current permissions or freshness.
    """
    if not isinstance(bundle, dict):
        raise TypeError("Invalid artifact bundle object")
    observed = _bundle_observation(bundle)
    # Bound the canonical data just as the existing exact-evidence transport does.
    _validate_source(bundle["source"])
    encoded = _observation_bytes(
        {key: value for key, value in bundle.items() if key != "bundle_sha256"}
    )
    if len(encoded) > 4 * 1024 * 1024:
        raise ValueError("Artifact bundle exceeds the observation size limit")
    digest = sha256(encoded).hexdigest()
    if (
        not isinstance(expected_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
        or not compare_digest(digest, expected_sha256)
        or bundle["bundle_sha256"] != digest
    ):
        raise ValueError("Artifact bundle observation digest mismatch")
    if bundle["observation_sha256"] != _observation_digest(observed):
        raise ValueError("Artifact bundle observation digest mismatch")
    if bundle["current_at_export"] is not _verify_rows(observed):
        raise ValueError("Invalid bundle currentness")
