"""Opt-in team memory. No shared credential, ambient personal settings, or legacy routes."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import os
import secrets
import signal
import sqlite3
import sys
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Annotated, Any
from uuid import uuid4

import structlog
import uvicorn
from pydantic import (
    Field,
    StringConstraints,
    ValidationError,
)
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from morgan_brain.composition import MemoryContext, build_memory_context, open_evidence_context
from morgan_brain.config import Settings
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.credentials import CredentialRefused
from morgan_brain.memory.errors import EvidenceChanged
from morgan_brain.memory.recall.fusion import reciprocal_rank_fusion
from morgan_brain.memory.revisions import RevisionError
from morgan_brain.memory.store import spaces as embedding_spaces
from morgan_brain.memory.store.episodic import EventIdentityConflict
from morgan_brain.memory.store.transactions import read_transaction
from morgan_brain.models import Memory, MemoryQuery, MemorySource, OriginKind, Scope
from morgan_brain.providers.rerank import LocalReranker
from morgan_brain.providers.wire import (
    EmbeddingSpaceMismatch,
    ProviderRefused,
    ProviderReplyInvalid,
    ProviderUnreachable,
)
from morgan_brain.surfaces.team_config import (
    MAX_BODY,
    TOKEN,
    Agent,
    NoteEmbedding,
    Permission,
    Strict,
    agents_of,
    decode,
    read_config,
    reason,
)
from morgan_brain.surfaces.team_models import (
    MAX_EMBEDDING_RESPONSE,
    EmbeddingMode,
    StoreSettings,
    handbook_indexes,
    require_embedding_mode,
    reranker_of,
)
from morgan_brain.surfaces.team_operator import add_commands
from morgan_brain.surfaces.team_operator import run as run_operator
from morgan_brain.surfaces.team_revocations import read_revocations
from morgan_brain.surfaces.team_storage import SpaceRefused, TeamStorage
from morgan_brain.team_artifacts import PREFIX, TeamArtifact
from morgan_brain.team_handbook import (
    RERANK_QUERY_CHARS,
    SEMANTIC_COOLDOWN,
    HandbookEmbedding,
    HandbookIndex,
)

#: The most of a recall that searching notes by meaning may take. Words are searched after it.
NOTE_SEARCH_SECONDS = 2.0
#: Notes the optional reranker reads, and how much of each: about what a 512-token model takes.
RERANKED_NOTES = 15
RERANKED_NOTE_CHARS = 4000
#: Kept back from every recall's model work for the text searches and the reply.
RECALL_MARGIN_SECONDS = 0.25
#: A note recorded this much later than it took effect was given its date by the writer.
BACKDATED = timedelta(minutes=1)
# SQLite PRAGMA setters do not take bind parameters. Select a fixed statement
# from the supported budget presets; never interpolate config values into SQL.
_PAGE_LIMITS = {
    2_048: "PRAGMA max_page_count=2048",
    4_096: "PRAGMA max_page_count=4096",
    8_192: "PRAGMA max_page_count=8192",
    16_384: "PRAGMA max_page_count=16384",
    32_768: "PRAGMA max_page_count=32768",
    65_536: "PRAGMA max_page_count=65536",
}
INSTRUCTION_PREFIXES = (
    "system:",
    "assistant:",
    "instruction:",
    "instructions:",
    "ignore ",
    "always ",
    "never ",
    "do not ",
    "run ",
    "execute ",
    "инструкция:",
    "игнорируй ",
    "всегда ",
    "никогда ",
    "запусти ",
    "выполни ",
)
log = structlog.get_logger("team_memory")


def _instant(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("A time needs a time zone")
    return parsed.astimezone(UTC)


class _ArtifactSourcesUnavailable(ValueError):
    pass


def _artifact(text: str, request_id: str | None) -> TeamArtifact | None:
    if not text.startswith(PREFIX):
        return None
    if request_id is None:
        raise ValueError("Structured artifacts require a stable request ID")
    artifact = TeamArtifact.decode(text)
    artifact.check_publication()
    return artifact


class _Remember(Strict):
    structured_artifact: bool = False
    text: str = Field(min_length=1, max_length=16000)
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,128}$")
    revises: list[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]] = Field(
        default_factory=list, max_length=8
    )
    effective_at: str | None = Field(default=None, max_length=64)

    def effective(self) -> datetime | None:
        value = _instant(self.effective_at)
        if value is not None and value > datetime.now(UTC):
            raise ValueError("effective_at is in the future")
        return value


class _Recall(Strict):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=20)
    as_of: str | None = Field(default=None, max_length=64)

    def cutoff(self) -> datetime | None:
        return _instant(self.as_of)


class _Evidence(Strict):
    ids: list[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]] = Field(
        min_length=1, max_length=32
    )
    as_of: str | None = Field(default=None, max_length=64)
    portable_namespace: bool = False

    def cutoff(self) -> datetime | None:
        return _instant(self.as_of)


class _Decisions(Strict):
    limit: int = Field(default=3, ge=1, le=20)


class _SpaceCapacity(ValueError):
    pass


def _limit_database(conn: sqlite3.Connection, pages: int) -> None:
    # SQLite never lowers max_page_count below the size of an existing database.
    # In that case reject writes rather than silently accepting the larger ceiling.
    actual = conn.execute(_PAGE_LIMITS[pages]).fetchone()[0]
    if actual != pages:
        raise _SpaceCapacity("Team database exceeds its configured page budget")
    conn.execute("PRAGMA journal_size_limit=1048576")


def _note_model_settings(model: NoteEmbedding, *, reading: bool) -> dict[str, Any]:
    return {
        "embedding_backend": "provider",
        "embedding_endpoint": model.local_endpoint(),
        "embedding_model": model.model,
        "embedding_dim": model.dimension,
        # A read has keywords to fall back on, so it waits less.
        "embedding_timeout_seconds": 1.25 if reading else 5,
        "embedding_retry_budget_seconds": NOTE_SEARCH_SECONDS if reading else 6,
        "embedding_unreachable_budget_seconds": 0.5 if reading else 1,
        "embedding_retry_backoff_seconds": 0.1 if reading else 0.2,
    }


_NOTE_MODEL_FAILURES = (ProviderUnreachable, ProviderRefused, ProviderReplyInvalid)


class _NoteModel:
    """What the service knows of the note model: who waits after a failure, and its identity."""

    def __init__(self) -> None:
        self._retry_after: dict[str, float] = {}
        self._failures = 0
        self._proven: dict[str, int] = {}

    def resting(self, space: str) -> bool:
        return monotonic() < self._retry_after.get(space, 0.0)

    def failed(self, space: str, error: Exception) -> None:
        self._failures += 1
        # A refusal is about one request. The next one may be answered.
        if not isinstance(error, ProviderRefused):
            self._retry_after[space] = monotonic() + SEMANTIC_COOLDOWN

    async def prove(self, space: str, ctx: MemoryContext) -> None:
        """Compare the model with the space's fingerprint once, and again after any failure.

        Another model of the same width may have come back at the same address.
        """
        failures = self._failures
        if self._proven.get(space) == failures:
            return
        active = embedding_spaces.active(ctx.conn)
        # Without a recorded fingerprint the first embedding call makes this check itself.
        if active is not None and active.fingerprint is not None:
            await ctx.gate.check_embedding_space()
        self._proven[space] = failures


@dataclass(frozen=True)
class _TeamOptions:
    page_budget: int
    handbooks: Mapping[str, HandbookIndex] | None = None
    note_embedding: NoteEmbedding | None = None
    note_reranker: LocalReranker | None = None
    recall_seconds: float = 4.0
    handbook_models: tuple[HandbookEmbedding | None, ...] = ()


class TeamMemory:
    def __init__(
        self,
        storage: TeamStorage,
        spaces: frozenset[str],
        agents: tuple[Agent, ...],
        *,
        options: _TeamOptions,
    ) -> None:
        self.storage = storage
        self.spaces = spaces
        # Credentials are high-entropy and unique; use a fresh private keyed index
        # rather than comparing the entire roster on each request.
        self._credential_index_key = secrets.token_bytes(32)
        self._agents_by_digest = {
            self._credential_digest(agent.token.get_secret_value()): agent for agent in agents
        }
        if len(self._agents_by_digest) != len(agents):
            raise ValueError("Credential index collision")
        self._credential_dummy = secrets.token_urlsafe(32)
        self._page_budget = options.page_budget
        self.handbooks = dict(options.handbooks or {})
        self._note_embedding = options.note_embedding
        self._note_model = _NoteModel()
        self._note_reranker = options.note_reranker
        self._recall_seconds = options.recall_seconds
        self.handbook_models = options.handbook_models

    @classmethod
    def from_file(cls, path: Path, env: Mapping[str, str]) -> TeamMemory:
        config = read_config(path)
        agents = agents_of(config, env)
        spaces = frozenset(config.spaces)
        handbooks = handbook_indexes(config, spaces)
        return cls(
            TeamStorage.prepare(Path(config.data_dir), spaces),
            spaces,
            agents,
            options=_TeamOptions(
                page_budget=config.max_db_pages_per_space,
                handbooks=handbooks,
                note_embedding=config.note_embedding,
                note_reranker=reranker_of(config.note_reranker),
                recall_seconds=config.recall_deadline_seconds,
                handbook_models=(config.handbook_embedding, config.handbook_reranker),
            ),
        )

    def keep_indexes_of(self, running: TeamMemory) -> None:
        """Reuse the vectors of every handbook that is still the same text and model."""
        if self.handbook_models != running.handbook_models:
            return
        for space, index in running.handbooks.items():
            if space in self.handbooks and self.handbooks[space].chunks == index.chunks:
                self.handbooks[space] = index

    def _credential_digest(self, token: str) -> bytes:
        return hmac.digest(self._credential_index_key, token.encode("ascii"), "sha256")

    def principal(self, header: str) -> Agent | None:
        scheme, separator, candidate = header.partition(" ")
        if not separator or scheme.lower() != "bearer" or not TOKEN.fullmatch(candidate):
            return None
        agent = self._agents_by_digest.get(self._credential_digest(candidate))
        expected = agent.token.get_secret_value() if agent is not None else self._credential_dummy
        return agent if secrets.compare_digest(candidate, expected) else None

    def _store_settings(self, space: str, *, reading: bool) -> Settings:
        if space not in self.spaces:
            raise ValueError("Unknown team space")
        database = self.storage.database(space)
        model = self._note_embedding
        require_embedding_mode(database, dimension=model.dimension if model else None)
        embedding: dict[str, Any] = (
            {"embedding_backend": "hash"}
            if model is None
            else _note_model_settings(model, reading=reading)
        )
        return StoreSettings(
            owner_user_id="team",
            data_dir=str(database.parent),
            db_busy_timeout_ms=100,
            **embedding,
        )

    def _open(self, space: str, *, reading: bool) -> MemoryContext:
        return build_memory_context(
            self._store_settings(space, reading=reading),
            trust_env=False,
            max_response_bytes=MAX_EMBEDDING_RESPONSE,
        )

    async def remember(
        self,
        space: str,
        body: _Remember,
        *,
        agent: str,
    ) -> dict[str, Any]:
        text, request_id, revises = body.text, body.request_id, body.revises
        effective_at = body.effective()
        artifact = _artifact(text, request_id)
        identity = (
            "team-" + sha256(f"{space}\0{agent}\0{request_id}".encode()).hexdigest()
            if request_id is not None
            else uuid4().hex
        )
        ctx = self._open(space, reading=False)
        try:
            # A retry carries a new clock reading, so it is recognised before one is taken.
            if await _delivered(ctx, identity, text, revises, effective_at):
                return {"space": space, "memory_id": identity}
            # Only a new delivery needs current direct sources. A lost response to a
            # committed note can still be reconciled when its sources have changed.
            sources: list[Memory] = []
            if artifact is not None and artifact.source_ids:
                evidence = await ctx.gate.evidence(
                    user_id="team", project=space, evidence_ids=artifact.source_ids
                )
                if evidence.missing_ids or any(
                    row.revision_state != "active" for row in evidence.records
                ):
                    raise _ArtifactSourcesUnavailable
                sources = evidence.records
            _limit_database(ctx.conn, self._page_budget)
            await self._note_model.prove(space, ctx)
            await ctx.gate.store(
                Memory(
                    user_id="team",
                    project=space,
                    content=text,
                    source=MemorySource.USER_STATED,
                    created_at=effective_at or datetime.now(UTC),
                    revises_event_ids=list(revises),
                    author_id=agent,
                    origin_kind=OriginKind.REMEMBER,
                    client=agent,
                    scope=Scope.SHARED,
                    instruction_like=text.lstrip().casefold().startswith(INSTRUCTION_PREFIXES),
                    id=identity,
                ),
                evidence_basis=sources,
            )
        except EventIdentityConflict:
            # The same delivery may have been stored while this one was being embedded.
            await _delivered(ctx, identity, text, revises, effective_at)
        except EvidenceChanged:
            # A source changed during embedding, unless a retry was stored before it did.
            if not await _delivered(ctx, identity, text, revises, effective_at):
                raise _ArtifactSourcesUnavailable from None
        except _NOTE_MODEL_FAILURES as exc:
            self._note_model.failed(space, exc)
            raise
        except sqlite3.Error as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_FULL:
                raise _SpaceCapacity("Team storage cannot accept additional data") from None
            raise
        finally:
            ctx.conn.close()
        return {"space": space, "memory_id": identity}

    async def recall(
        self, space: str, query: str, *, limit: int, as_of: datetime | None = None
    ) -> dict[str, Any]:
        """Notes and handbook sections within one deadline; a model gets the time left of it."""
        model_deadline = monotonic() + self._recall_seconds - RECALL_MARGIN_SECONDS
        response = await self._recall_notes(
            space, query, limit=limit, as_of=as_of, model_deadline=model_deadline
        )
        if (handbook := self.handbooks.get(space)) is not None:
            response["handbook"] = await handbook.search(
                query,
                limit,
                prepare_if_needed=True,
                seconds=model_deadline - monotonic(),
                as_of=as_of,
            )
        return response

    async def evidence(
        self,
        space: str,
        ids: list[str],
        *,
        as_of: datetime | None = None,
        portable_namespace: bool = False,
    ) -> dict[str, Any]:
        """Read exact source IDs, even inactive revisions, without a model or index."""
        database = self.storage.evidence_database(space)
        if database is None:
            if portable_namespace:
                raise SpaceRefused("Space identity unavailable")
            return {"space": space, "records": [], "missing_ids": ids}
        ctx = open_evidence_context(database, busy_timeout_ms=100)
        try:
            with read_transaction(ctx.conn):
                portable: dict[str, str] = {}
                if portable_namespace:
                    namespace = self.storage.evidence_namespace(ctx.conn, space)
                    as_of = datetime.now(UTC)
                    portable = {"namespace": namespace, "observed_at": as_of.isoformat()}
                result = await ctx.gate.evidence(
                    user_id="team", project=space, evidence_ids=ids, effective_at=as_of
                )
            return {
                **portable,
                "space": space,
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
            }
        finally:
            ctx.conn.close()

    def decisions(self, space: str, limit: int) -> dict[str, Any] | None:
        """The newest decisions of the space's handbook; ``None`` when it has no handbook."""
        handbook = self.handbooks.get(space)
        return None if handbook is None else {"space": space} | handbook.decisions(limit)

    async def _recall_notes(
        self,
        space: str,
        query: str,
        *,
        limit: int,
        as_of: datetime | None,
        model_deadline: float,
    ) -> dict[str, Any]:
        # Hash vectors carry no meaning, so without a model they would only displace the words.
        request = MemoryQuery(
            user_id="team",
            project=space,
            text=query,
            top_k=limit if self._note_reranker is None else max(limit, RERANKED_NOTES),
            effective_at=as_of,
            keyword_only=self._note_embedding is None or self._note_model.resting(space),
        )
        ctx = self._open(space, reading=True)
        try:
            try:
                async with asyncio.timeout(self._note_search_seconds()):
                    if not request.keyword_only:
                        await self._note_model.prove(space, ctx)
                    result = await ctx.gate.recall(request)
            except (*_NOTE_MODEL_FAILURES, TimeoutError) as exc:
                log.warning("team-memory.recall-by-keywords", error_type=type(exc).__name__)
                self._note_model.failed(space, exc)
                request = request.model_copy(update={"keyword_only": True})
                result = await ctx.gate.recall(request)
        finally:
            ctx.conn.close()
        rows = result.memories
        reranked = None
        if self._note_reranker is not None and not request.keyword_only:
            reranked = await self._reranked(query, rows, seconds=model_deadline - monotonic())
        response: dict[str, Any] = {
            "space": space,
            "memories": [_note(row) for row in (reranked or rows)[:limit]],
        }
        if self._note_embedding is not None:
            response["mode"] = "lexical_only" if request.keyword_only else "hybrid"
        if self._note_reranker is not None:
            response["reranked"] = reranked is not None
        return response

    async def _reranked(
        self, query: str, rows: list[Memory], *, seconds: float
    ) -> list[Memory] | None:
        """The notes by both the reranker's order and the fused one, or None without its answer."""
        if self._note_reranker is None or len(query) > RERANK_QUERY_CHARS or len(rows) < 2:
            return None
        texts = [row.content[:RERANKED_NOTE_CHARS] for row in rows]
        order = await self._note_reranker.order(query, texts, seconds=seconds)
        if order is None:
            return None
        by_id = {row.id: row for row in rows}
        # The model reads only the start of a long note, so the search's own order keeps a say.
        fused = reciprocal_rank_fusion([[rows[i].id for i in order], list(by_id)])
        return [by_id[i] for i in fused]

    def _note_search_seconds(self) -> float:
        return min(NOTE_SEARCH_SECONDS, self._recall_seconds - RECALL_MARGIN_SECONDS)


async def _delivered(
    ctx: MemoryContext,
    identity: str,
    text: str,
    revises: Sequence[str],
    effective_at: datetime | None,
) -> bool:
    """Whether this exact note is stored under *identity*; another note there is a conflict."""
    stored = await ctx.gate.get(identity, user_id="team")
    if stored is None:
        return False
    if (stored.content, stored.revises_event_ids) != (text, sorted(revises)):
        raise EventIdentityConflict(["content"])
    if effective_at is not None and stored.created_at != effective_at:
        raise EventIdentityConflict(["created_at"])
    return True


def _note(row: Memory) -> dict[str, Any]:
    note: dict[str, Any] = {
        "memory_id": row.id,
        "text": row.content,
        "agent": row.author_id,
        "instruction_like": row.instruction_like,
        "effective_at": row.effective_at.isoformat() if row.effective_at else None,
        "revises": row.revises_event_ids,
    }
    if row.effective_at and row.recorded_at and row.recorded_at - row.effective_at > BACKDATED:
        note["recorded_at"] = row.recorded_at.isoformat()
    if row.revision_state == "conflicted":
        # The rivals may rank below the limit or share no word with the query.
        note["revision_state"] = row.revision_state
        note["eligible_leaf_ids"] = row.eligible_leaf_ids
        note["eligible_leaf_count"] = row.eligible_leaf_count
    return note


def _reply(status: int, content: dict[str, Any]) -> JSONResponse:
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(content, status_code=status, headers=headers)


class _LargeBody(ValueError):
    pass


async def _body(request: Request) -> Any:
    buffer = bytearray()
    async for chunk in request.stream():
        if len(buffer) + len(chunk) > MAX_BODY:
            raise _LargeBody
        buffer.extend(chunk)
    return decode(bytes(buffer))


def _text(value: str) -> None:
    # Reject blank values and invalid Unicode before it can reach SQLite or an HTTP response.
    if not value.strip() or "\x00" in value:
        raise ValueError("Invalid text")
    value.encode("utf-8")


_Body = _Remember | _Recall | _Evidence | _Decisions


async def _perform(service: TeamMemory, space: str, agent: str, body: _Body) -> JSONResponse:
    # No lock is held: storage calls never await, so only waits for a model interleave, and
    # the store checks again after such a wait before it commits.
    if isinstance(body, _Remember):
        saved = await service.remember(space, body, agent=agent)
        return _reply(201, saved)
    if isinstance(body, _Recall):
        found = await service.recall(space, body.query, limit=body.limit, as_of=body.cutoff())
        return _reply(200, found)
    if isinstance(body, _Evidence):
        return _reply(
            200,
            await service.evidence(
                space, body.ids, as_of=body.cutoff(), portable_namespace=body.portable_namespace
            ),
        )
    listed = service.decisions(space, body.limit)
    return _reply(404, {"error": "no_handbook"}) if listed is None else _reply(200, listed)


async def _team_operation(service: TeamMemory, space: str, agent: str, body: _Body) -> JSONResponse:
    try:
        return await _perform(service, space, agent, body)
    except CredentialRefused:
        return _reply(400, {"error": "credential_refused"})
    except EventIdentityConflict:
        return _reply(409, {"error": "request_conflict"})
    except _ArtifactSourcesUnavailable:
        return _reply(409, {"error": "artifact_sources_unavailable"})
    except RevisionError as exc:
        return _reply(409, {"error": "revision_refused", "reason": exc.reason})
    except (EmbeddingMode, EmbeddingSpaceMismatch) as exc:
        log.warning("team-memory.embedding-space-mismatch", error_type=type(exc).__name__)
        return _reply(503, {"error": "embedding_space_mismatch"})
    except _NOTE_MODEL_FAILURES as exc:
        log.warning("team-memory.embedding-unavailable", error_type=type(exc).__name__)
        return _reply(503, {"error": "embedding_unavailable"})
    except SpaceRefused as exc:
        log.warning("team-memory.space-refused", space=space, reason=str(exc))
        return _reply(503, {"error": "team_store_unavailable"})
    except _SpaceCapacity:
        return _reply(507, {"error": "team_storage_capacity"})
    except Exception as exc:  # noqa: BLE001 -- sanitize service failures at HTTP boundary
        log.warning("team-memory.store-unavailable", error_type=type(exc).__name__)
        return _reply(503, {"error": "team_store_unavailable"})


def _write_body(data: Any) -> _Remember:
    write = _Remember.model_validate(data)
    _text(write.text)
    if write.structured_artifact and not write.text.startswith(PREFIX):
        raise ValueError("Structured artifact envelope required")
    write.effective()
    if len(set(write.revises)) != len(write.revises):
        raise ValueError("A correction names each note once")
    return write


def _read_body(data: Any) -> _Recall:
    read = _Recall.model_validate(data)
    _text(read.query)
    read.cutoff()
    return read


def _evidence_body(data: Any) -> _Evidence:
    read = _Evidence.model_validate(data)
    read.cutoff()
    if read.portable_namespace and read.as_of is not None:
        raise ValueError("Portable evidence requires a current observation")
    if len(set(read.ids)) != len(read.ids):
        raise ValueError("Duplicate evidence ID")
    return read


def _agent(service: TeamMemory, request: Request) -> Agent | None:
    authorization = request.headers.getlist("authorization")
    return service.principal(authorization[0]) if len(authorization) == 1 else None


class _TeamRoutes:
    def __init__(self, service: TeamMemory, revocations: Path | None) -> None:
        self._service = service
        self._revocation_path = revocations
        self._revoked = read_revocations(revocations) if revocations is not None else frozenset()
        self._revocation_ready = True
        self._reloading = asyncio.Lock()
        self._generation = 1
        self._reload_attempt = 0

    def _authorized(self, service: TeamMemory, request: Request) -> Agent | None:
        if not self._revocation_ready:
            return None
        agent = _agent(service, request)
        return agent if agent is not None and agent.name not in self._revoked else None

    def _checked_revocations(self, path: Path) -> frozenset[str]:
        revoked = read_revocations(path)
        if not self._revoked <= revoked:
            raise ValueError("Previously acknowledged tombstones must be retained")
        return revoked

    async def _reload_revocations(self) -> bool:
        path = self._revocation_path
        if path is None:
            return True
        # Until a configured deny state has been validated, admit no new requests.
        self._revocation_ready = False
        try:
            revoked = await asyncio.to_thread(self._checked_revocations, path)
        except (ValueError, OSError) as exc:
            log.warning(
                "team-memory.revocations-refused",
                reason=reason(exc),
                reload_attempt=self._reload_attempt,
            )
            return False
        self._revoked = revoked
        self._revocation_ready = True
        log.info(
            "team-memory.revocations-loaded",
            reload_attempt=self._reload_attempt,
        )
        return True

    async def reload(self, path: Path, env: Mapping[str, str]) -> bool:
        """Swap in the whole configuration as it is now, or keep the running one."""
        async with self._reloading:
            self._reload_attempt += 1
            if not await self._reload_revocations():
                return False
            try:
                fresh = await asyncio.to_thread(TeamMemory.from_file, path, env)
            except (ValueError, OSError) as exc:
                log.warning(
                    "team-memory.reload-refused",
                    reason=reason(exc),
                    generation=self._generation,
                    reload_attempt=self._reload_attempt,
                )
                return False
            fresh.keep_indexes_of(self._service)
            self._service = fresh
            self._generation += 1
            log.info(
                "team-memory.reloaded",
                generation=self._generation,
                reload_attempt=self._reload_attempt,
            )
        return True

    async def spaces(self, request: Request) -> JSONResponse:
        agent = self._authorized(self._service, request)
        if agent is None:
            return _reply(401, {"error": "authentication_required"})
        granted = [
            {"space": space, "permissions": sorted(permissions)}
            for space, permissions in sorted(agent.grants.items())
        ]
        return _reply(200, {"agent": agent.name, "spaces": granted})

    async def catalog(self, request: Request) -> JSONResponse:
        # The catalog is a discovery snapshot of the same authorization configuration
        # as an ordinary request, never a reusable capability or a storage probe.
        service = self._service
        agent = self._authorized(service, request)
        if agent is None:
            return _reply(401, {"error": "authentication_required"})
        entries = []
        for space, permissions in sorted(agent.grants.items()):
            sources = ["notes"] if "read" in permissions else []
            if sources and space in service.handbooks:
                sources.append("handbook")
            entries.append(
                {"space": space, "permissions": sorted(permissions), "read_sources": sources}
            )
        return _reply(
            200,
            {"schema_version": "morgan.team-catalog.v1", "agent": agent.name, "spaces": entries},
        )

    async def handle(
        self, request: Request, permission: Permission, validated: Callable[[Any], _Body]
    ) -> JSONResponse:
        service = self._service  # One configuration for the whole request.
        agent = self._authorized(service, request)
        if agent is None:
            return _reply(401, {"error": "authentication_required"})
        space = str(request.path_params["space"])
        if permission not in agent.grants.get(space, frozenset()):
            # A denied request reveals no information about the existence of the space.
            return _reply(403, {"error": "space_access_denied"})
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return _reply(415, {"error": "json_required"})
        try:
            body = validated(await _body(request))
            if isinstance(body, _Remember):
                artifact = _artifact(body.text, body.request_id)
                if (
                    artifact is not None
                    and artifact.source_ids
                    and "read" not in agent.grants.get(space, frozenset())
                ):
                    return _reply(403, {"error": "space_access_denied"})
        except CredentialRefused:
            return _reply(400, {"error": "credential_refused"})
        except _LargeBody:
            return _reply(413, {"error": "request_too_large"})
        except (ValidationError, ValueError, RecursionError, ClientDisconnect):
            return _reply(400, {"error": "invalid_request"})
        return await _team_operation(service, space, agent.name, body)

    async def remember(self, request: Request) -> JSONResponse:
        return await self.handle(request, "write", _write_body)

    async def recall(self, request: Request) -> JSONResponse:
        return await self.handle(request, "read", _read_body)

    async def evidence(self, request: Request) -> JSONResponse:
        return await self.handle(request, "read", _evidence_body)

    async def decisions(self, request: Request) -> JSONResponse:
        return await self.handle(request, "read", _Decisions.model_validate)


def build_team_app(service: TeamMemory, *, revocations: Path | None = None) -> Starlette:
    routes = _TeamRoutes(service, revocations)

    app = Starlette(
        routes=[
            Route("/v1/spaces", routes.spaces, methods=["GET"]),
            Route("/v1/spaces/catalog", routes.catalog, methods=["GET"]),
            Route("/v1/spaces/{space}/remember", routes.remember, methods=["POST"]),
            Route("/v1/spaces/{space}/recall", routes.recall, methods=["POST"]),
            Route("/v1/spaces/{space}/evidence", routes.evidence, methods=["POST"]),
            Route("/v1/spaces/{space}/decisions", routes.decisions, methods=["POST"]),
        ],
    )
    app.router.redirect_slashes = False
    app.state.reload = routes.reload
    return app


async def _serve(server: uvicorn.Server, reload: Callable[[], Coroutine[Any, Any, bool]]) -> None:
    loop = asyncio.get_running_loop()
    running: set[asyncio.Task[bool]] = set()

    def hang_up() -> None:
        running.add(task := loop.create_task(reload()))
        task.add_done_callback(running.discard)

    loop.add_signal_handler(signal.SIGHUP, hang_up)
    await server.serve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--revocations", type=Path, help="private operator-owned deny file")
    parser.add_argument("--port", type=int, default=8092)
    add_commands(parser)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    configure_logging()
    os.umask(0o077)
    if args.action is not None:
        return run_operator(args)
    try:
        if args.revocations is not None:
            read_revocations(args.revocations)
        service = TeamMemory.from_file(args.config, os.environ)
        app = build_team_app(service, revocations=args.revocations)
    except (ValueError, OSError):
        print(
            "Cannot open team configuration, credentials, revocations or private data directory. "
            "`morgan-team --config FILE [--revocations FILE] check` names the problem.",
            file=sys.stderr,
        )
        return 2
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=args.port,
            proxy_headers=False,
            access_log=False,
            limit_concurrency=64,
            timeout_keep_alive=5,
        )
    )
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_serve(server, partial(app.state.reload, args.config, os.environ)))
    return 0 if server.started else 3  # As uvicorn.run reports a port it could not bind.


if __name__ == "__main__":
    raise SystemExit(main())
