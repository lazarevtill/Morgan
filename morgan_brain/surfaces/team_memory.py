"""Opt-in team memory. No shared credential, ambient personal settings, or legacy routes."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import secrets
import sqlite3
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Annotated, Any, Literal
from uuid import uuid4

import structlog
import uvicorn
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationError,
)
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from morgan_brain.composition import MemoryContext, build_memory_context
from morgan_brain.config import Settings
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.credentials import CredentialRefused
from morgan_brain.memory.embedder import Embedder
from morgan_brain.memory.revisions import RevisionError
from morgan_brain.memory.store import spaces as embedding_spaces
from morgan_brain.memory.store.episodic import EventIdentityConflict
from morgan_brain.memory.store.vectors import declared_width
from morgan_brain.models import Memory, MemoryQuery, MemorySource, OriginKind, Scope
from morgan_brain.providers.factory import build_embedder
from morgan_brain.providers.rerank import LocalReranker
from morgan_brain.providers.wire import (
    EmbeddingSpaceMismatch,
    ProviderRefused,
    ProviderReplyInvalid,
    ProviderUnreachable,
)
from morgan_brain.team_handbook import (
    MAX_CHUNKS,
    MAX_FILES,
    SEMANTIC_COOLDOWN,
    SEMANTIC_DEADLINE,
    HandbookEmbedding,
    HandbookIndex,
    HandbookSource,
    load_handbooks,
)

Permission = Literal["read", "write"]
SLUG = re.compile(r"[a-z][a-z0-9-]{0,47}")
TOKEN = re.compile(r"[A-Za-z0-9_-]{43,128}")
TOKEN_ENV = re.compile(r"MORGAN_TEAM_KEY_[A-Z][A-Z0-9_]{0,70}")
MAX_BODY = 65536
MAX_EMBEDDING_RESPONSE = 2 * 1024 * 1024
#: The most of a recall that searching notes by meaning may take. Words are searched after it.
NOTE_SEARCH_SECONDS = 2.0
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
PageBudget = Literal[2048, 4096, 8192, 16384, 32768, 65536]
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
MARKER = ".morgan-team-v1"
MARKER_CONTENT = "morgan team memory v1\n"
log = structlog.get_logger("team_memory")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class _AgentConfig(_Strict):
    token_env: str
    grants: dict[str, list[Permission]] = Field(min_length=1, max_length=128)


class _NoteEmbedding(HandbookEmbedding):
    dimension: int = Field(ge=1, le=4096)


class _Config(_Strict):
    version: Literal[1]
    data_dir: str
    max_db_pages_per_space: PageBudget = 16_384
    spaces: list[str] = Field(min_length=1, max_length=128)
    agents: dict[str, _AgentConfig] = Field(min_length=1, max_length=256)
    handbooks: dict[str, list[HandbookSource]] = Field(default_factory=dict, max_length=16)
    handbook_embedding: HandbookEmbedding | None = None
    handbook_reranker: HandbookEmbedding | None = None
    note_embedding: _NoteEmbedding | None = None
    # The client gives up after ten seconds.
    recall_deadline_seconds: float = Field(default=4.0, ge=1, le=9)


def _instant(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("A time needs a time zone")
    return parsed.astimezone(UTC)


class _Remember(_Strict):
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


class _Recall(_Strict):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=20)
    as_of: str | None = Field(default=None, max_length=64)

    def cutoff(self) -> datetime | None:
        return _instant(self.as_of)


class _Decisions(_Strict):
    limit: int = Field(default=3, ge=1, le=20)


class _StoreSettings(Settings):
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Pydantic calls this override by keyword. Only explicit settings are authoritative.
        del settings_cls, env_settings, dotenv_settings, file_secret_settings
        return (init_settings,)


@dataclass(frozen=True)
class _Agent:
    name: str
    token: SecretStr = field(repr=False)
    grants: Mapping[str, frozenset[Permission]]


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("Non-standard JSON constant")


def _decode(data: bytes) -> Any:
    return json.loads(
        data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_invalid_constant
    )


def _validate_config(data: bytes) -> _Config:
    decoded = _decode(data)
    version = decoded.get("version") if isinstance(decoded, dict) else None
    if not isinstance(version, int) or isinstance(version, bool):
        raise TypeError("Invalid team configuration version")
    return _Config.model_validate(decoded)


def _private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Team data directories must be owned by the service and private")


def _private_file(path: Path) -> None:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_mode & 0o077
    ):
        raise ValueError("Team storage requires owner-only regular files with no links")


def _check_binding(conn: sqlite3.Connection, space: str) -> bool:
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
    if "morgan_team_space" in tables:
        if conn.execute("SELECT space FROM morgan_team_space").fetchall() == [(space,)]:
            return True
        raise ValueError("Team database belongs to another space")
    if tables:
        raise ValueError("Refusing an unrecognized team database")
    return False


def _bind_database(path: Path, space: str) -> None:
    """Prevent opening a misplaced backup or an unrelated database."""
    with contextlib.closing(sqlite3.connect(path, timeout=0.1)) as conn:
        if _check_binding(conn, space):
            return
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if not _check_binding(conn, space):
                conn.execute("CREATE TABLE morgan_team_space (space TEXT NOT NULL)")
                conn.execute("INSERT INTO morgan_team_space VALUES (?)", (space,))


def _team_root(path: Path) -> None:
    _private_directory(path)
    marker = path / MARKER
    if not os.path.lexists(marker):
        if any(path.iterdir()):
            raise ValueError("Use a new, empty data directory for team memory")
        descriptor = os.open(marker, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as marker_file:
            marker_file.write(MARKER_CONTENT)
    _private_file(marker)
    with marker.open(encoding="utf-8") as marker_file:
        if marker_file.read(len(MARKER_CONTENT) + 1) != MARKER_CONTENT:
            raise ValueError("Unrecognized team data directory")


class _SpaceCapacity(ValueError):
    pass


class _EmbeddingMode(ValueError):
    """The space's stored vectors were not written by the configured kind of embedding."""


def _require_embedding_mode(path: Path, *, dimension: int | None) -> None:
    """Keep vectors of different origin apart. *dimension* is the model's, None for hash.

    A model registers its space before it writes and the hash backend registers none, so notes
    without a registered space hold hash vectors. A swap at the same width is caught later, by
    the space's fingerprint.
    """
    with contextlib.closing(sqlite3.connect(path, timeout=0.1)) as conn:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema")}
        space = embedding_spaces.active(conn) if "embedding_spaces" in tables else None
        if dimension is None:
            fits = space is None
        elif space is not None:
            fits = space.dims == dimension
        else:
            notes = "memories" in tables and conn.execute("SELECT 1 FROM memories").fetchone()
            fits = not notes and declared_width(conn, table_name="vec_items") in (None, dimension)
    if not fits:
        raise _EmbeddingMode("The space holds vectors of another embedding backend")


def _limit_database(conn: sqlite3.Connection, pages: int) -> None:
    # SQLite never lowers max_page_count below the size of an existing database.
    # In that case reject writes rather than silently accepting the larger ceiling.
    actual = conn.execute(_PAGE_LIMITS[pages]).fetchone()[0]
    if actual != pages:
        raise _SpaceCapacity("Team database exceeds its configured page budget")
    conn.execute("PRAGMA journal_size_limit=1048576")


def _handbook_indexes(config: _Config, spaces: frozenset[str]) -> dict[str, HandbookIndex]:
    if not config.handbooks.keys() <= spaces:
        raise ValueError("Handbooks must be assigned to an existing space")
    if config.handbook_reranker is not None and not config.handbooks:
        raise ValueError("A handbook reranker needs handbook sources")
    if not config.handbooks and config.handbook_embedding is None:
        return {}
    if not config.handbooks or config.handbook_embedding is None:
        raise ValueError("Handbook sources and a local embedding model must be configured together")
    if (
        any(not sources for sources in config.handbooks.values())
        or sum(len(source.files) for sources in config.handbooks.values() for source in sources)
        > MAX_FILES
    ):
        raise ValueError(f"Configure between 1 and {MAX_FILES} total handbook files")
    embedder = _handbook_embedder(config.handbook_embedding)
    reranker = (
        LocalReranker(config.handbook_reranker.local_endpoint(), config.handbook_reranker.model)
        if config.handbook_reranker is not None
        else None
    )
    indexes = {}
    total = 0
    for space, sources in config.handbooks.items():
        chunks = load_handbooks(sources)
        total += len(chunks)
        if total > MAX_CHUNKS or not chunks:
            raise ValueError("Handbook snapshot is empty or exceeds the total section limit")
        indexes[space] = HandbookIndex(chunks, embedder, reranker)
    return indexes


def _handbook_embedder(model: HandbookEmbedding) -> Embedder:
    return build_embedder(
        _StoreSettings(
            embedding_backend="provider",
            embedding_endpoint=model.local_endpoint(),
            embedding_model=model.model,
            # A busy CPU needs seconds for a batch of sections. One that never fits in an attempt
            # would leave the index unbuilt for good.
            embedding_timeout_seconds=SEMANTIC_DEADLINE,
            embedding_retry_budget_seconds=SEMANTIC_DEADLINE,
            embedding_unreachable_budget_seconds=0.5,
            embedding_retry_backoff_seconds=0.1,
        ),
        trust_env=False,
        max_response_bytes=MAX_EMBEDDING_RESPONSE,
    )


def _note_model_settings(model: _NoteEmbedding, *, reading: bool) -> dict[str, Any]:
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


class TeamMemory:
    def __init__(
        self,
        root: Path,
        spaces: frozenset[str],
        agents: tuple[_Agent, ...],
        *,
        page_budget: int,
        handbooks: Mapping[str, HandbookIndex] | None = None,
        note_embedding: _NoteEmbedding | None = None,
        recall_seconds: float = 4.0,
    ) -> None:
        self.root = root
        self.spaces = spaces
        self._agents = agents
        self._page_budget = page_budget
        self._handbooks = dict(handbooks or {})
        self._note_embedding = note_embedding
        self._note_model = _NoteModel()
        self._recall_seconds = recall_seconds

    @classmethod
    def from_file(cls, path: Path, env: Mapping[str, str]) -> TeamMemory:
        with path.open("rb") as source:
            data = source.read(MAX_BODY + 1)
        if len(data) > MAX_BODY:
            raise ValueError("Team configuration is too large")
        try:
            config = _validate_config(data)
        except (TypeError, ValueError, RecursionError):
            raise ValueError("Invalid team configuration") from None
        root = Path(config.data_dir)
        if not root.is_absolute() or root != root.resolve() or root == root.parent:
            raise ValueError("Use an absolute, non-symlink team data directory")
        spaces = frozenset(config.spaces)
        if len(spaces) != len(config.spaces) or any(not SLUG.fullmatch(s) for s in spaces):
            raise ValueError("Space identifiers must be unique lowercase slugs")
        agents: list[_Agent] = []
        used: set[str] = set()
        for name, agent in config.agents.items():
            if not SLUG.fullmatch(name) or not TOKEN_ENV.fullmatch(agent.token_env):
                raise ValueError("Invalid agent identifier or credential variable")
            token = env.get(agent.token_env, "")
            if not TOKEN.fullmatch(token) or token in used:
                raise ValueError("Each agent needs a distinct, high-entropy credential")
            used.add(token)
            if not agent.grants.keys() <= spaces or any(
                not permissions or len(set(permissions)) != len(permissions)
                for permissions in agent.grants.values()
            ):
                raise ValueError("Grants must name configured spaces and unique permissions")
            agents.append(
                _Agent(
                    name,
                    SecretStr(token),
                    {space: frozenset(permissions) for space, permissions in agent.grants.items()},
                )
            )
        handbooks = _handbook_indexes(config, spaces)
        if config.note_embedding is not None:
            config.note_embedding.local_endpoint()
        _team_root(root)
        return cls(
            root,
            spaces,
            tuple(agents),
            page_budget=config.max_db_pages_per_space,
            handbooks=handbooks,
            note_embedding=config.note_embedding,
            recall_seconds=config.recall_deadline_seconds,
        )

    def principal(self, header: str) -> _Agent | None:
        scheme, separator, candidate = header.partition(" ")
        if not separator or scheme.lower() != "bearer" or not TOKEN.fullmatch(candidate):
            return None
        found = None
        # Compare every credential using the library's timing-safe equality routine.
        for agent in self._agents:
            if secrets.compare_digest(candidate, agent.token.get_secret_value()):
                found = agent
        return found

    def _store_settings(self, space: str, *, reading: bool) -> Settings:
        if space not in self.spaces:
            raise ValueError("Unknown team space")
        data_dir = self.root / space
        _private_directory(data_dir)
        # Pre-create the database before SQLite mode/sidecar handling. Fail closed on
        # imported symlinks, hard links and foreign files, even in the private data root.
        database = data_dir / "morgan.db"
        if not os.path.lexists(database):
            try:
                fd = os.open(database, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
        _private_file(database)
        for suffix in ("-wal", "-shm", "-journal"):
            sidecar = database.with_name(database.name + suffix)
            with contextlib.suppress(FileNotFoundError):  # SQLite may checkpoint concurrently.
                _private_file(sidecar)
        _bind_database(database, space)
        model = self._note_embedding
        _require_embedding_mode(database, dimension=model.dimension if model else None)
        embedding: dict[str, Any] = (
            {"embedding_backend": "hash"}
            if model is None
            else _note_model_settings(model, reading=reading)
        )
        return _StoreSettings(
            owner_user_id="team",
            data_dir=str(data_dir),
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
        text: str,
        *,
        agent: str,
        request_id: str | None,
        revises: Sequence[str] = (),
        effective_at: datetime | None = None,
    ) -> dict[str, Any]:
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
                )
            )
        except EventIdentityConflict:
            # The same delivery may have been stored while this one was being embedded.
            await _delivered(ctx, identity, text, revises, effective_at)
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
        response = await self._recall_notes(space, query, limit=limit, as_of=as_of)
        if (handbook := self._handbooks.get(space)) is not None:
            response["handbook"] = await handbook.search(
                query,
                limit,
                prepare_if_needed=True,
                seconds=model_deadline - monotonic(),
                as_of=as_of,
            )
        return response

    def decisions(self, space: str, limit: int) -> dict[str, Any] | None:
        """The newest decisions of the space's handbook; ``None`` when it has no handbook."""
        handbook = self._handbooks.get(space)
        return None if handbook is None else {"space": space} | handbook.decisions(limit)

    async def _recall_notes(
        self, space: str, query: str, *, limit: int, as_of: datetime | None
    ) -> dict[str, Any]:
        # Hash vectors carry no meaning, so without a model they would only displace the words.
        request = MemoryQuery(
            user_id="team",
            project=space,
            text=query,
            top_k=limit,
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
        response: dict[str, Any] = {
            "space": space,
            "memories": [_note(row) for row in result.memories],
        }
        if self._note_embedding is not None:
            response["mode"] = "lexical_only" if request.keyword_only else "hybrid"
        return response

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
    return _decode(bytes(buffer))


def _text(value: str) -> None:
    # Reject blank values and invalid Unicode before it can reach SQLite or an HTTP response.
    if not value.strip() or "\x00" in value:
        raise ValueError("Invalid text")
    value.encode("utf-8")


_Body = _Remember | _Recall | _Decisions


async def _perform(service: TeamMemory, space: str, agent: str, body: _Body) -> JSONResponse:
    # No lock is held: storage calls never await, so only waits for a model interleave, and
    # the store checks again after such a wait before it commits.
    if isinstance(body, _Remember):
        saved = await service.remember(
            space,
            body.text,
            agent=agent,
            request_id=body.request_id,
            revises=body.revises,
            effective_at=body.effective(),
        )
        return _reply(201, saved)
    if isinstance(body, _Recall):
        found = await service.recall(space, body.query, limit=body.limit, as_of=body.cutoff())
        return _reply(200, found)
    listed = service.decisions(space, body.limit)
    return _reply(404, {"error": "no_handbook"}) if listed is None else _reply(200, listed)


async def _team_operation(service: TeamMemory, space: str, agent: str, body: _Body) -> JSONResponse:
    try:
        return await _perform(service, space, agent, body)
    except CredentialRefused:
        return _reply(400, {"error": "credential_refused"})
    except EventIdentityConflict:
        return _reply(409, {"error": "request_conflict"})
    except RevisionError as exc:
        return _reply(409, {"error": "revision_refused", "reason": exc.reason})
    except (_EmbeddingMode, EmbeddingSpaceMismatch) as exc:
        log.warning("team-memory.embedding-space-mismatch", error_type=type(exc).__name__)
        return _reply(503, {"error": "embedding_space_mismatch"})
    except _NOTE_MODEL_FAILURES as exc:
        log.warning("team-memory.embedding-unavailable", error_type=type(exc).__name__)
        return _reply(503, {"error": "embedding_unavailable"})
    except _SpaceCapacity:
        return _reply(507, {"error": "team_storage_capacity"})
    except Exception as exc:  # noqa: BLE001 -- sanitize service failures at HTTP boundary
        log.warning("team-memory.store-unavailable", error_type=type(exc).__name__)
        return _reply(503, {"error": "team_store_unavailable"})


def _write_body(data: Any) -> _Remember:
    write = _Remember.model_validate(data)
    _text(write.text)
    write.effective()
    if len(set(write.revises)) != len(write.revises):
        raise ValueError("A correction names each note once")
    return write


def _read_body(data: Any) -> _Recall:
    read = _Recall.model_validate(data)
    _text(read.query)
    read.cutoff()
    return read


class _TeamRoutes:
    def __init__(self, service: TeamMemory) -> None:
        self._service = service

    def _agent(self, request: Request) -> _Agent | None:
        authorization = request.headers.getlist("authorization")
        return self._service.principal(authorization[0]) if len(authorization) == 1 else None

    async def spaces(self, request: Request) -> JSONResponse:
        agent = self._agent(request)
        if agent is None:
            return _reply(401, {"error": "authentication_required"})
        granted = [
            {"space": space, "permissions": sorted(permissions)}
            for space, permissions in sorted(agent.grants.items())
        ]
        return _reply(200, {"agent": agent.name, "spaces": granted})

    async def handle(
        self, request: Request, permission: Permission, validated: Callable[[Any], _Body]
    ) -> JSONResponse:
        agent = self._agent(request)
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
        except _LargeBody:
            return _reply(413, {"error": "request_too_large"})
        except (ValidationError, ValueError, RecursionError, ClientDisconnect):
            return _reply(400, {"error": "invalid_request"})
        return await _team_operation(self._service, space, agent.name, body)

    async def remember(self, request: Request) -> JSONResponse:
        return await self.handle(request, "write", _write_body)

    async def recall(self, request: Request) -> JSONResponse:
        return await self.handle(request, "read", _read_body)

    async def decisions(self, request: Request) -> JSONResponse:
        return await self.handle(request, "read", _Decisions.model_validate)


def build_team_app(service: TeamMemory) -> Starlette:
    routes = _TeamRoutes(service)

    app = Starlette(
        routes=[
            Route("/v1/spaces", routes.spaces, methods=["GET"]),
            Route("/v1/spaces/{space}/remember", routes.remember, methods=["POST"]),
            Route("/v1/spaces/{space}/recall", routes.recall, methods=["POST"]),
            Route("/v1/spaces/{space}/decisions", routes.decisions, methods=["POST"]),
        ],
    )
    app.router.redirect_slashes = False
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8092)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    configure_logging()
    os.umask(0o077)
    try:
        service = TeamMemory.from_file(args.config, os.environ)
    except (ValueError, OSError):
        print(
            "Cannot open team configuration, credentials or private data directory.",
            file=sys.stderr,
        )
        return 2
    uvicorn.run(
        build_team_app(service),
        host="127.0.0.1",
        port=args.port,
        proxy_headers=False,
        access_log=False,
        limit_concurrency=64,
        timeout_keep_alive=5,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
