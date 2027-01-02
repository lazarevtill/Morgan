"""MemoryModule — the interfaces.MemoryStore implementation.

Recall is two signals, vector (semantic) and FTS5 (keyword), combined with reciprocal rank
fusion (the single rerank layer). The entity index is the relevance floor's evidence of an exact
name match, not a third ranking. Facts are delegated to the bi-temporal store.
All access is user-scoped; callers reach it only through the MemoryGate.

Every signal is durable: the vector index, the keyword index, the entity index, and the
episodic records themselves each live in SQLite, so recall survives a process restart. Episodic
rehydration reads the full record from ``EpisodicStore`` -- never a subset carried in a vector
payload -- so a memory recovered after a restart is exactly the one that was stored.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import datetime
from itertools import islice

import structlog

from morgan_brain.memory.checked_embedder import CheckedEmbedder
from morgan_brain.memory.checkpoints import (
    CHECKPOINT_PREDICATE,
    AmbiguousCheckpoint,
    StaleCheckpoint,
)
from morgan_brain.memory.credentials import refuse_credentials
from morgan_brain.memory.embedder import Embedder
from morgan_brain.memory.errors import EvidenceChanged
from morgan_brain.memory.evidence import ScopedEvidenceReader, fact_memory, fact_text
from morgan_brain.memory.gate import (
    ChangedSinceSnapshot,
    EvidenceResult,
    ForgetReport,
    RecallOutcome,
    RecallReason,
)
from morgan_brain.memory.knowledge.basis import (
    MAX_FACT_INPUTS,
    MAX_SOURCE_INPUTS,
    ConsolidationBasis,
    ConsolidationInput,
    ConsolidationInputLimit,
    SourceBasis,
    StaleConsolidationProposal,
    event_fingerprint,
    fact_fingerprint,
)
from morgan_brain.memory.knowledge.extract import (
    content_words,
    extract_entity_names,
    shared_words,
    words,
)
from morgan_brain.memory.recall import language
from morgan_brain.memory.recall.floor import MIN_RESULTS_TO_JUDGE, answer_margin, should_answer
from morgan_brain.memory.recall.fusion import reciprocal_rank_fusion
from morgan_brain.memory.revisions import EventCandidates, RevisionError, RevisionResolver, instant
from morgan_brain.memory.store import erasure as erasure_store
from morgan_brain.memory.store import projects
from morgan_brain.memory.store import tables as registry
from morgan_brain.memory.store.db import read_transaction, write_transaction
from morgan_brain.memory.store.entities import EntityIndex, delete_entities
from morgan_brain.memory.store.episodic import EpisodicStore, delete_memories
from morgan_brain.memory.store.fts import FtsIndex, delete_keywords
from morgan_brain.memory.store.history import SessionHistoryStore, delete_history
from morgan_brain.memory.store.projects import delete_project
from morgan_brain.memory.store.tables import Deleter, Erasure
from morgan_brain.memory.store.temporal import SqliteTemporalStore, delete_facts
from morgan_brain.memory.store.vectors import (
    SqliteVectorIndex,
    VectorHit,
    VectorRecord,
    delete_meta,
    delete_vec_items,
    space_deleter,
    vector_rowids,
)
from morgan_brain.models import (
    PERSONAL_PROJECT,
    Entity,
    Memory,
    MemoryKind,
    MemoryQuery,
    MemorySource,
    MemoryStatus,
    Message,
    Role,
    TemporalFact,
)
from morgan_brain.providers.wire import EmbedOutcome, ProviderRefused, ProviderUnreachable

log = structlog.get_logger("recall")
_forget_log = structlog.get_logger("forget")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
        ).fetchone()
        is not None
    )


#: Each table ``store/tables.py`` registers, by name, mapped to the deleter of the store that
#: owns it. Another embedding space's vec0 table, named in ``embedding_spaces``, is erased by
#: ``vectors.space_deleter`` for that name instead. A store that registers a table maps its
#: deleter here; ``forget()`` refuses a registered table it finds no deleter for.
_DELETERS: dict[str, Deleter] = {
    "memories": delete_memories,
    "facts": delete_facts,
    "memory_entities": delete_entities,
    "vec_meta": delete_meta,
    "vec_items": delete_vec_items,
    "fts_memories": delete_keywords,
    "session_history": delete_history,
    "projects": delete_project,
}


def _erasure_plan(conn: sqlite3.Connection) -> tuple[list[tuple[str, Deleter]], list[str]]:
    """Each registered table *conn* has, with its store's deleter; and the tables
    ``project_tables`` registers that *conn* does not have.

    Every table is resolved before ``forget()`` deletes anything, so a present table with no
    deleter -- or an embedding space's table without the ``user_id`` and ``project`` columns
    its deleter erases by -- raises here, by name, with nothing erased. An absent table of
    ``NAME_KEYED_PROJECT_TABLES`` is passed over and not reported: ``tables_skipped`` names
    the tables with a ``project`` column. The plan erases the name-keyed tables last: the
    ``projects`` row goes only once no project-keyed table holds a row of the project.
    """
    registered = registry.project_tables(conn)
    skipped = [t for t in registered if not _table_exists(conn, t)]
    present = [t for t in registered if t not in skipped]
    present += [t for t in registry.NAME_KEYED_PROJECT_TABLES if _table_exists(conn, t)]
    spaces = set(registry.space_tables(conn))
    plan: list[tuple[str, Deleter]] = []
    unresolved: list[str] = []
    for table in present:
        deleter = _DELETERS.get(table)
        if deleter is not None:
            plan.append((table, deleter))
        elif table not in spaces:
            unresolved.append(
                f"{table} has no deleter (its store's belongs in memory/module.py's _DELETERS)"
            )
        elif (deleter := space_deleter(conn, table)) is not None:
            plan.append((table, deleter))
        else:
            unresolved.append(
                f"{table}, an embedding space's table, has no user_id and project columns to "
                "erase by"
            )
    if unresolved:
        raise RuntimeError(
            "forget() erased nothing: it cannot erase every registered table: "
            + "; ".join(unresolved)
        )
    return plan, skipped


def _truncate_wal(conn: sqlite3.Connection) -> None:
    """Empty the write-ahead log, whose frames hold what the erasure deleted until they are
    overwritten. A connection in the middle of a read keeps SQLite from truncating it. The
    erasure has committed by then, so that is a warning naming the log, never a failure."""
    busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    if busy:
        main = next(r["file"] for r in conn.execute("PRAGMA database_list") if r["name"] == "main")
        _forget_log.warning(
            "forget.wal-not-truncated",
            wal=f"{main}-wal",
            reason="another connection is reading the database",
            hint="the erased rows stay in the database file and its log until a later checkpoint "
            "completes, once no connection is reading",
        )


class MemoryModule:
    def __init__(
        self,
        *,
        embedder: Embedder | None,
        vectors: SqliteVectorIndex,
        temporal: SqliteTemporalStore,
        clock: Callable[[], datetime],
        fts: FtsIndex,
        entities: EntityIndex,
        episodics: EpisodicStore,
        floor_margin: float | None = None,
        query_prefix: str = "",
    ) -> None:
        # store() and forget() are each one transaction on the episodic store's connection. An
        # index on any other connection would commit on its own, outside that transaction, and
        # forget() would never reach it -- so a module assembled that way is refused.
        index_connections = {
            "vectors": vectors._conn,
            "temporal": temporal._conn,
            "fts": fts._conn,
            "entities": entities._conn,
        }
        strays = sorted(name for name, c in index_connections.items() if c is not episodics._conn)
        if strays:
            raise ValueError(
                "every index must share the episodic store's connection; "
                f"not shared: {', '.join(strays)}"
            )
        # None: no embedding model is configured. Memories are stored without a vector, for
        # `morgan reembed` to add, and every recall is by keyword.
        self._embedder = embedder
        self._vectors = vectors
        self._temporal = temporal
        self._clock = clock
        self._fts = fts
        self._entities = entities
        self._episodics = episodics
        self._floor_margin = floor_margin
        self._query_prefix = query_prefix

    @property
    def _conn(self) -> sqlite3.Connection:
        """The one connection every index shares, so a write across indexes is one transaction."""
        return self._episodics._conn

    def write_transaction(self) -> AbstractContextManager[None]:
        """One atomic write across every call made inside the block. See ``store.db``."""
        return write_transaction(self._conn)

    def capture_erasure_generation(self) -> int:
        if self._conn.in_transaction:
            raise ValueError("Preparation requires no active transaction")
        return erasure_store.read_generation(self._conn)

    async def _prepare_event(
        self, memory: Memory, *, allow_replay: bool, expected_generation: int | None = None
    ) -> tuple[Memory, Memory | None, int]:
        """Validate identity, then screen and embed a copy under its erasure generation."""
        if self._conn.in_transaction:
            raise ValueError("Event preparation requires no active transaction")
        with read_transaction(self._conn):
            if expected_generation is None:
                generation = erasure_store.read_generation(self._conn)
            else:
                generation = erasure_store.require_generation(self._conn, expected_generation)
            original = memory.model_copy(deep=True)
            original.revises_event_ids = sorted(original.revises_event_ids)
            original.revision_root_id = RevisionResolver(
                self._episodics, conn=self._conn, at=self._clock()
            ).validate_parents(original)
            if self._episodics.check_replay(original) is not None:
                if not allow_replay:
                    raise ValueError("Atomic turn events must be new; turn replay is not supported")
                return original, None, generation
            self._check_fact_identity(original)
        refuse_credentials(original.content)
        prepared = original.model_copy(deep=True)
        if prepared.created_at is None:
            prepared.created_at = self._clock()
        if not prepared.entities:
            prepared.entities = [Entity(name=n) for n in extract_entity_names(prepared.content)]
        if self._embedder is not None:
            prepared.embedding = await self._embedder.embed(prepared.content)
        return original, prepared, generation

    def _check_fact_identity(self, memory: Memory) -> None:
        if self._conn.execute(
            "SELECT 1 FROM facts WHERE id=? AND user_id=? AND project=?",
            (memory.id, memory.user_id, memory.project),
        ).fetchone():
            raise ValueError("event ID is already used by a fact")

    async def _persist_prepared_event(
        self, original: Memory, memory: Memory, *, allow_replay: bool
    ) -> None:
        """SQLite-only calls; the caller owns the write transaction, with no external await."""
        memory.revision_root_id = RevisionResolver(
            self._episodics, conn=self._conn, at=self._clock()
        ).validate_parents(original)
        if self._episodics.check_replay(original) is not None:
            if not allow_replay:
                raise ValueError("Atomic turn events must be new; turn replay is not supported")
            return
        self._check_fact_identity(original)
        vector = memory.embedding
        if vector is None and self._embedder is not None:
            raise ValueError("Prepared memory requires an embedding")
        registered_at = self._clock()
        memory.recorded_at = self._clock()
        projects.register(self._conn, memory.project, now=registered_at)
        self._episodics.put(memory)
        if vector is not None:
            await self._vectors.upsert(
                VectorRecord(
                    id=memory.id,
                    user_id=memory.user_id,
                    project=memory.project,
                    vector=vector,
                    payload={"content": memory.content, "user_id": memory.user_id},
                    status=memory.status,
                    scope=memory.scope,
                    author_id=memory.author_id,
                )
            )
        self._fts.add(
            memory.id,
            memory.content,
            user_id=memory.user_id,
            project=memory.project,
            status=memory.status,
            scope=memory.scope,
            author_id=memory.author_id,
        )
        self._entities.add(
            memory.id,
            [e.name for e in memory.entities],
            user_id=memory.user_id,
            project=memory.project,
        )

    async def store(
        self,
        memory: Memory,
        *,
        expected_generation: int | None = None,
        evidence_basis: list[Memory] | None = None,
    ) -> str:
        """Prepare outside the lock, then atomically persist every index.

        ``EvidenceChanged`` when a record of *evidence_basis* changed before the write.
        """
        if expected_generation is not None and (
            not isinstance(expected_generation, int)
            or isinstance(expected_generation, bool)
            or expected_generation < 0
        ):
            raise ValueError("Store requires a captured erasure generation")
        original, prepared, generation = await self._prepare_event(
            memory, allow_replay=True, expected_generation=expected_generation
        )
        if prepared is None:
            return original.id
        with write_transaction(self._conn):
            erasure_store.require_generation(self._conn, generation)
            if evidence_basis:
                await self._check_evidence_basis(
                    evidence_basis, owner=original.user_id, project=original.project
                )
            await self._persist_prepared_event(original, prepared, allow_replay=True)
        return original.id

    async def store_turn(
        self,
        memories: list[Memory],
        *,
        history: SessionHistoryStore,
        history_entries: list[tuple[str, str, Message]],
        expected_generation: int,
        evidence_basis: list[Memory] | None = None,
    ) -> None:
        """Exactly two new events and history rows, prepared before one atomic write."""
        if (
            not isinstance(expected_generation, int)
            or isinstance(expected_generation, bool)
            or expected_generation < 0
        ):
            raise ValueError("Atomic turn requires a captured erasure generation")
        if len(memories) != 2 or len(history_entries) != 2:
            raise ValueError("Atomic turn requires exactly two events and history rows")
        if self._conn.in_transaction:
            raise ValueError("Atomic turn preparation requires no active transaction")
        memories = [memory.model_copy(deep=True) for memory in memories]
        history_entries = [
            (key, context, message.model_copy(deep=True))
            for key, context, message in history_entries
        ]
        if evidence_basis is not None:
            if len(evidence_basis) > 32:
                raise ValueError("Atomic turn evidence basis is limited to 32 records")
            evidence_basis = [record.model_copy(deep=True) for record in evidence_basis]
        if not history.shares_connection(self._conn):
            raise ValueError("Atomic turn history must share the memory connection")
        if memories[0].id == memories[1].id:
            raise ValueError("Atomic turn event IDs must be distinct")
        scope = (memories[0].user_id, memories[0].project)
        for memory, (key, context, message), role in zip(
            memories, history_entries, (Role.USER, Role.ASSISTANT), strict=True
        ):
            if (memory.user_id, memory.project) != scope or (
                message.user_id,
                message.project,
                context,
            ) != (*scope, scope[1]):
                raise ValueError("Atomic turn ownership and context must match")
            if message.role is not role or message.content != memory.content:
                raise ValueError("Atomic turn history must match event content and roles")
            if not isinstance(key, str) or not key.startswith(f"{scope[0]}:"):
                raise ValueError("Atomic turn session must match its owner")
            if key != history_entries[0][0]:
                raise ValueError("Atomic turn history must share one session")
        if evidence_basis is not None and any(
            (record.user_id, record.project) != scope for record in evidence_basis
        ):
            raise ValueError("Atomic turn evidence basis must match its owner and context")
        erasure_store.require_generation(self._conn, expected_generation)
        # Refuse the entire turn before either event can reach an embedding backend.
        for memory in memories:
            refuse_credentials(memory.content)
        prepared = [
            await self._prepare_event(
                memory, allow_replay=False, expected_generation=expected_generation
            )
            for memory in memories
        ]
        with write_transaction(self._conn):
            erasure_store.require_generation(self._conn, expected_generation)
            if evidence_basis:
                await self._check_evidence_basis(evidence_basis, owner=scope[0], project=scope[1])
            for original, event, _generation in prepared:
                if event is None:
                    raise ValueError("Atomic turn preparation requires new events")
                await self._persist_prepared_event(original, event, allow_replay=False)
            for key, context, message in history_entries:
                history.append(key, message, project=context)

    async def _check_evidence_basis(
        self, evidence_basis: list[Memory], *, owner: str, project: str
    ) -> None:
        """SQL-only validation inside the write transaction; no provider I/O."""
        if not self._conn.in_transaction:
            raise ValueError("Evidence validation requires an active transaction")
        basis_at = self._clock()
        resolved = await self.evidence(
            user_id=owner,
            project=project,
            evidence_ids=[record.id for record in evidence_basis],
            effective_at=basis_at,
        )
        if any(
            record.kind is MemoryKind.SEMANTIC
            and (
                (record.valid_from is not None and instant(record.valid_from) > instant(basis_at))
                or (record.valid_to is not None and instant(record.valid_to) <= instant(basis_at))
            )
            for record in resolved.records
        ):
            raise EvidenceChanged()
        excluded = {"embedding", "entities", "importance"}
        expected = {
            record.id: record.model_dump(mode="json", exclude=excluded) for record in evidence_basis
        }
        actual = {
            record.id: record.model_dump(mode="json", exclude=excluded)
            for record in resolved.records
        }
        if resolved.missing_ids or expected != actual:
            raise EvidenceChanged()

    async def get(self, memory_id: str, *, user_id: str) -> Memory | None:
        """One memory by id, scoped to its owner.

        The id alone would be enough to find the row; the owner check is what stops an id
        guessed or carried over from another scope from reading across it.
        """
        memory = self._episodics.get(memory_id)
        return memory if memory is not None and memory.user_id == user_id else None

    async def check_embedding_space(self) -> None:
        """Re-check the active embedding space right now, for an import's canary.

        Delegates to the embedder's own ``check()`` when it is a ``CheckedEmbedder`` --
        ``FakeEmbedder``, the hash stub, answers no model and checks nothing, the same as
        every other call this module makes to it, so this is a no-op then.
        """
        if isinstance(self._embedder, CheckedEmbedder):
            await self._embedder.check()

    async def recall(self, query: MemoryQuery) -> RecallOutcome:
        while (outcome := await self._recall_once(query)) is None:
            pass  # The vectors were replaced while the query was embedded: ask again.
        return outcome

    async def _recall_once(self, query: MemoryQuery) -> RecallOutcome | None:
        """One attempt, or None when the query's vector may belong to a replaced embedding space:
        ``morgan reembed`` advances the erasure generation, as ``forget`` does."""
        if self._embedder is None:
            query = query.model_copy(update={"keyword_only": True})
        project = _one_project(query)
        generation = erasure_store.generation_for_reading(self._conn)
        embed_started = time.monotonic()
        q_vector = None if query.keyword_only else await self._query_vector(query)
        embed_elapsed = time.monotonic() - embed_started
        with read_transaction(self._conn):
            if q_vector and erasure_store.generation_for_reading(self._conn) != generation:
                return None
            resolver = RevisionResolver(
                self._episodics, conn=self._conn, at=query.effective_at or self._clock()
            )
            candidates = resolver.ranked_candidates(
                user_id=query.user_id,
                project=None if query.all_projects else query.project,
                beside=PERSONAL_PROJECT if query.include_personal else None,
            )
            vec_hits: list[VectorHit] = []
            verdict: RecallReason | None = "keyword_only"
            if q_vector is not None:
                vec_hits = await self._vectors.search(
                    user_id=query.user_id,
                    vector=q_vector,
                    # A narrow recall still fetches the background the floor compares against.
                    top_k=max(query.top_k * 2, MIN_RESULTS_TO_JUDGE),
                    project=project,
                    candidates=candidates,
                )
                # The floor judges on vector evidence alone, so it rules before anything else
                # is gathered: a decline returns nothing, facts included. Judged after the fact
                # merge, a decline dropped the facts along with the memories and said nothing
                # about why.
                verdict = self._floor_verdict(query, project, vec_hits, candidates=candidates)
            if verdict == "declined":
                return self._recall_done(
                    query, embed_elapsed, RecallOutcome([], abstained=True, reason="declined")
                )
            episodic = self._ranked_episodics(query, vec_hits, resolver, candidates)
            facts = await self._matching_facts(query, resolver)
            merged = _merge_facts_and_episodics(facts, episodic, query.top_k)
            # "empty" is decided on what comes back, facts included: a project holding only facts
            # answers with them, and "abstained" beside them would contradict the result.
            if not merged:
                outcome = RecallOutcome([], abstained=True, reason="empty")
            else:
                outcome = RecallOutcome(merged, abstained=False, reason=verdict)
            return self._recall_done(query, embed_elapsed, outcome)

    def _ranked_episodics(
        self,
        query: MemoryQuery,
        vec_hits: list[VectorHit],
        resolver: RevisionResolver,
        candidates: EventCandidates,
    ) -> list[Memory]:
        """The memories of both searches in fused order, each with its revision state."""
        vector_ranking = [h.id for h in vec_hits[: query.top_k * 2]]
        fts_ranking = self._fts.search(
            query.text,
            user_id=query.user_id,
            top_k=query.top_k * 2,
            project=_one_project(query),
            candidates=candidates,
        )
        # The entity ranking is not fused. A stored name is in the memory's text, so the keyword
        # search already counts it; a third vote for the same evidence pushed paraphrased
        # answers down on a real archive (recall@8 0.83 fused, 0.90 not).
        fused_ids = reciprocal_rank_fusion([vector_ranking, fts_ranking])
        episodic = [m for m in (self._episodics.get(mid) for mid in fused_ids) if m is not None]
        # Defense in depth: every signal above is already project-scoped, but fusion resolves
        # ids through episodic rehydration, which isn't -- drop anything that slipped through.
        if (scopes := query.scopes()) is not None:
            episodic = [m for m in episodic if m.project in scopes]
        return [resolver.annotate(event) for event in episodic if resolver.is_leaf(event)]

    async def _matching_facts(
        self, query: MemoryQuery, resolver: RevisionResolver
    ) -> list[tuple[TemporalFact, str]]:
        """Currently-valid facts that share a content word with the query, the ones
        sharing most first. A fact has no vector, so its words are the only evidence that it is
        about the question; without any it would take a place from a memory that ranked."""
        terms = content_words(query.text)
        current: list[TemporalFact] = []
        for project in query.scopes() or (None,):
            current += await self._temporal.current_facts(
                user_id=query.user_id, project=project, at=resolver.at
            )
        matched = [
            (score, fact) for fact in current if (score := shared_words(terms, fact_text(fact)))
        ]
        matched.sort(key=lambda row: -row[0])
        facts: list[tuple[TemporalFact, str]] = []
        for _, fact in matched:
            if len(facts) == query.top_k:
                break  # no more can be placed, and each support state costs a lookup
            state = resolver.support_state(fact)
            if state not in ("inactive_support", "conflicted_support"):
                facts.append((fact, state))
        return facts

    async def _query_vector(self, query: MemoryQuery) -> list[float]:
        """The query's embedding; a failure is logged as this recall's outcome, then raised."""
        if self._embedder is None:
            raise RuntimeError("no embedding model is configured")
        started = time.monotonic()
        try:
            return await self._embedder.embed(self._query_prefix + query.text)
        except Exception as exc:
            outcome: EmbedOutcome = "error"
            if isinstance(exc, ProviderRefused):
                outcome = "refused"
            elif isinstance(exc, ProviderUnreachable):
                outcome = exc.outcome
            self._log_recall_done(query, time.monotonic() - started, outcome, reason=None)
            raise

    def _recall_done(
        self, query: MemoryQuery, embed_elapsed_seconds: float, outcome: RecallOutcome
    ) -> RecallOutcome:
        """Log ``recall.done`` for a recall that was answered, and return *outcome*.

        Every such path ends here, so the line carries the reason the caller is given."""
        embedded: EmbedOutcome | None = None if query.keyword_only else "ok"
        self._log_recall_done(query, embed_elapsed_seconds, embedded, reason=outcome.reason)
        return outcome

    def _log_recall_done(
        self,
        query: MemoryQuery,
        embed_elapsed_seconds: float,
        embed_outcome: EmbedOutcome | None,
        *,
        reason: RecallReason | None,
    ) -> None:
        """One line per recall -- answered, declined, or one whose embedding never came back:
        1a's availability trigger reads it, not memory, and a recall that failed to embed is
        exactly the case it counts. *reason* is the outcome's, and ``None`` when the embedding
        never came back, since there is no outcome then. `embed_outcome` is None and `degraded`
        true when the caller asked for keywords only."""
        log.info(
            "recall.done",
            embed_latency_ms=round(embed_elapsed_seconds * 1000, 1),
            embed_outcome=embed_outcome,
            degraded=True if query.keyword_only else None,
            reason=reason,
            query_language=language.of(query.text),
        )

    def _floor_verdict(
        self,
        query: MemoryQuery,
        project: str | None,
        vec_hits: list[VectorHit],
        *,
        candidates: EventCandidates,
    ) -> RecallReason | None:
        """The relevance floor's verdict: ``"declined"`` when this query found only the nearest
        of many unrelated things, ``None`` when it was judged and answered, or why it was not
        judged at all -- ``"no_floor"`` or ``"too_few_to_judge"``.

        Off unless a threshold is configured: the right value depends on the corpus and the
        embedding model, and shipping someone else's constant would reject real answers
        quietly. See ``recall.floor`` for why the test is a margin rather than a similarity.

        An exact entity match overrules the margin only when the memory it found is also one
        the vector search ranked within ``top_k``. The entity index is searched with every word
        of the question, so on a real corpus some word is nearly always stored on some memory:
        counting any match let 31 of 38 unanswerable questions through the floor on the
        owner's archive. A genuine identifier hit is ranked by the vector search too.
        """
        if self._floor_margin is None:
            return "no_floor"
        margin = answer_margin([h.score for h in vec_hits])
        if margin is None:
            # Fewer than floor.MIN_RESULTS_TO_JUDGE hits: no background to judge against, so
            # the results go back unjudged.
            return "too_few_to_judge"
        # words(), not split(): the index matches a name exactly, and a raw split leaves the
        # punctuation attached, so "harbor?" at the end of a question never matched "harbor".
        entity_ranking = self._entities.search(
            set(words(query.text)),
            user_id=query.user_id,
            top_k=query.top_k * 2,
            project=project,
            candidates=candidates,
        )
        ranked = {h.id for h in vec_hits[: query.top_k]}
        answered = should_answer(
            margin=margin,
            threshold=self._floor_margin,
            has_exact_match=any(memory_id in ranked for memory_id in entity_ranking),
        )
        return None if answered else "declined"

    def _source_basis(
        self, event_id: str, *, user_id: str, project: str, resolver: RevisionResolver
    ) -> tuple[Memory, SourceBasis]:
        event = self._episodics.get(event_id, user_id=user_id, project=project)
        if (
            event is None
            or event.kind is not MemoryKind.EPISODIC
            or event.status is not MemoryStatus.STORED
            or event.source not in (MemorySource.USER_STATED, MemorySource.TOOL_OBSERVED)
            or not resolver.is_leaf(event)
        ):
            raise StaleConsolidationProposal("Consolidation source is missing or inactive")
        family = resolver.family(event)
        if family.conflicted:
            raise StaleConsolidationProposal("Consolidation source has an unresolved conflict")
        return event, SourceBasis(
            event.id, event.revision_root_id or event.id, family.leaf_ids, event_fingerprint(event)
        )

    def newest_consolidation_sources(self, *, user_id: str, project: str) -> list[str]:
        """Up to ``MAX_SOURCE_INPUTS`` sources ``_source_basis`` accepts: the newest no fact cites,
        then the newest cited ones, so a run reaches what earlier runs left over.

        Newest by when Morgan recorded them, an event without that time by its own. A closed
        fact's source counts as cited: it stated what was since replaced. A conflicted source is
        skipped after the read, so it takes no place from an eligible older one."""
        # shortcut: a memory no fact was drawn from stays ahead of older ones, so 50 of them hide
        # the backlog; record a per-project cursor if that is ever measured.
        with read_transaction(self._conn):
            resolver = RevisionResolver(self._episodics, conn=self._conn, at=self._clock())
            candidates = resolver.ranked_candidates(user_id=user_id, project=project)
            ids = [row[0] for row in self._conn.execute(candidates.sql, candidates.params)]
            rows = self._conn.execute(
                "SELECT id FROM memories WHERE kind = 'episodic' "
                "AND source IN ('user_stated', 'tool_observed') "
                "AND id IN (SELECT value FROM json_each(?)) "
                "ORDER BY morgan_effective_us(COALESCE(recorded_at, created_at)) DESC, "
                "morgan_effective_us(created_at) DESC, id DESC",
                (json.dumps(ids),),
            )
            cited = self._temporal.cited_event_ids(user_id=user_id, project=project)
            ordered = sorted((row["id"] for row in rows), key=lambda source: source in cited)
            eligible = (
                event.id
                for event in (self._episodics.get(source) for source in ordered)
                if event is not None and not resolver.family(event).conflicted
            )
            return list(islice(eligible, MAX_SOURCE_INPUTS))

    async def capture_consolidation_basis(
        self, *, user_id: str, project: str, event_ids: list[str], generation: int
    ) -> ConsolidationInput:
        """Capture exact prompt inputs before external generation."""
        if len(event_ids) > MAX_SOURCE_INPUTS or len(set(event_ids)) != len(event_ids):
            raise ConsolidationInputLimit("Consolidation needs at most 50 distinct source IDs")
        with read_transaction(self._conn):
            if erasure_store.read_generation(self._conn) != generation:
                raise StaleConsolidationProposal(
                    "Consolidation preparation crossed a committed forget"
                )
            prepared_at = self._clock()
            resolver = RevisionResolver(self._episodics, conn=self._conn, at=prepared_at)
            sources = [
                self._source_basis(identity, user_id=user_id, project=project, resolver=resolver)
                for identity in event_ids
            ]
            facts = await self._consolidation_facts(user_id, project, resolver)
            if len(facts) > MAX_FACT_INPUTS:
                raise ConsolidationInputLimit(
                    "Consolidation fact inputs exceed the explicit 256 limit"
                )
            basis = ConsolidationBasis(
                user_id,
                project,
                generation,
                prepared_at,
                tuple(source for _, source in sources),
                fact_fingerprint(facts),
                tuple(sorted(fact.id for fact in facts)),
            )
            return ConsolidationInput(basis, tuple(event for event, _ in sources), tuple(facts))

    async def check_consolidation_basis(
        self, basis: ConsolidationBasis, *, effective_at: datetime | None = None
    ) -> datetime:
        """Caller holds the apply write transaction; no I/O may suspend here."""
        if not self._conn.in_transaction:
            raise RuntimeError("Consolidation basis must be checked inside its write transaction")
        effective_at = effective_at if effective_at is not None else self._clock()
        if erasure_store.read_generation(self._conn) != basis.generation:
            raise StaleConsolidationProposal("Consolidation proposal crossed a committed forget")
        resolver = RevisionResolver(self._episodics, conn=self._conn, at=effective_at)
        for expected in basis.sources:
            _, actual = self._source_basis(
                expected.event_id, user_id=basis.user_id, project=basis.project, resolver=resolver
            )
            if actual != expected:
                raise StaleConsolidationProposal("Consolidation source basis changed")
        # The complete current prompt inventory is compared, not only target IDs:
        # a new key or same-ID confidence/confirmation change can alter a proposal.
        facts = await self._consolidation_facts(basis.user_id, basis.project, resolver)
        if fact_fingerprint(facts) != basis.fact_fingerprint:
            raise StaleConsolidationProposal("Consolidation fact basis changed")
        return effective_at

    async def _consolidation_facts(
        self, user_id: str, project: str, resolver: RevisionResolver
    ) -> list[TemporalFact]:
        facts = await self._temporal.current_facts(user_id=user_id, project=project, at=resolver.at)
        return [
            fact
            for fact in facts
            if resolver.support_state(fact) not in ("inactive_support", "conflicted_support")
        ]

    async def upsert_fact(self, fact: TemporalFact, *, now: datetime | None = None) -> str:
        """Assert *fact*, registering its project in the same transaction.

        The registration is here rather than in the temporal store because ``projects`` is not
        that store's table: ``SqliteTemporalStore`` is built over connections that have no
        such table at all. The store's own ``write_transaction`` joins this one as a savepoint,
        so the fact and the row still commit or roll back together. The upsert is awaited but
        never suspends: it is SQL on this connection, nothing else, so nothing awaits real I/O
        while the write lock is held.
        """
        for text in (fact.subject, fact.predicate, fact.object):
            refuse_credentials(text)
        now = now if now is not None else self._clock()
        with write_transaction(self._conn):
            if self._episodics.get(fact.id, user_id=fact.user_id, project=fact.project) is not None:
                raise ValueError("fact ID is already used by an event")
            for event_id in fact.support_event_ids:
                event = self._episodics.get(event_id, user_id=fact.user_id, project=fact.project)
                if (
                    event is None
                    or (event.user_id, event.project) != (fact.user_id, fact.project)
                    or event.kind is not MemoryKind.EPISODIC
                    or event.status is not MemoryStatus.STORED
                    or event.source not in (MemorySource.USER_STATED, MemorySource.TOOL_OBSERVED)
                ):
                    raise ValueError("fact support requires scoped source events")
            if (
                fact.support_event_ids
                and RevisionResolver(self._episodics, conn=self._conn, at=now).support_state(fact)
                != "current"
            ):
                raise RevisionError("stale_revision_basis")
            projects.register(self._conn, fact.project, now=now)
            return await self._temporal.upsert_fact(fact, now=now)

    async def put_checkpoint_fact(self, fact: TemporalFact, *, expected_fact_id: str | None) -> str:
        """Create-only or compare-and-swap the structural checkpoint head under lock."""
        with write_transaction(self._conn):
            now = self._clock()
            heads = await self._temporal.current_facts(
                user_id=fact.user_id, project=fact.project, subject=fact.subject
            )
            heads = [head for head in heads if head.predicate == CHECKPOINT_PREDICATE]
            if not heads:
                effective = await self._temporal.current_facts(
                    user_id=fact.user_id, project=fact.project, subject=fact.subject, at=now
                )
                heads = [head for head in effective if head.predicate == CHECKPOINT_PREDICATE]
            if [head.id for head in heads] != (
                [] if expected_fact_id is None else [expected_fact_id]
            ):
                raise StaleCheckpoint(
                    "checkpoint head changed; prepare against the current fact ID"
                )
            return await self.upsert_fact(fact, now=now)

    async def checkpoint_fact(
        self, *, user_id: str, project: str, subject: str
    ) -> TemporalFact | None:
        """Return the effective checkpoint even when its basis requires rebuilding."""
        with read_transaction(self._conn):
            now = self._clock()
            facts = await self._temporal.current_facts(
                user_id=user_id, project=project, subject=subject, at=now
            )
            facts = [fact for fact in facts if fact.predicate == CHECKPOINT_PREDICATE]
            if not facts:
                return None
            if len(facts) != 1:
                raise AmbiguousCheckpoint([fact.id for fact in facts])
            fact = facts[0]
            state = RevisionResolver(self._episodics, conn=self._conn, at=now).support_state(fact)
            return fact.model_copy(update={"support_state": state})

    async def evidence(
        self,
        *,
        user_id: str,
        project: str,
        evidence_ids: list[str],
        effective_at: datetime | None = None,
    ) -> EvidenceResult:
        return await ScopedEvidenceReader(
            self._episodics, self._temporal, conn=self._conn
        ).evidence(
            user_id=user_id,
            project=project,
            evidence_ids=evidence_ids,
            effective_at=effective_at or self._clock(),
        )

    async def record_project(
        self, project: str, *, classification: str, remote: str | None, root: str | None
    ) -> bool:
        """Record what repository *project* is; ``False`` when it has no row to record it in.

        One statement under the write lock (``store/projects.py::record``). A CLI write from
        inside a repository is the only caller: an MCP server never sees the client's checkout.
        """
        with write_transaction(self._conn):
            return projects.record(
                self._conn,
                project,
                classification=classification,
                remote=remote,
                root=root,
            )

    async def current_facts(
        self,
        *,
        user_id: str,
        subject: str | None = None,
        project: str | None = PERSONAL_PROJECT,
        all_projects: bool = False,
        effective_at: datetime | None = None,
    ) -> list[TemporalFact]:
        resolved_project = None if all_projects else project
        with read_transaction(self._conn):
            resolver = RevisionResolver(
                self._episodics, conn=self._conn, at=effective_at or self._clock()
            )
            facts = await self._temporal.current_facts(
                user_id=user_id, subject=subject, project=resolved_project, at=resolver.at
            )
            result = []
            for fact in facts:
                state = resolver.support_state(fact)
                if state not in ("inactive_support", "conflicted_support"):
                    result.append(fact.model_copy(update={"support_state": state}))
            return result

    async def close_fact(
        self, fact_id: str, *, user_id: str, project: str, now: datetime | None = None
    ) -> None:
        resolved_now = now if now is not None else self._clock()
        await self._temporal.close_fact(fact_id, user_id=user_id, project=project, now=resolved_now)

    async def set_confidence(
        self, fact_id: str, *, user_id: str, project: str, value: float
    ) -> None:
        await self._temporal.set_confidence(fact_id, user_id=user_id, project=project, value=value)

    async def distinct_projects(self, user_id: str) -> list[str]:
        """Return the distinct project names *user_id* has stored memories under."""
        return self._episodics.distinct_projects(user_id)

    def recorded_project(self, project: str) -> projects.Project | None:
        return projects.get(self._conn, project)

    async def consolidate_enabled(self, project: str) -> bool:
        """``False`` only when *project*'s ``projects`` row says ``consolidate_enabled = 0``;
        a project with no row (``store/projects.py::get``) is consolidated."""
        row = projects.get(self._conn, project)
        return row is None or row.consolidate_enabled

    def data_version(self) -> int:
        return int(self._conn.execute("PRAGMA data_version").fetchone()[0])

    async def forget(
        self,
        *,
        user_id: str,
        project: str,
        all_projects: bool = False,
        unchanged_since: int | None = None,
    ) -> ForgetReport:
        """Erase everything *user_id* stored under *project*, or with *all_projects* under every
        project, in one transaction.

        *unchanged_since* is a ``data_version()`` read before the caller's snapshot. It is
        compared under the write lock: a memory another process stored after the snapshot would
        be erased with no copy anywhere, so nothing is erased and ``ChangedSinceSnapshot`` says
        to run the command again.

        Walks the registry in ``store/tables.py``: each table ``project_tables`` or
        ``NAME_KEYED_PROJECT_TABLES`` names is erased by the deleter its store owns
        (``_erasure_plan``). Every table is resolved before any row is deleted, so a
        registered table with no deleter stops the erasure by name with nothing erased. A
        registered table absent here -- ``session_history``, opened only by
        ``build_memory_context`` -- is named in ``report.tables_skipped`` rather than counted
        as zero. Every index lives in the same SQLite database, so the whole erasure is one
        write transaction; once it has committed, the database is vacuumed and its write-ahead
        log truncated (`_truncate_wal`).
        """
        conn = self._conn
        if conn.in_transaction:
            # The erasure is followed by a VACUUM, which SQLite refuses inside a transaction.
            # Nested in a caller's write, forget() would erase, fail at the vacuum, and have the
            # erasure rolled back with the caller's block -- so it refuses before touching anything.
            raise RuntimeError(
                "forget() cannot run inside a write transaction: it vacuums the database once "
                "the erasure has committed"
            )

        report = ForgetReport()
        with write_transaction(conn):
            if unchanged_since is not None and self.data_version() != unchanged_since:
                raise ChangedSinceSnapshot
            plan, report.tables_skipped = _erasure_plan(conn)
            erasure_store.advance_generation(conn)
            report.projects = (
                self._episodics.distinct_projects(user_id) if all_projects else []
            ) or [project]
            for name in report.projects:
                self._erase(plan, report, user_id=user_id, project=name)

        conn.execute("VACUUM")  # cannot run inside a transaction
        _truncate_wal(conn)
        return report

    def _erase(
        self,
        plan: list[tuple[str, Deleter]],
        report: ForgetReport,
        *,
        user_id: str,
        project: str,
    ) -> None:
        """Erase one project inside ``forget``'s transaction and add what went to *report*.

        The ids are selected under the write lock, which the transaction holds from its first
        statement. Selected before it, a memory another process stored in between would be
        absent from the list, survive the erasure, and be reported as erased.
        """
        conn = self._conn
        ids = [
            str(r["id"])
            for r in conn.execute(
                "SELECT id FROM memories WHERE user_id = ? AND project = ?", (user_id, project)
            )
        ]
        memory_ids = json.dumps(ids)
        erasure = Erasure(
            user_id=user_id,
            project=project,
            memory_ids=memory_ids,
            vector_rowids=vector_rowids(conn, memory_ids, user_id, project),
        )
        erased = {table: delete(conn, erasure) for table, delete in plan}
        # The report counts what the owner asked to erase: memories, facts and history. The
        # index rows follow from the memories, and a `projects` row is none of the three.
        report.memories += len(ids)
        report.facts += erased.get("facts", 0)
        report.history += erased.get("session_history", 0)


#: The share of the window episodic memories are guaranteed when they exist. Facts may use
#: the whole window when little else comes back, so the reservation costs nothing on a
#: project with no episodic hits -- it only stops facts from evicting memories that matched.
_EPISODIC_RESERVE = 0.5


def _one_project(query: MemoryQuery) -> str | None:
    """The project to filter an index by. ``None`` is no filter at the store layer: for the
    cross-project escape hatch, and for two projects, whose scope the candidates hold."""
    scopes = query.scopes()
    return scopes[0] if scopes is not None and len(scopes) == 1 else None


def _merge_facts_and_episodics(
    facts: list[tuple[TemporalFact, str]], episodic: list[Memory], top_k: int
) -> list[Memory]:
    """Facts first, best match first, but never so many that a ranked memory is pushed out of
    the window: verbatim memories answer better than facts extracted from them."""
    reserved = min(len(episodic), int(top_k * _EPISODIC_RESERVE))
    placed = [
        fact_memory(fact).model_copy(update={"support_state": state})
        for fact, state in facts[: max(top_k - reserved, 0)]
    ]
    return (placed + episodic)[:top_k]
