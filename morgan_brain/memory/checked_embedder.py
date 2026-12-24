"""The embedder that proves, on a process's first call, that the model answering is the one that
wrote the stored vectors.

Two embedding models of the same width are indistinguishable by width: swapping one in leaves
every stored vector searched by a model that never wrote it -- wrong answers, no error. The
active embedding space (``store/spaces.py``) records the vectors of five fixed strings
(``fingerprint.py``); this wrapper appends those strings to the first request the process
sends, splits them off the answer, and refuses by name when they fall outside the measured
tolerance. No extra round trip: the check rides on a request that was being sent anyway, so a
cold embedding host loads its model once, not twice.

A space whose fingerprint is not recorded yet is not trusted for going first. The same request
carries a sample of stored memories' texts, and the fingerprint is recorded only when their
fresh vectors match the stored ones; a space with no stored rows records it directly, since
there is nothing yet to be wrong about. A database with no space at all -- one waiting for
``morgan migrate`` -- is held to the same sample, and records nothing.

Once per process for a recorded fingerprint and tolerance at an endpoint/model, at module
level: ``morgan-mcp`` builds a context per tool call, while the CLI checks once per command.
An integer space id alone cannot identify a space across independent or restored databases.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from itertools import count

import structlog

from morgan_brain.config import Settings
from morgan_brain.memory import fingerprint
from morgan_brain.memory.embedder import Embedder
from morgan_brain.memory.store import spaces, vectors
from morgan_brain.memory.store.transactions import write_transaction
from morgan_brain.providers.wire import EmbeddingSpaceMismatch

log = structlog.get_logger("embedding-space")

#: Vectors are stored as float32, where a smaller squared length underflows to zero.
_SMALLEST_NORM_SQUARED = 1e-37

#: ``sample(n)``: up to *n* stored memories, each as (its text, the vector stored for it).
Sample = Callable[[int], list[tuple[str, list[float]]]]

#: The spaces this process has proven, including their persisted fingerprint and tolerance.
#: A NULL fingerprint is never cached: it still needs its own stored-row validation.
#: A key is added only once its check passed: a refused check stays unproven, so every later
#: call is checked and refused again rather than handed a vector from the wrong model.
_CheckKey = tuple[str, str, int, int, bytes | None, float]
_checked: set[_CheckKey] = set()

# Revocation covers every tolerance for the same space. Stamps also fence requests that
# started before a NULL fingerprint was recorded and only learn its final identity later.
_ProofIdentity = tuple[str, str, int, int, bytes | None]
_revoked_at: dict[_ProofIdentity, int] = {}
_proof_stamps = count(1)

#: The vec0 table of a database old enough to have no space recorded.
_UNREGISTERED_TABLE = "vec_items"

#: The (endpoint, model, database file)s with no active space whose stored sample this process
#: has already checked, and reported.
_unregistered: set[tuple[str, str, str]] = set()


def _utcnow() -> datetime:
    return datetime.now(UTC)


class CheckedEmbedder:
    """An ``Embedder`` that checks the active embedding space on the process's first call.

    *endpoint* is where *inner* sends its requests and *setting* the variable that addresses
    it; ``providers/factory.py::build_embedder``, which decided both, passes them in, and every
    refusal names that setting. *sample* is where the stored rows come from when the
    fingerprint is not recorded yet; ``None`` reads them from the database
    (``vectors.stored_sample`` over the active space's table).
    """

    def __init__(
        self,
        inner: Embedder,
        *,
        conn: sqlite3.Connection,
        settings: Settings,
        endpoint: str,
        setting: str,
        sample: Sample | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._inner = inner
        self._conn = conn
        self._url = endpoint
        self._setting = setting
        self._model = settings.embedding_model
        self._tolerance = settings.embedding_fingerprint_tolerance
        self._sample_rows = settings.embedding_fingerprint_sample_rows
        self._sample = sample
        self._clock = clock

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        space = spaces.active(self._conn)
        if space is None:
            if self._unregistered_key() in _unregistered:
                return await self._inner.embed_batch(texts)
        elif self._check_key(space) in _checked:
            return await self._proven_call(space, texts)
        return await self._first_call(space, texts)

    async def _proven_call(
        self, space: spaces.EmbeddingSpace, texts: list[str]
    ) -> list[list[float]]:
        """A later call: no strings ride along, but an answer no space could hold still ends
        this process's proof, so the call after it is checked in full."""
        answered = await self._inner.embed_batch(texts)
        try:
            self._require_answers(space, answered, expected_count=len(texts))
        except EmbeddingSpaceMismatch:
            self._revoke(space)
            raise
        return answered

    async def verify(self) -> None:
        """Run the first-call check now, with no text of the caller's riding on it.

        ``morgan migrate`` calls it at the end of its wave, so the fingerprint is recorded
        while the owner watches rather than on the next recall. The request carries the five
        strings, and the stored sample when the fingerprint is not recorded yet; it records,
        matches or refuses exactly as a first call would. Sends nothing when no space is
        active, or when this process has already proven it.
        """
        space = spaces.active(self._conn)
        if space is None or self._check_key(space) in _checked:
            return
        await self._first_call(space, [])

    async def check(self) -> None:
        """Re-check the active space right now, never short-circuited by ``_checked``.

        ``memory/module.py::MemoryModule.check_embedding_space`` calls this for the import
        canary: every ``MORGAN_IMPORT_CANARY_EVERY`` memories an import stores, and
        once more at the end, so a model that is *still* wrong when a check runs is caught
        within one stretch rather than only once every memory since is a suspect. It does not
        catch a vector that was wrong only in between checks and has since recovered --
        ``morgan doctor --vectors``'s full re-embed sample is what that needs.

        Sends the five fingerprint strings alone, in their own small call -- no memory content
        rides along, unlike a process's first call -- and compares the answer against the
        recorded fingerprint with the same comparison and tolerance ``embed_batch``'s first
        call uses, after the same answer-count guard ``_first_call`` applies to its own request
        (a wrong count cannot even be lined up against the fingerprint string by string). It
        never records: no active space, or a real space with no fingerprint recorded yet, has
        nothing to compare a fresh embedding against, so it fails closed, raising
        ``EmbeddingSpaceMismatch`` by name -- every failure here does, never a bare
        ``ValueError`` -- rather than passing silently.
        """
        space = spaces.active(self._conn)
        if space is None:
            raise EmbeddingSpaceMismatch.no_active_space(setting=self._setting)
        if space.fingerprint is None:
            self._revoke(space)
            raise EmbeddingSpaceMismatch.no_fingerprint(
                space_id=space.id, model=space.model, dims=space.dims, setting=self._setting
            )
        # A failed canary must revoke the earlier proof, including failures of the
        # request itself. Subsequent calls must check again before using this space.
        started = self._revoke(space)
        strings = list(fingerprint.STRINGS)
        try:
            answered = await self._inner.embed_batch(strings)
            self._require_answers(space, answered, expected_count=len(strings))
            self._require_fingerprint(space, space.fingerprint, answered)
        except BaseException:
            self._revoke(space)
            raise
        self._cache_proof(space, space, started)

    def _proof_identity(self, space: spaces.EmbeddingSpace) -> _ProofIdentity:
        return (
            self._url,
            self._model,
            space.dims,
            space.id,
            space.fingerprint,
        )

    def _unregistered_key(self) -> tuple[str, str, str]:
        _, _, file = self._conn.execute("PRAGMA database_list").fetchone()
        return (self._url, self._model, file)

    def _check_key(self, space: spaces.EmbeddingSpace) -> _CheckKey:
        return (*self._proof_identity(space), self._tolerance)

    def _revoke(self, space: spaces.EmbeddingSpace) -> int:
        identity = self._proof_identity(space)
        stamp = next(_proof_stamps)
        _revoked_at[identity] = stamp
        _checked.difference_update({key for key in _checked if key[:-1] == identity})
        return stamp

    def _cache_proof(
        self, initial: spaces.EmbeddingSpace, verified: spaces.EmbeddingSpace, started: int
    ) -> None:
        if all(
            _revoked_at.get(self._proof_identity(space), 0) <= started
            for space in (initial, verified)
        ):
            _checked.add(self._check_key(verified))

    async def _first_call(
        self, space: spaces.EmbeddingSpace | None, texts: list[str]
    ) -> list[list[float]]:
        """Send *texts* with the five strings (and, for an unrecorded fingerprint, the stored
        sample) appended; check what came back; return the caller's own vectors."""
        started = next(_proof_stamps)
        try:
            return await self._checked_first_call(space, texts, started)
        except BaseException:
            if space is not None:
                self._revoke(space)
                if space.fingerprint is None:
                    # Another first call may have recorded this database's fingerprint
                    # while we awaited. Revoke that proof too, without masking the failure
                    # if the connection itself has since become unusable.
                    with suppress(sqlite3.Error):
                        current = spaces.active(self._conn)
                        if current is not None and current.id == space.id:
                            self._revoke(current)
            raise

    async def _checked_first_call(
        self, space: spaces.EmbeddingSpace | None, texts: list[str], started: int
    ) -> list[list[float]]:
        rows = self._sample_of(space) if space is None or space.fingerprint is None else []
        inputs = [*texts, *(text for text, _ in rows), *fingerprint.STRINGS]
        answered = await self._inner.embed_batch(inputs)
        if len(answered) != len(inputs):
            raise ValueError(
                f"the embedding model at {self._setting} answered {len(answered)} "
                f"vectors for {len(inputs)} inputs"
            )
        own = answered[: len(texts)]
        fresh_rows = answered[len(texts) : len(texts) + len(rows)]
        fresh_strings = answered[len(texts) + len(rows) :]

        if space is None:
            # Opening a writable database registers its space; one waiting for `morgan
            # migrate` has none until it runs. It is read-only until then, and recall must
            # keep working on it -- for the model that wrote its vectors.
            cosines = self._row_cosines(rows, fresh_rows)
            failed = len(cosines) - self._passing(cosines)
            if failed:
                raise EmbeddingSpaceMismatch.unregistered_rows(
                    setting=self._setting,
                    min_cosine=min(cosines),
                    tolerance=self._tolerance,
                    failed=failed,
                    compared=len(cosines),
                )
            log.warning(
                "embedding-space.none-registered",
                endpoint=self._url,
                model=self._model,
                sampled_rows=len(rows),
                hint="run `morgan migrate`; only a sample is checked until a space is registered",
            )
            _unregistered.add(self._unregistered_key())
            return own

        self._require_answers(space, answered)
        initial = space
        if space.fingerprint is not None:
            self._require_fingerprint(space, space.fingerprint, fresh_strings)
        else:
            space = self._record(space, fresh_strings, rows, fresh_rows)
        self._cache_proof(initial, space, started)
        return own

    def _sample_of(self, space: spaces.EmbeddingSpace | None) -> list[tuple[str, list[float]]]:
        if self._sample is None:
            table = _UNREGISTERED_TABLE if space is None else space.table_name
            return vectors.stored_sample(self._conn, table_name=table, n=self._sample_rows)
        return self._sample(self._sample_rows)[: self._sample_rows]

    def _require_answers(
        self,
        space: spaces.EmbeddingSpace,
        answered: list[list[float]],
        *,
        expected_count: int | None = None,
    ) -> None:
        """Every vector the model returned is the space's width, wholly finite and not zero.

        Checked before any cosine: a NaN component makes every cosine NaN, which no threshold
        can fail, and it would otherwise be handed to the caller or recorded as the space's
        fingerprint, after which every model would match it. A zero vector has no direction:
        recorded as the fingerprint, no model could ever be compared with it again.
        """
        if expected_count is not None and len(answered) != expected_count:
            raise EmbeddingSpaceMismatch.wrong_count(
                space_id=space.id,
                model=space.model,
                dims=space.dims,
                setting=self._setting,
                expected=expected_count,
                got=len(answered),
            )
        for vector in answered:
            if len(vector) != space.dims:
                raise EmbeddingSpaceMismatch.width(
                    space_id=space.id,
                    model=space.model,
                    dims=space.dims,
                    setting=self._setting,
                    got=len(vector),
                )
            for component in vector:
                if not math.isfinite(component):
                    raise EmbeddingSpaceMismatch.non_finite(
                        space_id=space.id,
                        model=space.model,
                        dims=space.dims,
                        setting=self._setting,
                        value=component,
                    )
            if sum(component * component for component in vector) < _SMALLEST_NORM_SQUARED:
                raise EmbeddingSpaceMismatch.zero_vector(
                    space_id=space.id, model=space.model, dims=space.dims, setting=self._setting
                )

    def _require_fingerprint(
        self, space: spaces.EmbeddingSpace, recorded: bytes, fresh_strings: list[list[float]]
    ) -> None:
        stored = spaces.unpack(recorded, dims=space.dims)
        comparison = fingerprint.compare(fresh_strings, stored)
        failed = len(comparison.per_string) - self._passing(comparison.per_string)
        if failed:
            raise EmbeddingSpaceMismatch.cosines(
                space_id=space.id,
                model=space.model,
                dims=space.dims,
                setting=self._setting,
                against="fingerprint",
                min_cosine=comparison.min_cosine,
                tolerance=self._tolerance,
                failed=failed,
                compared=len(comparison.per_string),
            )

    @staticmethod
    def _row_cosines(
        rows: list[tuple[str, list[float]]], fresh_rows: list[list[float]]
    ) -> list[float]:
        return [
            fingerprint.cosine(fresh, stored)
            for fresh, (_, stored) in zip(fresh_rows, rows, strict=True)
        ]

    def _passing(self, cosines: list[float]) -> int:
        """How many reach the tolerance. Counted as passes, never as `c < tolerance` failures,
        so a cosine that is not a number counts as a failure."""
        return sum(1 for c in cosines if c >= self._tolerance)

    def _record(
        self,
        space: spaces.EmbeddingSpace,
        fresh_strings: list[list[float]],
        rows: list[tuple[str, list[float]]],
        fresh_rows: list[list[float]],
    ) -> spaces.EmbeddingSpace:
        """Record the fingerprint, but only if the stored sample says this model wrote them.

        With no sample, the fingerprint is recorded only when the space stores no vector at
        all: there is then nothing to be wrong about. A space that stores vectors none of which
        could be sampled is refused by name, and nothing is recorded.

        Runs after the embedding request returned, under a short write transaction. A
        concurrent first check may already have recorded the fingerprint while this one
        awaited its model; compare with that winning fingerprint instead of replacing it.
        No lock is held across the await.
        """
        cosines = self._row_cosines(rows, fresh_rows)
        min_cosine = min(cosines) if cosines else None
        failed = len(cosines) - self._passing(cosines)
        if failed:
            raise EmbeddingSpaceMismatch.cosines(
                space_id=space.id,
                model=space.model,
                dims=space.dims,
                setting=self._setting,
                against="stored-row",
                min_cosine=min(cosines),
                tolerance=self._tolerance,
                failed=failed,
                compared=len(cosines),
            )
        with write_transaction(self._conn):
            current = spaces.active(self._conn)
            if current is None or current.id != space.id:
                raise EmbeddingSpaceMismatch.unverified(
                    space_id=space.id,
                    model=space.model,
                    dims=space.dims,
                    setting=self._setting,
                )
            if current.fingerprint is not None:
                self._require_fingerprint(current, current.fingerprint, fresh_strings)
                return current
            if not rows and vectors.holds_vectors(self._conn, table_name=space.table_name):
                raise EmbeddingSpaceMismatch.unverified(
                    space_id=space.id,
                    model=space.model,
                    dims=space.dims,
                    setting=self._setting,
                )
            spaces.record_fingerprint(self._conn, space.id, fresh_strings, clock=self._clock)
        log.info(
            "embedding-space.fingerprint-recorded",
            space_id=space.id,
            model=space.model,
            min_cosine=min_cosine,
            sampled_rows=len(rows),
        )
        return replace(space, fingerprint=fingerprint.pack(fresh_strings))
