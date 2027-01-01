"""Bounded, read-only Git Markdown input and hybrid ranking for team memory."""

from __future__ import annotations

import asyncio
import math
import os
import re
import shutil
import subprocess  # nosec B404
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from itertools import batched
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from morgan_brain.memory.credentials import CredentialRefused, refuse_credentials
from morgan_brain.memory.embedder import Embedder
from morgan_brain.providers.rerank import MIN_SECONDS, LocalReranker
from morgan_brain.providers.wire import ProviderRefused, ProviderUnreachable
from morgan_brain.team_decisions import Decision, DecisionLog, read_decision, utc_date

MAX_FILE = 64 * 1024
# Totals over all spaces: ranking and vectors stay in this process's CPU time and RAM.
MAX_FILES = 256
MAX_CHUNKS = 4096
CHUNK_CHARS = 1200
SEMANTIC_DEADLINE = 4.0
# Measured against 60 in docs/measurements/2026-12-22-handbook-retrieval-tuning.md.
RRF_K = 10
SEMANTIC_COOLDOWN = 5.0
RERANKED = 20
# Reranking helped short questions and hurt whole-paragraph queries (ArguAna).
RERANK_QUERY_CHARS = 300
# A listed decision carries its opening sections up to this size.
DECISION_CHARS = 4000
REF = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
DOC_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*\.md")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
# Preserve ticket/runbook identifiers as a unit in addition to ordinary word tokens.
IDENTIFIER = re.compile(r"(?<![\w-])[a-z][a-z0-9]{1,15}-[0-9]{1,12}(?![\w-])", re.IGNORECASE)
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
TITLE = re.compile(r"^ {0,3}#{1,6} +(.+?) *#* *$")


class HandbookSource(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")
    checkout: str = Field(max_length=4096)
    commit: str = Field(max_length=64)
    files: list[str] = Field(min_length=1, max_length=MAX_FILES)


class HandbookEmbedding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    endpoint: str = Field(max_length=100)
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")

    def local_endpoint(self) -> str:
        url = urlsplit(self.endpoint)
        port = url.port
        if url.hostname not in {"127.0.0.1", "::1"} or not port:
            raise ValueError("Use an explicit loopback embedding API URL ending in /v1")
        host = "127.0.0.1" if url.hostname == "127.0.0.1" else "[::1]"
        canonical = f"http://{host}:{port}/v1"
        if self.endpoint != canonical:
            raise ValueError("Use an explicit loopback embedding API URL ending in /v1")
        return canonical


@dataclass(frozen=True)
class Chunk:
    source: str
    commit: str
    path: str
    heading: str
    first_line: int
    last_line: int
    text: str
    decision: Decision | None = None

    @property
    def document(self) -> tuple[str, str]:
        return self.source, self.path

    @property
    def searchable(self) -> str:
        return f"{self.path}\n{self.heading}\n{self.text}"

    def payload(self) -> dict[str, str | int]:
        return {
            "source": self.source,
            "commit": self.commit,
            "path": self.path,
            "heading": self.heading,
            "first_line": self.first_line,
            "last_line": self.last_line,
            "text": self.text,
        }


def _git(root: Path, *args: str) -> bytes:
    git = shutil.which("git")
    if git is None:
        raise ValueError("Git is required for handbook snapshots")
    env = {
        "PATH": os.defpath,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_TERMINAL_PROMPT": "0",
        "LC_ALL": "C",
    }
    try:
        # Only fixed plumbing commands, validated object IDs, and literal allowlisted paths.
        return subprocess.run(  # nosec B603  # noqa: S603
            [git, "--literal-pathspecs", "-C", str(root), *args],
            env=env,
            capture_output=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        raise ValueError("Cannot read the pinned handbook snapshot") from None


def _tree_entries(root: Path, source: HandbookSource) -> Iterator[tuple[str, bytes]]:
    """List at most 32 literal paths per Git command, yielding them in configuration order."""
    # When a .md directory and a descendant are both requested, ls-tree can return
    # unlisted siblings. Read these sources one path at a time to preserve error order.
    width = 1 if any(".md/" in path for path in source.files) else 32
    for batch in batched(source.files, width):
        entries: dict[str, bytes | None] = {}
        for path in batch:
            if len(path) > 240 or not DOC_NAME.fullmatch(path):
                break  # Consume earlier files before reporting this invalid path.
            entries[path] = None
        if entries:
            listing = _git(root, "ls-tree", "-zl", source.commit, "--", *entries).split(b"\0")
            if listing.pop():
                raise ValueError("Incomplete Git tree listing")
            for entry in listing:
                fields, _, filename = entry.partition(b"\t")
                name = filename.decode("ascii")
                if name not in entries or entries[name] is not None:
                    raise ValueError("Unexpected Git tree entry")
                entries[name] = fields
        for path, metadata in entries.items():
            if metadata is None:
                raise ValueError("Handbook file is absent from the pinned commit")
            yield path, metadata
        if len(entries) != len(batch):
            raise ValueError("Handbook paths must be explicit relative Markdown files")


def _git_markdown(root: Path, metadata: bytes) -> str:
    mode, kind, blob, size = metadata.decode("ascii").split()
    if mode not in {"100644", "100755"} or kind != "blob" or not REF.fullmatch(blob):
        raise ValueError("Only regular Git blobs can be indexed")
    if not 0 < int(size) <= MAX_FILE:
        raise ValueError("Handbook file exceeds the supported size or is empty")
    raw = _git(root, "cat-file", "blob", blob)
    if len(raw) != int(size):
        raise ValueError("Git returned an unexpected blob size")
    text = raw.decode("utf-8")
    if "\x00" in text or text.startswith("version https://git-lfs.github.com/spec/v1"):
        raise ValueError("Only inline UTF-8 Markdown can be indexed")
    try:
        refuse_credentials(text)
    except CredentialRefused:
        raise ValueError("Handbook content requires a credential review") from None
    return text


def _chunks(source: HandbookSource, path: str, text: str) -> list[Chunk]:
    result: list[Chunk] = []
    lines: list[str] = []
    heading = ""
    first = 1
    count = 0
    # Git counts LF, not Unicode paragraph separators or lone CR bytes.
    document_lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n")
    fence = ""
    for number, line in enumerate(document_lines, 1):
        if len(line) > CHUNK_CHARS:
            raise ValueError("Handbook Markdown contains an overlong line")
        match = None
        marker = FENCE.fullmatch(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
        else:
            match = TITLE.fullmatch(line)
        if lines and (match or count + len(line) + 1 > CHUNK_CHARS):
            if any(s.strip() for s in lines):
                result.append(
                    Chunk(
                        source.name,
                        source.commit,
                        path,
                        heading,
                        first,
                        number - 1,
                        "\n".join(lines),
                    )
                )
            lines, count, first = [], 0, number
        if match:
            heading = match[1][:160]
        lines.append(line)
        count += len(line) + 1
    if any(s.strip() for s in lines):
        result.append(
            Chunk(
                source.name,
                source.commit,
                path,
                heading,
                first,
                len(document_lines),
                "\n".join(lines),
            )
        )
    return result


def load_handbooks(sources: Sequence[HandbookSource]) -> tuple[Chunk, ...]:
    result: list[Chunk] = []
    if len({source.name for source in sources}) != len(sources):
        raise ValueError("Handbook names must be unique within their space")
    for source in sources:
        root = Path(source.checkout)
        if not root.is_absolute() or root != root.resolve() or not root.is_dir():
            raise ValueError("Handbook checkout must be a canonical local directory")
        top = _git(root, "rev-parse", "--show-toplevel").decode("utf-8").removesuffix("\n")
        if Path(top) != root:
            raise ValueError("Handbook checkout must be the repository root")
        if (
            not REF.fullmatch(source.commit)
            or _git(root, "rev-parse", "--verify", source.commit + "^{commit}")
            .decode("ascii")
            .strip()
            != source.commit
        ):
            raise ValueError("Handbook source needs an exact commit ID")
        if len(set(source.files)) != len(source.files):
            raise ValueError("Do not repeat handbook files")
        for path, metadata in _tree_entries(root, source):
            text = _git_markdown(root, metadata)
            decision = read_decision(text)
            result.extend(replace(c, decision=decision) for c in _chunks(source, path, text))
            if len(result) > MAX_CHUNKS:
                raise ValueError("Handbook snapshot has too many sections")
    return tuple(result)


def _terms(text: str) -> list[str]:
    folded = text.casefold()
    return WORDS.findall(folded) + IDENTIFIER.findall(folded)


class _LexicalIndex:
    """BM25 statistics for only the chunks in this space."""

    def __init__(self, chunks: tuple[Chunk, ...]) -> None:
        self.documents = tuple(Counter(_terms(chunk.searchable)) for chunk in chunks)
        self.identifiers = tuple(
            frozenset(IDENTIFIER.findall(chunk.searchable.casefold())) for chunk in chunks
        )
        sizes = [sum(doc.values()) for doc in self.documents]
        average = sum(sizes) / max(len(sizes), 1) or 1
        self.norm = tuple(1.2 * (0.25 + 0.75 * size / average) for size in sizes)
        counts = Counter(term for doc in self.documents for term in doc)
        self.idf = {
            term: math.log1p((len(sizes) - count + 0.5) / (count + 0.5))
            for term, count in counts.items()
        }

    def rank(self, query: str) -> tuple[list[int], list[int]]:
        terms = sorted(set(_terms(query)) & self.idf.keys())
        scores = [
            sum(
                self.idf[term] * (2.2 * count) / (count + norm)
                for term in terms
                if (count := doc.get(term))
            )
            for doc, norm in zip(self.documents, self.norm, strict=True)
        ]
        identifiers = set(IDENTIFIER.findall(query.casefold()))
        exact = [len(keys & identifiers) for keys in self.identifiers]
        return _ranks(scores, 0), exact


def _normal(vector: list[float]) -> tuple[float, ...]:
    if not 1 <= len(vector) <= 4096:
        raise ValueError("Invalid handbook embedding width")
    if any(type(value) not in (float, int) for value in vector):
        raise ValueError("Invalid handbook embedding component")
    try:
        values = tuple(float(value) for value in vector)
    except OverflowError:
        raise ValueError("Invalid handbook embedding component") from None
    if not all(map(math.isfinite, values)):
        raise ValueError("Invalid handbook embedding")
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid handbook embedding norm")
    return tuple(value / norm for value in values)


def _ranks(scores: list[float], threshold: float) -> list[int]:
    return sorted(
        (i for i, score in enumerate(scores) if score > threshold),
        key=lambda i: (-scores[i], i),
    )


def _names(query: str, identifier: str) -> bool:
    pattern = rf"(?<![\w-]){re.escape(identifier)}(?![\w-])"
    return re.search(pattern, query, re.IGNORECASE) is not None


class HandbookIndex:
    """A per-space read-only snapshot; vectors are not persisted across restarts."""

    def __init__(
        self,
        chunks: tuple[Chunk, ...],
        embedder: Embedder,
        reranker: LocalReranker | None = None,
    ) -> None:
        self.chunks = chunks
        self._reranker = reranker
        self._documents: dict[tuple[str, str], list[int]] = {}
        for index, chunk in enumerate(chunks):
            self._documents.setdefault(chunk.document, []).append(index)
        dated = [
            (decision, sections)
            for sections in self._documents.values()
            if (decision := chunks[sections[0]].decision) is not None
        ]
        self.log = DecisionLog(decision for decision, _ in dated)
        self._sections = dict(dated)
        self._vectors: tuple[tuple[float, ...], ...] | None = None
        self._pending_vectors: list[tuple[float, ...]] = []
        self._lexical = _LexicalIndex(chunks)
        self._embedder = embedder
        self._operation = asyncio.Lock()
        self._retry_after = 0.0
        self._preparing: asyncio.Task[None] | None = None

    async def prepare(self) -> None:
        if self._vectors is not None:
            return
        # Keep successful batches across a time-bounded cold recall, but never
        # serve a partially prepared semantic index.
        try:
            await self._prepare_batches()
        except (LookupError, TypeError, ValueError, RecursionError):
            self._pending_vectors.clear()
            raise

    async def _prepare_past_the_deadline(self) -> None:
        """Wait for the index, and let it finish in the background if the caller cannot."""
        self._preparing = asyncio.create_task(self.prepare())
        self._preparing.add_done_callback(self._preparation_ended)
        await asyncio.shield(self._preparing)

    def _preparation_ended(self, task: asyncio.Task[None]) -> None:
        self._preparing = None
        if not task.cancelled() and task.exception() is not None:
            self._retry_after = monotonic() + SEMANTIC_COOLDOWN

    async def _prepare_batches(self) -> None:
        pending = self._pending_vectors
        for i in range(len(pending), len(self.chunks), 16):
            batch = [chunk.searchable for chunk in self.chunks[i : i + 16]]
            embedded = await self._embedder.embed_batch(batch)
            if len(embedded) != len(batch):
                raise ValueError("Wrong handbook embedding count")
            vectors = [_normal(vector) for vector in embedded]
            width = len(pending[0] if pending else vectors[0])
            if any(len(vector) != width for vector in vectors):
                raise ValueError("Inconsistent handbook embedding space")
            pending.extend(vectors)
        if not pending:
            raise ValueError("Handbook needs nonempty content")
        self._vectors = tuple(pending)
        pending.clear()

    async def _reranked(
        self, query: str, hits: list[int], exact: list[int], *, seconds: float
    ) -> list[int] | None:
        """The best sections as the reranker orders them, or None without its answer."""
        if self._reranker is None or len(query) > RERANK_QUERY_CHARS or len(hits) < 2:
            return None
        top = hits[:RERANKED]
        texts = [self.chunks[i].searchable for i in top]
        order = await self._reranker.order(query, texts, seconds=seconds)
        if order is None:
            return None
        # A named incident key still outranks anything the model prefers.
        return sorted((top[i] for i in order), key=lambda i: -exact[i])

    async def search(
        self,
        query: str,
        limit: int,
        *,
        prepare_if_needed: bool = False,
        seconds: float = math.inf,
        as_of: datetime | None = None,
    ) -> dict[str, object]:
        """Rank the sections. *seconds* bounds all model work; words are searched regardless.

        With *as_of*, only documents whose decision metadata proves them in force then.
        """
        deadline = monotonic() + seconds
        lexical, exact = self._lexical.rank(query)
        semantic = await self._optional_semantic(
            query, prepare_if_needed=prepare_if_needed, seconds=seconds
        )
        hits = self._rank(query, lexical, semantic, exact)
        result: dict[str, object] = {"mode": "lexical_only" if semantic is None else "hybrid"}
        if as_of is not None:
            hits, temporal = self._at_time(hits, as_of)
            result |= temporal
        if self._reranker is not None:
            # No embedding means the model is down or the query must not reach one.
            order = None
            if semantic is not None:
                order = await self._reranked(query, hits, exact, seconds=deadline - monotonic())
            hits = hits if order is None else order
            result["reranked"] = order is not None
        today = utc_date(datetime.now(UTC))
        if as_of is None:
            hits = self._successors_first(query, hits, exact, today)
        return result | {"matches": [self._payload(i, today) for i in hits[:limit]]}

    @staticmethod
    def _rank(
        query: str, lexical: list[int], semantic: list[int] | None, exact: list[int]
    ) -> list[int]:
        """Fuse the rankings, preserving identifier-only lookup and stable ties."""
        scores: dict[int, float] = {}
        for ranking in (lexical, semantic or []):
            for rank, index in enumerate(ranking, 1):
                scores[index] = scores.get(index, 0) + 1 / (RRF_K + rank)
        # A bare incident key is a lookup, not a request for similar incidents.
        if IDENTIFIER.fullmatch(query.strip()):
            scores = {i: score for i, score in scores.items() if exact[i]}
        return sorted(scores, key=lambda i: (-exact[i], -scores[i], i))

    def _at_time(self, hits: list[int], as_of: datetime) -> tuple[list[int], dict[str, object]]:
        proven, withheld = self._in_force(utc_date(as_of))
        filtered = [i for i in hits if self.chunks[i].document in proven]
        return filtered, {"as_of": as_of.isoformat(), "withheld_documents": withheld}

    def _payload(self, index: int, today: date) -> dict[str, object]:
        chunk = self.chunks[index]
        described = self.log.describe(chunk.decision, today) if chunk.decision else {}
        return chunk.payload() | described

    def _in_force(self, on: date) -> tuple[set[tuple[str, str]], dict[str, int]]:
        """Documents proven in force on that date, and how many others there are, by reason."""
        proven = set()
        withheld = {"no_decision_metadata": 0, "not_in_force": 0, "end_unknown": 0}
        for document, sections in self._documents.items():
            decision = self.chunks[sections[0]].decision
            reason = self.log.withheld(decision, on) if decision else "no_decision_metadata"
            if reason is None:
                proven.add(document)
            else:
                withheld[reason] += 1
        return proven, withheld

    def _successors_first(
        self, query: str, hits: list[int], exact: list[int], today: date
    ) -> list[int]:
        """Put what replaced a decision before it, even when the successor matched nothing.

        A question that names the old decision, or an incident key it holds, is about that one.
        """
        best: dict[Decision, int] = {}
        named: set[Decision] = set()
        successors: dict[Decision, list[Decision]] = {}
        for i in hits:
            decision = self.chunks[i].decision
            if decision is None:
                continue
            if decision not in best:
                best[decision] = i
                if _names(query, decision.id):
                    named.add(decision)
            if not exact[i] and decision not in successors and decision not in named:
                successors[decision] = self.log.newer(decision, today)

        # Choose openings before ordering: another matched branch may need its own
        # replacement ahead of a shared ancestor. A matching passage always wins.
        id_counts = Counter(d.id.casefold() for d in self._sections) if named else Counter()
        for newer in successors.values():
            if newer and newer[0] not in best:
                best[newer[0]] = self._opening(newer[0])
            # Only names in this family compete, but IDs must be unambiguous in the space.
            family_names = named.intersection(newer)
            if len(family_names) == 1:
                requested = family_names.pop()
                if id_counts[requested.id.casefold()] == 1:
                    newer.remove(requested)
                    newer.insert(0, requested)

        ordered: dict[int, None] = {}
        for i in hits:
            decision = self.chunks[i].decision
            if decision is not None and not exact[i]:
                for new in successors.get(decision, ()):
                    if new in best:
                        ordered.setdefault(best[new])
            ordered.setdefault(i)
        return list(ordered)

    def _opening(self, decision: Decision) -> int:
        """The first titled section: a metadata block comes before the title."""
        sections = self._sections[decision]
        return next((i for i in sections if self.chunks[i].heading), sections[0])

    def summary(self) -> dict[str, object]:
        return {
            "documents": len(self._documents),
            "sections": len(self.chunks),
            "decisions": len(self._sections),
            "superseded_but_not_listed": self.log.unlisted,
        }

    def decisions(self, limit: int) -> dict[str, object]:
        """The newest decisions in effect, each with its opening text."""
        today = utc_date(datetime.now(UTC))
        newest, others = self.log.newest(today)
        return {"decisions": [self._listed(d, today) for d in newest[:limit]], "not_listed": others}

    def _listed(self, decision: Decision, today: date) -> dict[str, object]:
        sections = [self.chunks[i] for i in self._sections[decision]]
        shown = sections[:1]
        for chunk in sections[1:]:
            if sum(len(c.text) + 1 for c in shown) + len(chunk.text) > DECISION_CHARS:
                break
            shown.append(chunk)
        return self.log.describe(decision, today) | {
            "supersedes": list(decision.supersedes),
            "source": shown[0].source,
            "commit": shown[0].commit,
            "path": shown[0].path,
            "title": self.chunks[self._opening(decision)].heading,
            "first_line": shown[0].first_line,
            "last_line": shown[-1].last_line,
            "text": "\n".join(c.text for c in shown),
            "truncated": len(shown) < len(sections),
        }

    async def _optional_semantic(
        self, query: str, *, prepare_if_needed: bool, seconds: float
    ) -> list[int] | None:
        if seconds < MIN_SECONDS:
            return None
        # A concurrent requester must not queue behind the model. All callers share
        # this event loop; there is no await between the check and uncontended acquire.
        if self._operation.locked() or self._preparing or monotonic() < self._retry_after:
            return None
        if self._vectors is None and not prepare_if_needed:
            return None
        try:
            refuse_credentials(query)
        except CredentialRefused:
            return None
        async with self._operation:
            try:
                async with asyncio.timeout(min(SEMANTIC_DEADLINE, seconds)):
                    if self._vectors is None:
                        await self._prepare_past_the_deadline()
                    return await self._semantic(query)
            except (
                ProviderRefused,
                ProviderUnreachable,
                LookupError,
                ValueError,
                TypeError,
                RecursionError,
                TimeoutError,
            ):
                if prepare_if_needed:
                    self._retry_after = monotonic() + SEMANTIC_COOLDOWN
                return None

    async def _semantic(self, query: str) -> list[int]:
        if self._vectors is None:
            raise ValueError("Handbook embeddings are not ready")
        vector = _normal(await self._embedder.embed(query))
        if len(vector) != len(self._vectors[0]):
            raise ValueError("Handbook embedding dimension changed")
        return _ranks([math.sumprod(row, vector) for row in self._vectors], 0.2)
