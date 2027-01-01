"""Seed the brain from a ChatGPT export.

An empty brain cannot be measured and cannot be useful on first run. This reads the export's
own JSON shape -- a list of conversations, each a ``mapping`` of message nodes -- and writes
every usable turn through the gate, so imported memories take the same one write path as
anything typed at the terminal and land in every index together.

**The holdout is a project, not a flag.** Conversations whose id hashes into the holdout go
to a separate project. Golden items for the promotion gate are drawn from there, and
consolidation is project-scoped, so nothing the optimizer can mine and nothing it is scored
against ever share a conversation. Reusing the scoping invariant means no future caller has
to remember a rule; the one that already guards every read and write guards this too.

Membership follows from the conversation id alone, so a re-import selects the same holdout
without a seed having to survive between runs. Memory IDs derive from source message IDs;
unchanged assertions resume without embeddings, while changed identities fail closed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from morgan_brain.config import DEFAULT_IMPORT_CANARY_EVERY
from morgan_brain.memory.credentials import CredentialRefused, refuse_credentials
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.episodic import EventIdentityConflict
from morgan_brain.memory.store.erasure import StoreInterruptedByForget
from morgan_brain.models import Memory, MemoryKind, MemorySource, OriginKind
from morgan_brain.providers.wire import EmbeddingSpaceMismatch

#: Where imported conversations live. Not a working project: a corpus to recall across and
#: consolidate from, kept out of the way of the projects real work happens in.
ARCHIVE_PROJECT = "archive/chatgpt"

#: The held-out slice. Never consolidated, never optimized against -- read explicitly when
#: authoring golden items, and by nothing else.
HOLDOUT_PROJECT = "archive/chatgpt-holdout"

#: One conversation in this many is held out. A fifth of ~300 conversations is enough to
#: draw 100+ labelled items from while leaving the bulk of the corpus usable.
HOLDOUT_EVERY = 5

#: The most text one memory may carry, so its embedding fits the model server's context.
#: Budgeted in characters rather than tokens because the import must not depend on a
#: tokenizer it does not own, and sized for the worst case measured on this corpus: Russian
#: costs about three characters per token, so 6,000 characters is about 2,000 tokens -- well
#: inside the 8,192 a default llama-server offers, with room for a smaller one.
MAX_EMBED_CHARS = 6_000

#: Where a split is allowed to fall, best first. A paragraph break is a real boundary in the
#: text; a line break is usually one; a space rarely is but beats cutting a word in half.
_BOUNDARIES = ("\n\n", "\n", " ")

#: Roles identify transcript sides, not people. User-role authorship is unresolved in an
#: export, so it cannot establish an owner statement. A tool result is the
#: environment talking, not the owner and not the assistant's reasoning, and carries no
#: preference worth recalling -- so it is skipped rather than mis-attributed.
_SOURCE_BY_ROLE = {
    "user": MemorySource.UNKNOWN,
    "assistant": MemorySource.AGENT_INFERRED,
}


@dataclass(frozen=True)
class ImportReport:
    """What the import did, in the terms the owner asked it in."""

    conversations: int = 0
    held_out: int = 0
    memories: int = 0
    #: Turns not stored: tool output, empty content, and pieces an earlier run already
    #: imported unchanged.
    skipped_turns: int = 0
    #: Accepted user-role turns (including replays) without verified human authorship.
    unresolved_user_turns: int = 0


#: Preview reads a bounded file in memory; the write path retains its existing behavior.
MAX_PREVIEW_BYTES = 256 * 1024 * 1024


@dataclass
class _PreviewCounts:
    conversations: int = 0
    eligible_turns: int = 0
    filtered_turns: int = 0
    candidate_chunks: int = 0
    credential_refused_turns: int = 0
    unresolved_user_turns: int = 0


class ImportStopped(Exception):
    """The import canary caught the model answering outside tolerance, and stopped before
    trusting anything stored since the last good check.

    *first* and *last* are the 1-based ordinals of the suspect stretch, counting only what
    *this run* actually stored -- never a piece skipped because it was already there
    unchanged, and never the export's own numbering, which a resumed run does not track.
    *suspect_ids* carries the memory ids themselves, in order, so a caller can act on them
    directly rather than parse the message; a resumed run's ids are its own, not an earlier
    stopped run's, because a suspect skipped as already-stored is never re-named. *setting*
    and *detail* are the failing ``EmbeddingSpaceMismatch``'s own, carried through unchanged
    rather than paraphrased into a single guessed cause.

    **The suspects are not repaired.** They are already stored, in every index, with
    whatever vectors they were given -- the canary runs after the stretch is stored, not
    before. Storage is idempotent by id, so once ``morgan doctor --vectors`` confirms the
    model is sound again, re-running the same import skips every id already stored, suspects
    included, rather than re-embedding them. Real remediation -- re-embedding the suspects,
    or holding a stretch back until its own canary passes -- is not built.
    """

    def __init__(
        self, *, first: int, last: int, suspect_ids: list[str], setting: str, detail: str
    ) -> None:
        if not suspect_ids:
            # `_run_canary`, the only caller today, never passes an empty list -- both call
            # sites append to it before any interval check can fire. Still a public exception
            # with a public list attribute the type does not forbid being empty, so a future
            # caller that violates the precondition gets a named refusal, not a bare
            # IndexError two lines down.
            raise ValueError("ImportStopped needs at least one suspect id, got suspect_ids=[]")
        self.first = first
        self.last = last
        self.suspect_ids = suspect_ids
        self.setting = setting
        self.detail = detail
        first_id, last_id = suspect_ids[0], suspect_ids[-1]
        super().__init__(
            f"import stopped: memory {first} through memory {last} of this run's own store "
            f"order are suspect -- ids {first_id} through {last_id} ({setting}: {detail}). "
            "They stay stored exactly as given; a re-run skips them unchanged, it does not "
            "repair them. Run `morgan doctor --vectors`, then re-run the import to store "
            "the rest."
        )


def is_held_out(conversation_id: str) -> bool:
    """True when this conversation belongs to the eval holdout.

    Decided by hashing the id rather than by sampling, so the split is reproducible from the
    export alone. sha256 rather than ``hash()``: the built-in is salted per process and would
    put the same conversation on different sides of the firewall on consecutive runs.
    """
    digest = hashlib.sha256(conversation_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % HOLDOUT_EVERY == 0


def split_for_embedding(text: str, budget: int = MAX_EMBED_CHARS) -> list[str]:
    """Split *text* into pieces of at most *budget* characters, losing nothing.

    A turn longer than the embedding server's context is refused outright, and truncating it
    instead would index the whole text for keyword search while the vector saw only its
    opening -- a memory visible to one signal and not another, which is the failure the one
    write path exists to prevent. Splitting keeps every character reachable by both.

    Cuts fall on the latest boundary in range, preferring a paragraph break to a line break
    to a space. An unbroken run longer than the budget -- a log dump, a base64 blob -- has no
    boundary to find, so it is cut at the budget rather than handed over intact and rejected.
    """
    remaining = text.strip()
    if len(remaining) <= budget:
        return [remaining] if remaining else []

    chunks: list[str] = []
    while len(remaining) > budget:
        window = remaining[:budget]
        cut = next((c for c in (window.rfind(b) for b in _BOUNDARIES) if c > 0), -1)
        if cut <= 0:
            cut = budget
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return [c for c in chunks if c]


def _memory_id(message_id: str, part: int) -> str:
    """A stable memory id for one piece of a message.

    Derived from the message id so a second import replaces rather than duplicates, and from
    the piece's index so a split turn keeps one id per piece across runs.
    """
    return hashlib.sha256(f"chatgpt:{message_id}#{part}".encode()).hexdigest()[:32]


def _stable_id(value: object) -> bool:
    """Require supplied source identities; never synthesize them from import progress."""
    return (
        isinstance(value, str) and bool(value.strip()) and len(value) <= 256 and value.isprintable()
    )


def _visible_role(message: dict[str, Any]) -> str | None:
    """Accept typed user text or an explicitly final, user-facing assistant message."""
    author, metadata, content = (
        message.get("author") or {},
        message.get("metadata") or {},
        message.get("content") or {},
    )
    if not all(isinstance(item, dict) for item in (author, metadata, content)):
        return None
    role = author.get("role")
    if (
        not isinstance(role, str)
        or role not in _SOURCE_BY_ROLE
        or author.get("name") not in (None, "", role)
        or not _stable_id(message.get("id"))
    ):
        return None
    if (
        message.get("recipient") not in (None, "all")
        or metadata.get("is_visually_hidden_from_conversation")
        or content.get("content_type") not in (None, "text", "multimodal_text")
        or message.get("tool_calls")
        or message.get("function_call")
    ):
        return None
    channels = (message.get("channel"), metadata.get("channel"))
    if any(channel not in (None, "final") for channel in channels):
        return None
    if role == "user":
        return "user"
    if message.get("end_turn") is False or message.get("status") not in (
        None,
        "finished_successfully",
    ):
        return None
    final = "final" in channels or (
        message.get("end_turn") is True and message.get("status") == "finished_successfully"
    )
    return "assistant" if final else None


def _read_export(raw: str) -> list[dict[str, Any]]:
    """Validate conversation identities before any writes; source IDs are not list positions."""
    conversations = json.loads(raw)
    if not isinstance(conversations, list) or any(
        not isinstance(item, dict)
        or not _stable_id(item.get("conversation_id") or item.get("id"))
        or not isinstance(item.get("mapping"), dict)
        for item in conversations
    ):
        raise ValueError("export requires conversations with stable IDs and message mappings")
    return conversations


def _turn_text(message: dict[str, Any]) -> str:
    """The message's text, or empty when it carries none.

    Non-text parts (images, tool payloads) appear as objects in the same list; they are not
    something to recall as prose, so only the string parts are joined.
    """
    parts = (message.get("content") or {}).get("parts") or []
    if not isinstance(parts, list):
        return ""
    return "\n".join(p for p in parts if isinstance(p, str)).strip()


def _created_at(message: dict[str, Any]) -> datetime | None:
    ts = message.get("create_time")
    return datetime.fromtimestamp(ts, tz=UTC) if isinstance(ts, int | float) else None


def _messages(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    """The conversation's messages in the order they were sent.

    The export stores a node tree, not a list, because a conversation can branch; ordering by
    ``create_time`` is presentation only. All supplied branches remain independent; no
    ancestry, active branch or conversational continuity is inferred.
    """
    nodes = (conversation.get("mapping") or {}).values()
    messages = [
        n["message"] for n in nodes if isinstance(n, dict) and isinstance(n.get("message"), dict)
    ]
    return sorted(messages, key=lambda m: m.get("create_time") or 0)


def _eligible_turn(message: dict[str, Any]) -> tuple[str, MemorySource, str] | None:
    role = _visible_role(message)
    if role is None or not (text := _turn_text(message)):
        return None
    return role, _SOURCE_BY_ROLE[role], text


def _preview_conversation(conversation: dict[str, Any], counts: _PreviewCounts) -> None:
    counts.conversations += 1
    for message in _messages(conversation):
        turn = _eligible_turn(message)
        if turn is None:
            counts.filtered_turns += 1
            continue
        role, _, text = turn
        try:
            refuse_credentials(text)
        except CredentialRefused:
            counts.credential_refused_turns += 1
            continue
        _created_at(message)
        counts.eligible_turns += 1
        counts.unresolved_user_turns += role == "user"
        counts.candidate_chunks += len(split_for_embedding(text))


def _preview_text(path: Path) -> str:
    """Release the binary buffer before parsing the decoded export."""
    # A single read can reserve the full preview limit even for a tiny export.
    raw = bytearray()
    with path.open("rb") as source:
        while block := source.read(min(64 * 1024, MAX_PREVIEW_BYTES + 1 - len(raw))):
            raw.extend(block)
            if len(raw) > MAX_PREVIEW_BYTES:
                raise ValueError("Export exceeds the preview size limit")
    return raw.decode("utf-8")


def preview_chatgpt(path: Path) -> dict[str, Any]:
    """Count potential fresh imports without consulting any database or model."""
    counts = {ARCHIVE_PROJECT: _PreviewCounts(), HOLDOUT_PROJECT: _PreviewCounts()}
    for conversation in _read_export(_preview_text(path)):
        identity = str(conversation.get("conversation_id") or conversation.get("id"))
        project = HOLDOUT_PROJECT if is_held_out(identity) else ARCHIVE_PROJECT
        _preview_conversation(conversation, counts[project])
    return {
        "schema_version": "morgan.import-preview.v1",
        "preview_only": True,
        "projects": {project: asdict(summary) for project, summary in counts.items()},
    }


def _validate_replay(existing: Memory, candidate: Memory) -> None:
    # Import runtime location may change on resumption; source assertion
    # identity (including author, applicability and event time) may not.
    event_time = candidate.created_at
    # Old releases reported the owner as assistant author. An exact
    # import replay preserves that historical label; it does not
    # authorize the same compatibility rule on unrelated events.
    legacy_assistant = (
        candidate.source is MemorySource.AGENT_INFERRED
        and existing.source is MemorySource.AGENT_INFERRED
        and existing.origin_kind is OriginKind.IMPORT
        and existing.client in ("", "cli")
        and existing.author_id == candidate.user_id
    )
    changed = [
        name
        for name, value in (
            ("source", candidate.source),
            ("project", candidate.project),
            ("kind", MemoryKind.EPISODIC),
            ("author_id", candidate.user_id if legacy_assistant else candidate.author_id),
            ("origin_kind", OriginKind.IMPORT),
            (
                "client",
                "" if existing.client == "" and existing.recorded_at is None else "cli",
            ),
        )
        if getattr(existing, name) != value
    ]
    if existing.session_id not in ("", candidate.session_id):
        changed.append("session_id")
    if event_time is not None and existing.created_at != event_time:
        changed.append("created_at")
    if changed:
        raise EventIdentityConflict(changed)


@dataclass
class _ImportRun:
    gate: MemoryGate
    user_id: str
    generation: int
    canary_every: int
    stored: int = 0
    skipped: int = 0
    unresolved: int = 0

    async def canary(self, pending: list[str]) -> None:
        if pending:
            await _run_canary(self.gate, self.stored, pending)
            pending.clear()

    async def _store_message(
        self, message: dict[str, Any], project: str, session_id: str, pending: list[str]
    ) -> bool:
        turn = _eligible_turn(message)
        if turn is None:
            self.skipped += 1
            return False
        role, source, text = turn
        self.unresolved += role == "user"
        message_id = str(message["id"])
        pieces = split_for_embedding(text)
        exact_replay = True
        for part, piece in enumerate(pieces):
            memory_id = _memory_id(message_id, part)
            existing = await self.gate.get(memory_id, user_id=self.user_id)
            if exact_replay and (existing is None or existing.content != piece):
                # Whole source, not this piece: a token can cross a split boundary.
                refuse_credentials(text)
                exact_replay = False
            candidate = Memory(
                id=memory_id,
                user_id=self.user_id,
                project=project,
                kind=MemoryKind.EPISODIC,
                content=piece,
                source=source,
                created_at=_created_at(message),
                origin_kind=OriginKind.IMPORT,
                client="cli",
                session_id=session_id,
                cwd=str(Path.cwd()),
                # Shared exports cannot establish the human author from role alone.
                author_id="" if role == "user" else f"chatgpt:{role}",
            )
            if existing is not None and existing.content == piece:
                _validate_replay(existing, candidate)
                # Even exact replay must honor the erasure generation captured before reading.
                await self.gate.store(existing, expected_generation=self.generation)
                self.skipped += 1
            else:
                await self.gate.store(candidate, expected_generation=self.generation)
                self.stored += 1
                pending.append(candidate.id)
                if self.stored % self.canary_every == 0:
                    await self.canary(pending)
        if exact_replay:
            # A shorter turn can match every supplied piece and still omit a stored suffix.
            next_id = _memory_id(message_id, len(pieces))
            following = await self.gate.get(next_id, user_id=self.user_id)
            if (
                following is not None
                and following.project == project
                and following.origin_kind is OriginKind.IMPORT
                and following.session_id in ("", session_id)
            ):
                raise EventIdentityConflict(["content"])
        return True

    async def store_conversation(
        self, conversation: dict[str, Any], pending: list[str]
    ) -> tuple[bool, bool]:
        conversation_id = str(conversation.get("conversation_id") or conversation.get("id"))
        held = is_held_out(conversation_id)
        project = HOLDOUT_PROJECT if held else ARCHIVE_PROJECT
        wrote = False
        for message in _messages(conversation):
            if await self._store_message(message, project, f"chatgpt:{conversation_id}", pending):
                wrote = True
        return wrote and not held, wrote and held


async def import_chatgpt(
    path: Path,
    *,
    gate: MemoryGate,
    user_id: str,
    progress: Any = None,
    canary_every: int = DEFAULT_IMPORT_CANARY_EVERY,
) -> ImportReport:
    """Import every usable turn of *path* through *gate*, returning what was written.

    *progress*, when given, is called with ``(conversations_done, total)`` -- an import of a
    few thousand turns takes minutes of embedding calls and a silent one looks hung.

    Every *canary_every* memories this actually stores -- never a piece skipped because it
    was already there unchanged, which costs no embedding -- it re-checks the active embedding
    space against its recorded fingerprint (``MemoryGate.check_embedding_space``), and once
    more at the end for whatever was stored since the last good check. This bounds how many
    memories a model that is *still* answering wrong when a check runs can reach before it is
    named; it does not catch a vector that was wrong only in between two checks. A mismatch
    raises ``ImportStopped`` naming the suspect range; the suspects stay stored with whatever
    vectors they were given, and a re-run skips them like anything else already stored, rather
    than repairing them. ``surfaces/cli/commands.py::cmd_import`` passes
    ``settings.import_canary_every``, whose default is the same
    ``config.DEFAULT_IMPORT_CANARY_EVERY`` this parameter defaults to; this function reads no
    settings of its own, so a caller with no ``Settings`` still gets a sensible interval.

    Raises ``ValueError`` by name if *canary_every* is below 1 -- a caller bypassing
    ``Settings``'s own ``ge=1`` validation would otherwise divide by zero.

    A committed forget invalidates the whole import's preparation, including its initial
    file read and later canary waits. No later source piece is written after that erasure;
    ``StoreInterruptedByForget`` requires an explicit new import if it is still intended.
    """
    if canary_every < 1:
        raise ValueError(f"canary_every must be at least 1, got {canary_every}")
    # An import is one preparation lifecycle, including reading and canary calls.
    # Keep its original erasure guard: a later piece cannot adopt a post-forget epoch.
    generation = gate.capture_erasure_generation()
    # to_thread: a real export is tens of megabytes, and reading it inline would block the
    # loop the embedding calls below run on.
    conversations = _read_export(await asyncio.to_thread(path.read_text, encoding="utf-8"))
    run = _ImportRun(gate, user_id, generation, canary_every)
    kept = held = 0
    since_last_canary: list[str] = []
    for done, conversation in enumerate(conversations, start=1):
        archived, held_out = await run.store_conversation(conversation, since_last_canary)
        kept += archived
        held += held_out
        if progress is not None:
            progress(done, len(conversations))
    await run.canary(since_last_canary)

    if gate.capture_erasure_generation() != generation:
        raise StoreInterruptedByForget("Forget interrupted import; retry explicitly")

    return ImportReport(
        conversations=kept,
        held_out=held,
        memories=run.stored,
        skipped_turns=run.skipped,
        unresolved_user_turns=run.unresolved,
    )


async def _run_canary(gate: MemoryGate, stored: int, since_last_canary: list[str]) -> None:
    """Re-check the active embedding space; a mismatch stops the import rather than trusting
    anything stored since the last good check.

    *stored* is this run's own count of memories stored so far (``import_chatgpt``'s ``stored``
    at the moment of the call); *since_last_canary* the ids stored since the previous good
    canary (or the start of the run), in order, so the suspect range is
    ``stored - len(since_last_canary) + 1`` through *stored*.
    """
    try:
        await gate.check_embedding_space()
    except EmbeddingSpaceMismatch as exc:
        raise ImportStopped(
            first=stored - len(since_last_canary) + 1,
            last=stored,
            suspect_ids=list(since_last_canary),
            setting=exc.setting,
            detail=exc.detail,
        ) from exc
