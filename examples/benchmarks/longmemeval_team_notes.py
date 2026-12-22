"""LongMemEval-S retrieval through Morgan's team-note store and recall path.

`run` stores each question's haystack as team notes (one memory per user+assistant
turn pair) in a fresh scratch database and records which evidence comes back.
`report` turns those records into Recall@k and MRR. Retrieval only: nothing is
answered, and the output holds identifiers and ranks, never dataset text.
Optional dependency: tokenizers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import structlog
from tokenizers import Tokenizer

from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.memory.credentials import CredentialRefused
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.fts import FtsIndex
from morgan_brain.models import Memory, MemoryQuery, OriginKind, Scope
from morgan_brain.surfaces.team_memory import INSTRUCTION_PREFIXES

SPACE = "bench"
AGENT = "bench-agent"
MAX_NOTE = 16000  # team_memory._Remember.text max_length; the service refuses longer notes.
KS = (5, 10)


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [q for q in json.load(source) if not q["question_id"].endswith("_abs")]


def sample(questions: list[dict], per_type: int, seed: int) -> list[dict]:
    """The same number of questions from each type (all of a type that has fewer)."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for q in sorted(questions, key=lambda q: q["question_id"]):
        by_type[q["question_type"]].append(q)
    rng = random.Random(seed)  # nosec B311  # noqa: S311 -- reproducible sampling
    return [
        q for t in sorted(by_type) for q in rng.sample(by_type[t], min(per_type, len(by_type[t])))
    ]


def notes(question: dict):
    """(content, session id, index of the first turn, has_answer) per user+assistant pair.

    A turn that has no partner in that order (1,947 sessions do not alternate) is its own note.
    """
    for sid, session in zip(
        question["haystack_session_ids"], question["haystack_sessions"], strict=True
    ):
        i = 0
        while i < len(session):
            pair = (
                session[i]["role"] == "user"
                and i + 1 < len(session)
                and session[i + 1]["role"] == "assistant"
            )
            turns = session[i : i + (2 if pair else 1)]
            content = "\n\n".join(t["content"] for t in turns)
            yield content, sid, i, any(t.get("has_answer") for t in turns)
            i += len(turns)


def store_settings(data_dir: str, args: argparse.Namespace) -> Settings:
    # team_memory.TeamMemory._store_settings, except the embedding fields under test.
    embedding = {"embedding_backend": "hash"}
    if args.endpoint:
        embedding = {
            "embedding_backend": "provider",
            "embedding_endpoint": args.endpoint,
            "embedding_model": args.model,
            "embedding_dim": args.dim,
        }
    return Settings(owner_user_id="team", data_dir=data_dir, db_busy_timeout_ms=100, **embedding)


def refusal(content: str) -> str | None:
    """Why the team service itself would refuse this note (_Remember, _text)."""
    if not content.strip() or "\x00" in content:
        return "blank"
    return "too_long" if len(content) > MAX_NOTE else None


def team_note(content: str) -> Memory:
    return Memory(
        user_id="team",
        project=SPACE,
        content=content,
        author_id=AGENT,
        origin_kind=OriginKind.REMEMBER,
        client=AGENT,
        scope=Scope.SHARED,
        instruction_like=content.lstrip().casefold().startswith(INSTRUCTION_PREFIXES),
        id=uuid4().hex,
    )


async def store_notes(q: dict, settings: Settings) -> tuple[dict[str, list], dict]:
    """Stored ID -> [session, first turn, has_answer], and what to record about storing."""
    skipped = {"blank": 0, "too_long": 0, "credential": 0}
    meta: dict[str, list] = {}
    store_ms: list[float] = []  # per successful store call
    started = time.perf_counter()
    ctx = build_memory_context(settings)
    try:
        for content, *origin in notes(q):
            if reason := refusal(content):
                skipped[reason] += 1
                continue
            memory = team_note(content)
            call = time.perf_counter()
            try:
                memory_id = await ctx.gate.store(memory)
            except CredentialRefused:
                skipped["credential"] += 1
                continue
            store_ms.append(round((time.perf_counter() - call) * 1000, 2))
            meta[memory_id] = origin
        stored = ctx.conn.execute(
            "SELECT count(*) FROM fts_memories WHERE project = ?", (SPACE,)
        ).fetchone()[0]
        if stored != len(meta):
            raise RuntimeError(f"stored {stored} rows for {len(meta)} notes")
    finally:
        ctx.conn.close()
    return meta, {
        "store_seconds": time.perf_counter() - started,
        "store_ms": store_ms,
        "stored": len(meta),
        "skipped": skipped,
        "evidence_notes": sum(1 for *_, has_answer in meta.values() if has_answer),
    }


async def check_exact_note(q: dict, gate: MemoryGate, meta: dict[str, list], k: int) -> None:
    """The exact text of a stored evidence note must come back first."""
    text, *origin = next(note for note in notes(q) if note[3] and len(note[0]) <= MAX_NOTE)
    found = await gate.recall(MemoryQuery(user_id="team", project=SPACE, text=text, top_k=k))
    if meta[found.memories[0].id] != origin:
        raise RuntimeError("self-check: exact note text did not rank first")


async def run_question(q: dict, args: argparse.Namespace, self_check: bool) -> dict:
    record: dict = {"question_id": q["question_id"], "question_type": q["question_type"]}
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        settings = store_settings(tmp, args)
        meta, stored = await store_notes(q, settings)
        record |= stored
        for k in KS:
            query = MemoryQuery(
                user_id="team",
                project=SPACE,
                text=q["question"],
                top_k=k,
                keyword_only=args.keyword_only,
            )
            started = time.perf_counter()
            ctx = build_memory_context(settings)  # one context per request, as the service opens
            try:
                outcome = await ctx.gate.recall(query)
                record[f"recall_ms_{k}"] = (time.perf_counter() - started) * 1000
                record[f"top{k}"] = [meta[m.id] for m in outcome.memories]
                if args.fts_diagnostic and k == max(KS):
                    keyword = FtsIndex(ctx.conn).search(
                        q["question"], user_id="team", top_k=k, project=SPACE
                    )
                    record[f"keyword_top{k}"] = [meta[i] for i in keyword]
                if self_check and k == KS[0]:
                    await check_exact_note(q, ctx.gate, meta, k)
            finally:
                ctx.conn.close()
    return record


async def run(args: argparse.Namespace) -> None:
    questions = load(args.data)
    if args.per_type:
        questions = sample(questions, args.per_type, args.seed)
    shard, shards = (int(x) for x in args.shard.split("/"))
    questions = [q for i, q in enumerate(questions) if i % shards == shard]
    if args.limit:
        questions = questions[: args.limit]
    done = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as existing:
            done = {json.loads(line)["question_id"] for line in existing}
    self_check = True
    with args.out.open("a", encoding="utf-8") as out:
        for q in questions:
            if q["question_id"] in done:
                continue
            try:
                record = await run_question(q, args, self_check)
                self_check = False
            except Exception as exc:  # noqa: BLE001 -- recorded verbatim, never dropped
                record = {
                    "question_id": q["question_id"],
                    "question_type": q["question_type"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            out.write(json.dumps(record) + "\n")
            out.flush()


def _metrics(records: list[dict], answers: dict[str, set[str]], key: str, k: int) -> dict:
    """Session and note (has_answer) Recall@k, any/all evidence, and note MRR@k."""
    totals = defaultdict(float)
    for r in records:
        top = r[key][:k]
        sessions = {s for s, _, _ in top}
        evidence = answers[r["question_id"]]
        hits = [rank for rank, (_, _, h) in enumerate(top, 1) if h]
        totals["session_any"] += bool(sessions & evidence)
        totals["session_all"] += evidence <= sessions
        totals["turn_any"] += bool(hits)
        totals["turn_all"] += len(hits) == r["evidence_notes"]
        totals["turn_mrr"] += 1 / hits[0] if hits else 0.0
    return {"n": len(records)} | {f"{name}@{k}": v / len(records) for name, v in totals.items()}


PAIRED = ("session_any@5", "turn_any@5", "session_any@10", "turn_any@10")


def _hits(r: dict, answers: dict[str, set[str]]) -> list[bool]:
    evidence = answers[r["question_id"]]
    return [
        f(r[f"top{k}"])
        for k in KS
        for f in (
            lambda top: bool({s for s, _, _ in top} & evidence),
            lambda top: any(h for *_, h in top),
        )
    ]


def _sign_test(b: int, c: int) -> float:
    """Exact two-sided binomial test on discordant pairs (McNemar exact)."""
    n = b + c
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n if n else 1.0
    return min(1.0, 2 * tail)


def _bootstrap_ci(b: int, c: int, n: int, seed: int = 20261222) -> list[float]:
    """95% paired bootstrap interval of (only_this - only_first) / n, resampling questions.

    Only the counts of the three outcomes matter, so each resample draws them binomially.
    """
    rng = random.Random(seed)  # nosec B311  # noqa: S311 -- reproducible resampling
    diffs = []
    for _ in range(10_000):
        first = rng.binomialvariate(n, b / n)
        this = rng.binomialvariate(n - first, c / (n - b)) if n > b else 0
        diffs.append((this - first) / n)
    diffs.sort()
    return [diffs[249], diffs[9749]]


def in_window(data: list[dict], tokenizer_file: Path, window: int) -> dict[str, bool]:
    """Whether every has_answer turn ends inside the embedding window of its note.

    The embedding server truncates each note to *window* tokens; FTS5 indexes all of it.
    """
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    verdict = {}
    for q in data:
        visible = True
        for session in q["haystack_sessions"]:
            for i, turn in enumerate(session):
                if turn.get("has_answer"):
                    # An assistant turn shares its note with the user turn before it (notes()).
                    paired = (
                        turn["role"] == "assistant" and i > 0 and session[i - 1]["role"] == "user"
                    )
                    text = "\n\n".join(t["content"] for t in session[i - paired : i + 1])
                    visible &= len(tokenizer.encode(text).ids) <= window
        verdict[q["question_id"]] = visible
    return verdict


def read_records(pattern: Path) -> list[dict]:
    return [
        json.loads(line)
        for path in sorted(pattern.parent.glob(pattern.name))
        for line in path.open(encoding="utf-8")
    ]


def groups_of(ok: list[dict], window: dict[str, bool] | None) -> dict[str, list[dict]]:
    groups = {"overall": ok} | {
        t: [r for r in ok if r["question_type"] == t]
        for t in sorted({r["question_type"] for r in ok})
    }
    if window is not None:
        groups["evidence_in_window"] = [r for r in ok if window[r["question_id"]]]
        groups["evidence_beyond_window"] = [r for r in ok if not window[r["question_id"]]]
    return {name: rows for name, rows in groups.items() if rows}


def summary(records: list[dict], answers: dict[str, set[str]], window) -> dict:
    ok = [r for r in records if "error" not in r]
    keys = {"top_k=5": ("top5", 5), "top_k=10": ("top10", 10)}
    if ok and "keyword_top10" in ok[0]:
        keys |= {"keyword_only@5": ("keyword_top10", 5), "keyword_only@10": ("keyword_top10", 10)}
    medians = {k: sorted(r[f"recall_ms_{k}"] for r in ok)[len(ok) // 2] for k in KS} if ok else {}
    return {
        "questions": len(ok),
        "failed": [[r["question_id"], r["error"]] for r in records if "error" in r],
        "skipped": {
            s: sum(r["skipped"][s] for r in ok) for s in ("blank", "too_long", "credential")
        },
        "stored": sum(r["stored"] for r in ok),
        "store_seconds_total": sum(r["store_seconds"] for r in ok),
        "recall_ms_median": medians,
        "metrics": {
            g: {label: _metrics(rs, answers, key, k) for label, (key, k) in keys.items()}
            for g, rs in groups_of(ok, window).items()
        },
        "per_question": {r["question_id"]: _hits(r, answers) for r in ok},
    }


def paired(first: dict[str, list[bool]], this: dict[str, list[bool]]) -> dict:
    """Questions only one of the two configurations retrieves, per measure."""
    shared = first.keys() & this.keys()
    if not shared:
        return {name: {"questions": 0} for name in PAIRED}
    result = {}
    for i, name in enumerate(PAIRED):
        only_first = sum(first[q][i] > this[q][i] for q in shared)
        only_this = sum(first[q][i] < this[q][i] for q in shared)
        result[name] = {
            "questions": len(shared),
            "only_first": only_first,
            "only_this": only_this,
            "sign_test_p": _sign_test(only_first, only_this),
            "difference": (only_this - only_first) / len(shared),
            "bootstrap_95ci": _bootstrap_ci(only_first, only_this, len(shared)),
        }
    return result


def report(args: argparse.Namespace) -> None:
    data = load(args.data)
    answers = {q["question_id"]: set(q["answer_session_ids"]) for q in data}
    window = in_window(data, args.tokenizer, args.window) if args.tokenizer else None
    result = {str(p): summary(read_records(p), answers, window) for p in args.records}
    first, *others = result.values()
    for other in others:
        other["paired_vs_first"] = paired(first["per_question"], other["per_question"])
    json.dump(result, sys.stdout, indent=2)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("data", type=Path, help="longmemeval_s_cleaned.json")
    r.add_argument("out", type=Path, help="JSON lines, appended; finished questions are skipped")
    r.add_argument("--scratch", required=True, help="Directory for temporary databases")
    r.add_argument("--endpoint", help="OpenAI-compatible embeddings URL; hash backend if unset")
    r.add_argument("--model")
    r.add_argument("--dim", type=int)
    r.add_argument("--shard", default="0/1", help="i/n: every n-th question from i")
    r.add_argument("--per-type", type=int, help="Seeded sample of this many per question type")
    r.add_argument("--seed", type=int, default=20261222)
    r.add_argument("--limit", type=int)
    r.add_argument("--keyword-only", action="store_true", help="As the service without a model")
    r.add_argument("--fts-diagnostic", action="store_true", help="Also record keyword-only top 10")
    s = sub.add_parser("report")
    s.add_argument("data", type=Path)
    s.add_argument("records", type=Path, nargs="+", help="Glob per configuration")
    s.add_argument("--tokenizer", type=Path, help="tokenizer.json: split by evidence position")
    s.add_argument("--window", type=int, default=128, help="Embedding server token limit")
    args = parser.parse_args()
    if any(name.startswith("MORGAN_") for name in os.environ):
        parser.error("Unset MORGAN_* variables: Settings would read them")
    if args.command == "report":
        report(args)
        return
    if bool(args.endpoint) != bool(args.model and args.dim):
        parser.error("--endpoint needs --model and --dim")
    if args.keyword_only and "keyword_only" not in MemoryQuery.model_fields:
        parser.error("--keyword-only needs a Morgan whose MemoryQuery has keyword_only")
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
