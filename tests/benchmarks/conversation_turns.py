"""Offline LUFY development and gated confirmation. Emit only aggregate evidence."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import platform
import random
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns as tick
from typing import NamedTuple

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import to_match_query
from morgan_brain.models import Memory, MemoryQuery, MemorySource, OriginKind

BASE = "9226100f5596468749b3f58f12690eca59c704ae"
TREE = "5748509d27dc91e2bedda633afb2a0568148e0f2"
PINS = {
    "README.md": [3027, "7e803bf7a33dd1eaf561a658da38cde40f6607d2f12bb58620dc14e54b717d04"],
    "turns.jsonl": [1197656, "7c3b387c4b4022a035f988ee2e2178cb4e7f699663bf9b438c00d008aba04618"],
    "qa.jsonl": [116178, "23855f2db9a6ed65894bfd508a6988b95dce990e633c0792fa7feaf4d0600ed4"],
}
COMMON = {"user_name", "assistant_name", "conversation_id", "conversation_date"}
CONTROLS = (
    "empty",
    "recent",
    "recent_user",
    "gate",
    "fts",
    "filter",
    "user",
    "previous",
    "sum",
    "concat",
)
ARMS = (*CONTROLS, "quarter")
METRICS = ("hit1", "hit8", "mrr8", "recall8", "ndcg8", "all8", "ids", "bytes")
SCOPE = {"user_id": "replay", "project": "conversation"}
NOW = datetime(2025, 1, 1, tzinfo=UTC)  # Store fixture clock, never a conversation date.


def digest(value):
    body = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(body.encode()).hexdigest()


class Probe(NamedTuple):
    text: str
    gold: set[str]
    future: int
    earlier: int
    duplicates: int


@dataclass
class Session:
    day: str | None
    turns: dict[str, str] = field(default_factory=dict)
    replies: dict[str, str | None] = field(default_factory=dict)
    questions: list[Probe] = field(default_factory=list)


def key(row):
    number = row["conversation_id"]
    assert isinstance(number, int) and not isinstance(number, bool)
    return row["user_name"], number


def prepare(turns, questions):
    """Group contiguous sessions and resolve labels within the participant before ranking."""
    people = defaultdict(dict)
    assistants = set()
    locations = {}
    for (user, number), block in groupby(turns, key):
        assert user and number not in people[user]
        rows = list(block)
        day = rows[0]["conversation_date"]
        session = people[user][number] = Session(day)
        previous = None
        for i, row in enumerate(rows):
            assert row.keys() == COMMON | {"turn_id", "role", "content"}
            assert row["conversation_date"] == day
            assistants.add(row["assistant_name"])
            identity, role = row["turn_id"], row["role"]
            if i == 0:
                assert identity == "0" and role == "system"
                continue
            # Comparing the entire ID also rejects gaps, repeats and cross-session prefixes.
            assert identity == f"D{number}:{i}" and row["content"].strip()
            assert role in ("user", "assistant") and role != rows[i - 1]["role"]
            session.turns[identity] = row["content"]
            if role == "user":
                session.replies[identity] = previous
                locations[user, identity] = number
            previous = identity
        assert session.replies
    assert len(assistants) == 1
    for sessions in people.values():
        assert set(sessions) == {1, 2, 3, 4}
        days = [
            date.fromisoformat(sessions[i].day)
            for i in range(1, 5)
            if i != 1 or sessions[i].day is not None
        ]
        assert days == sorted(set(days))
    seen = set()
    for row in questions:
        assert row.keys() == COMMON | {"question", "answer", "evidence_turn_ids"}
        user, number = key(row)
        assert user in people
        session = people[user][number]
        assert row["assistant_name"] in assistants and row["conversation_date"] == session.day
        text, refs = row["question"], row["evidence_turn_ids"]
        assert isinstance(text, str) and isinstance(refs, list) and (user, number, text) not in seen
        seen.add((user, number, text))
        resolved = {i: locations[user, i] for i in refs}
        gold = {i for i, n in resolved.items() if n <= number}
        assert gold or not refs
        session.questions.append(
            Probe(
                text,
                gold,
                len(resolved) - len(gold),
                sum(n < number for n in resolved.values()),
                len(refs) - len(resolved),
            )
        )
    return people


def inventory(panel):
    sessions = [s for person in panel for s in person.values()]
    qa = [q for s in sessions for q in s.questions]
    sizes = [len(text.encode()) for s in sessions for text in s.turns.values()]
    eligible = sum(len(q.gold) for q in qa)
    earlier = sum(q.earlier for q in qa)
    future = sum(q.future for q in qa)
    labeled = sum(bool(q.gold) for q in qa)
    return {
        "participants": len(panel),
        "system_excluded": len(sessions),
        "spoken": len(sizes),
        "user_turns": sum(len(s.replies) for s in sessions),
        "max_bytes": max(sizes),
        "undated_rows": sum(1 + len(s.turns) for s in sessions if s.day is None),
        "undated_questions": sum(len(s.questions) for s in sessions if s.day is None),
        "questions": len(qa),
        "labeled": labeled,
        "unlabeled": len(qa) - labeled,
        "pairs": eligible + future,
        "eligible": eligible,
        "same": eligible - earlier,
        "earlier": earlier,
        "future": future,
        "mixed": sum(bool(q.future) for q in qa),
        "duplicate_labels": sum(q.duplicates for q in qa),
    }


def load(directory):
    blobs = {}
    for name, (size, sha) in PINS.items():
        path = directory / name
        assert path.is_file() and path.stat().st_size == size
        blob = path.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == sha
        blobs[name] = blob
    people = prepare(
        *(
            [json.loads(line) for line in blobs[name].splitlines()]
            for name in ("turns.jsonl", "qa.jsonl")
        )
    )
    counts = inventory(list(people.values()))
    expected = {
        "participants": 17,
        "system_excluded": 68,
        "spoken": 4186,
        "max_bytes": 674,
        "undated_rows": 23,
        "undated_questions": 11,
        "questions": 497,
        "labeled": 490,
        "unlabeled": 7,
        "pairs": 568,
        "eligible": 557,
        "same": 540,
        "earlier": 17,
        "future": 11,
        "mixed": 5,
        "duplicate_labels": 1,
    }
    assert expected.items() <= counts.items()
    return people, counts


def top(scores):
    # ID maps retain insertion order, including exact score ties.
    return [i for i in sorted(scores, key=scores.get, reverse=True) if scores[i] > 0][:8]


def rank(available, replies, all_scores, user_scores, concat_scores, gate_ids):
    target = {i: all_scores.get(i, 0) for i in replies}
    previous = {i: all_scores.get(prev, 0) for i, prev in replies.items()}
    standalone = top(all_scores)
    assert gate_ids == standalone
    return {
        "empty": [],
        "recent": list(available)[-8:][::-1],
        "recent_user": list(replies)[-8:][::-1],
        "gate": gate_ids,
        "fts": standalone,
        "filter": top(target),
        "user": top(user_scores),
        "previous": top(previous),
        "sum": top({i: target[i] + previous[i] for i in replies}),
        "concat": top(concat_scores),
        "quarter": top({i: target[i] + 0.25 * previous[i] for i in replies}),
    }


def metric(ids, gold, available):
    assert gold and gold <= available.keys() and len(ids) == len(set(ids)) <= 8
    size = sum(len(available[i].encode()) for i in ids)
    assert size <= 8192
    ranks = [n for n, i in enumerate(ids, 1) if i in gold]
    dcg = sum(1 / math.log2(i + 1) for i in ranks)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(8, len(gold))))
    return (
        int(1 in ranks),
        int(bool(ranks)),
        Fraction(1, ranks[0]) if ranks else 0,
        len(ranks) / len(gold),
        dcg / ideal,
        int(len(ranks) == len(gold)),
        len(ids),
        size,
    )


def search(db, text):
    match = to_match_query(text)
    if not match:
        return {}
    sql = "SELECT id,-bm25(docs) FROM docs WHERE docs MATCH ? ORDER BY rowid"
    return {i: max(0, score) for i, score in db.execute(sql, (match,))}


async def participant(person, build, sizes, lookup):
    """Grow private in-memory indexes only after the preceding cutoff's questions."""
    available, replies = {}, {}
    results = []
    with ExitStack() as stack:
        start = tick()
        db = stack.enter_context(closing(open_db(":memory:")))
        gate = MemoryGate(build_memory_module(db, embedder=None, dim=16, clock=lambda: NOW))
        build["gate"] += tick() - start
        indexes = {}
        for mode in ("fts", "user", "concat"):
            start = tick()
            index = indexes[mode] = stack.enter_context(closing(sqlite3.connect(":memory:")))
            index.execute(
                "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED,content,"
                "tokenize='unicode61 remove_diacritics 2')"
            )
            build[mode] += tick() - start
        for number in sorted(person):
            session = person[number]
            available.update(session.turns)
            replies.update(session.replies)
            start = tick()
            for identity, body in session.turns.items():
                # Match import attribution. A user role alone establishes no owner statement.
                source = (
                    MemorySource.UNKNOWN
                    if identity in session.replies
                    else MemorySource.AGENT_INFERRED
                )
                stored = await gate.store(
                    Memory(
                        **SCOPE,
                        id=identity,
                        content=body,
                        created_at=NOW,
                        origin_kind=OriginKind.IMPORT,
                        client="lufy",
                        session_id=str(number),
                        source=source,
                    )
                )
                assert stored == identity
            build["gate"] += tick() - start
            for mode, index in indexes.items():
                start = tick()
                batch = []
                for identity in session.turns if mode == "fts" else session.replies:
                    text = available[identity]
                    if mode == "concat" and (prev := session.replies[identity]):
                        text = available[prev] + "\n" + text
                    batch.append((identity, text))
                index.executemany("INSERT INTO docs VALUES (?,?)", batch)
                index.commit()
                build[mode] += tick() - start
            for q in session.questions:
                if not q.gold:
                    continue
                query = MemoryQuery(
                    **SCOPE, text=q.text, keyword_only=True, top_k=8, effective_at=NOW
                )
                start = tick()
                recalled = await gate.recall(query)
                lookup["gate"].append(tick() - start)
                ids = [m.id for m in recalled.memories]
                assert recalled.abstained == (not ids)
                assert all(m.content == available[m.id] for m in recalled.memories)
                scores = {}
                for mode, index in indexes.items():
                    start = tick()
                    scores[mode] = search(index, q.text)
                    lookup[mode].append(tick() - start)
                lists = rank(
                    available, replies, scores["fts"], scores["user"], scores["concat"], ids
                )
                metrics = {arm: metric(lists[arm], q.gold, available) for arm in ARMS}
                results.append((q, lists, metrics))
        for mode, index in {"gate": db, **indexes}.items():
            sizes[mode] += (
                index.execute("PRAGMA page_count").fetchone()[0]
                * index.execute("PRAGMA page_size").fetchone()[0]
            )
    return results


def compare(hits, mrr, confirmation):
    """Integer-scaled paired resampling keeps true ties between controls."""
    scale = math.lcm(*(x.denominator for row in hits for x in row))
    rows = [[int(x * scale) for x in row] for row in hits]
    totals = list(map(sum, zip(*rows, strict=True)))
    best = max(totals[:-1])
    wins = {
        k: sum(row[-1] > row[i] for row in rows)
        for i, k in enumerate(CONTROLS)
        if totals[i] == best
    }
    denom = scale * len(rows)
    gap = Fraction(totals[-1] - best, denom)
    delta = mrr[-1] - max(mrr[:-1])
    rng = random.Random(301)  # noqa: S311 - seeded resampling
    draws = []
    for _ in range(10000):
        sample = rng.choices(rows, k=len(rows))
        *controls, candidate = map(sum, zip(*sample, strict=True))
        draws.append(candidate - max(controls))
    draws.sort()
    failures = []
    if gap < Fraction(1, 20):
        failures.append("hit8")
    if draws[249] <= 0:
        failures.append("lower_bound")
    if delta < Fraction(-1, 50):
        failures.append("mrr8")
    if confirmation and min(wins.values()) < 7:
        failures.append("participant_wins")
    return {
        "hit8_delta": float(gap),
        "ci95": [draws[249] / denom, draws[9749] / denom],
        "mrr8_delta": float(delta),
        "wins_vs_best": wins,
        "failed": failures,
        "passed": not failures,
    }


def summarize(panel, confirmation):
    assert panel and all(panel)
    rows = [row for person in panel for row in person]
    means, totals = {}, {}
    hits, mrr = [], []
    for arm in ARMS:
        groups = [[metrics[arm] for _, _, metrics in person] for person in panel]
        hits.append([Fraction(sum(r[1] for r in g), len(g)) for g in groups])
        mrr.append(sum(sum((r[2] for r in g), Fraction()) / len(g) for g in groups) / len(panel))
        means[arm] = {
            name: fmean(fmean(r[i] for r in g) for g in groups) for i, name in enumerate(METRICS)
        }
        totals[arm] = {
            "ids": sum(r[-2] for g in groups for r in g),
            "bytes": sum(r[-1] for g in groups for r in g),
            "hits": sum(r[1] for g in groups for r in g),
        }
    changes = Counter()
    for q, lists, _ in rows:
        for gold in q.gold:
            a, b = [
                lists[k].index(gold) + 1 if gold in lists[k] else 9 for k in ("filter", "quarter")
            ]
            changes["gained"] += a == 9 and b < 9
            changes["lost"] += b == 9 and a < 9
            changes["promoted_in_top8"] += b < a < 9
            changes["demoted_in_top8"] += a < b < 9
            changes["unchanged"] += a == b
    return {
        "participants": len(panel),
        "questions": len(rows),
        "eligible_pairs": sum(changes.values()),
        "macro": means,
        "totals": totals,
        "vs_filter": dict(changes),
        "comparison": compare(list(zip(*hits, strict=True)), mrr, confirmation),
    }


async def screen(panel, confirmation):
    for person in panel:
        assert any(q.gold and not q.future for s in person.values() for q in s.questions)
    build, sizes, lookup = Counter(), Counter(), defaultdict(list)
    results = [await participant(person, build, sizes, lookup) for person in panel]
    sensitivity = [[r for r in person if not r[0].future] for person in results]
    costs = {}
    for mode, values in lookup.items():
        ordered = sorted(values)
        costs[mode] = {
            "build_ns": build[mode],
            "sum_final_db_bytes": sizes[mode],
            "lookups": len(values),
            "lookup_ns": sum(values),
            "lookup_percentiles_ns": {
                str(p): ordered[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)
            },
        }
    return {
        "primary": summarize(results, confirmation),
        "without_mixed": summarize(sensitivity, confirmation),
        "ranking_sha256": {
            arm: digest([[lists[arm] for _, lists, _ in person] for person in results])
            for arm in ARMS
        },
        "cost": costs,
    }


def environment():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    assert platform.python_implementation() == "CPython" and platform.python_version() == "3.12.3"
    assert sqlite3.sqlite_version == "3.45.1" and os.environ.get("PYTHONHASHSEED") == "0"
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9)
    assert not git("status", "--porcelain") and not git("branch", "--show-current")
    assert git("rev-parse", "HEAD:morgan_brain") == TREE
    assert Path(__file__).resolve() == Path.cwd() / "tests/benchmarks/conversation_turns.py"
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] == "morgan_brain" and getattr(module, "__file__", None):
            assert Path(module.__file__).resolve().is_relative_to(Path.cwd() / "morgan_brain")
    return {
        "cpu": cpu,
        "base": BASE,
        "tree": TREE,
        "head": git("rev-parse", "HEAD"),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def require_pass(receipt, study):
    payload = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    assert receipt["receipt_sha256"] == digest(payload)
    assert receipt["study"] == study and receipt["split"] == "dev"
    primary = receipt["primary"]
    assert primary["participants"] == 8 and primary["questions"] == receipt["counts"]["labeled"]
    result = primary["comparison"]
    assert result["passed"] is True and not result["failed"]
    assert result["hit8_delta"] >= 0.05 and result["ci95"][0] > 0 and result["mrr8_delta"] >= -0.02


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dev", action="store_true")
    choice.add_argument("--confirm", metavar="DEV.json", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    configure_logging(logging.CRITICAL)
    env = environment()
    people, counts = load(args.directory)
    names = sorted(people, key=lambda user: digest([301, user]))
    study = {
        "environment": env,
        "files": PINS,
        "inventory": counts,
        "dev_sha256": digest(names[:8]),
        "confirm_sha256": digest(names[8:]),
    }
    panel = [people[name] for name in names]
    dev_hash = None
    if args.confirm:
        receipt = json.loads(args.confirm.read_bytes())
        require_pass(receipt, study)
        assert receipt["counts"] == inventory(panel[:8])
        dev_hash = receipt["receipt_sha256"]
    chosen = panel[:8] if args.dev else panel[8:]
    result = {
        "study": study,
        "split": "dev" if args.dev else "confirm",
        "development_receipt": dev_hash,
        "counts": inventory(chosen),
        **asyncio.run(screen(chosen, not args.dev)),
    }
    assert environment() == env
    return {**result, "receipt_sha256": digest(result)}


def _report_error(kind, value, tb):
    # Never expose JSON or validation details from participant data.
    while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == __file__:
        tb = tb.tb_next
    print(f"Conversation replay failed ({kind.__name__}, line {tb.tb_lineno})", file=sys.stderr)


if __name__ == "__main__":
    sys.excepthook = _report_error
    print(json.dumps(main(), sort_keys=True, allow_nan=False, separators=(",", ":")))
