"""Development screen only. Pass pinned dev.json and eval.json. Output contains no trivia."""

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
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.evidence import fact_text
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.knowledge.extract import content_words, shared_words
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import to_match_query
from morgan_brain.models import MemoryQuery, TemporalFact

PINS = (
    (4656349, "ec08abf2b0d89eca6eac02f6f5ae72f46211c256aadb51760e252eafce14e961", 3994),
    (4660561, "14d29d8180d2eaa44eda444debba08f292f42337e098e5b717455e462d278451", 3996),
)
NOW = datetime(2025, 1, 1, tzinfo=UTC)
SCOPE = {"user_id": "synthetic", "project": "trivia"}
CONTROLS = ("empty", "gate", "exact", "fts")
ARMS = (*CONTROLS, "any_tie_bound", "stable_bound")
METRICS = ("hit1", "hit8", "mrr8", "ndcg8")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def load(paths):
    blobs = []
    for path, (size, sha, _) in zip(paths, PINS, strict=True):
        assert path.stat().st_size == size
        blob = path.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == sha
        blobs.append(blob)
    data = [json.loads(b)["Questions"] for b in blobs]
    assert [len(rows) for rows in data] == [pin[2] for pin in PINS]
    return data


def nfc(text):
    return unicodedata.normalize("NFC", text or "").strip()


def links(row):
    def norm(text):
        return " ".join(nfc(text).casefold().split())

    yield "question", norm(row["RawQuestion"])
    for p in row["Parses"]:
        yield "mid", (p["TopicEntityMid"] or "").strip()
        yield "name", norm(p["TopicEntityName"])


def grouping(dev, evaluation):
    first, neighbors = {}, defaultdict(set)
    for i, row in enumerate(dev + evaluation):
        for key in links(row):
            if key[1]:
                j = first.setdefault(key, i)
                neighbors[i].add(j)
                neighbors[j].add(i)
    eval_keys = {k for r in evaluation for k in links(r) if k[1]}
    direct = sum(not eval_keys.isdisjoint(links(r)) for r in dev)
    clean, seen = {}, set()
    for start in range(len(dev)):
        if start in seen:
            continue
        group, todo = set(), {start}
        while todo:
            i = todo.pop()
            group.add(i)
            todo.update(neighbors[i] - group)
        seen.update(group)
        if max(group) < len(dev):
            clean.update(dict.fromkeys(group, start))
    return clean, direct


def parse(row):
    if len(row["Parses"]) != 1:
        return "parse_count"
    p = row["Parses"][0]
    rel = p["InferentialChain"] or ""
    if ".." in rel:
        return "multiple_relations"
    if len(p["Answers"]) != 1:
        return "answer_count"
    ans = p["Answers"][0]
    edge = (p["TopicEntityMid"], rel, ans["AnswersMid"])
    label = min(filter(None, map(nfc, ans["AnswersName"] or [])), default="")
    triple = (nfc(p["TopicEntityName"]), rel, label)
    if not all(map(nfc, (row["RawQuestion"], row["Question-ID"], p["Parse-Id"], *edge, *triple))):
        return "blank"
    return edge, triple


def admit(dev, evaluation):
    clean, direct = grouping(dev, evaluation)
    excluded = Counter(overlap=len(dev) - len(clean))
    renderings, identities = defaultdict(set), defaultdict(set)
    eligible = {}
    for i, row in enumerate(dev):
        if i not in clean:
            continue
        parsed = parse(row)
        if isinstance(parsed, str):
            excluded[parsed] += 1
            continue
        edge, triple = eligible[i] = parsed
        renderings[edge].add(triple)
        identities[triple[:2]].add(edge)
    queries, inventory = [], {}
    for i, (edge, triple) in eligible.items():
        if len(renderings[edge]) > 1:
            excluded["incompatible_renderings"] += 1
        elif len(identities[triple[:2]]) > 1:
            excluded["multiple_identities"] += 1
        else:
            inventory[edge] = triple
            queries.append((clean[i], dev[i]["Question-ID"], dev[i]["RawQuestion"], digest(edge)))
    assert len(queries) + sum(excluded.values()) == len(dev)
    relations, answers = set(), set()
    for row in evaluation:
        for p in row["Parses"]:
            relations.add(p["InferentialChain"])
            answers.update(a["AnswersMid"] for a in p["Answers"])
    counts = {
        "dev": len(dev),
        "eval": len(evaluation),
        "direct_overlap": direct,
        "excluded": dict(excluded),
        "eligible_before_conflicts": len(eligible),
        "admitted": len(queries),
        "edges": len(inventory),
        "groups": len({q[0] for q in queries}),
        "duplicates": len(queries) - len(inventory),
        "shared_relations": len(relations & {e[1] for e in inventory}),
        "shared_answer_ids": len(answers & {e[2] for e in inventory}),
        "queries_sha256": digest(queries),
        "inventory_sha256": digest(sorted(inventory.items())),
    }
    return inventory, queries, counts


def bounds(scores, exact, gold):
    """Optimistic ranks. Only preceding equal-primary rows can constrain stable promotion."""
    primary = scores[gold]
    if not primary:
        return 0, 0
    first = 1 + sum(v > primary for v in scores)
    return first, first + sum(scores[i] == primary and exact[i] >= exact[gold] for i in range(gold))


def ranking(ids, scores):
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])[:8] if scores[i]]


def metric(rank):
    if not 1 <= rank <= 8:
        return (0, 0, 0, 0)
    return (int(rank == 1), 1, 1 / rank, 1 / math.log2(rank + 1))


def summary(rows):
    return {
        name: dict(zip(METRICS, map(fmean, zip(*arm, strict=True)), strict=True))
        for name, arm in zip(ARMS, zip(*rows, strict=True), strict=True)
    }


async def order(inventory, queries, seed):
    with closing(open_db(":memory:")) as db, closing(sqlite3.connect(":memory:")) as fts:
        gate = MemoryGate(build_memory_module(db, embedder=None, dim=16, clock=lambda: NOW))
        rendered = {}
        for edge in sorted(inventory, key=lambda e: digest([seed, e])):
            s, p, o = inventory[edge]
            fact = TemporalFact(
                **SCOPE,
                id=digest(edge),
                subject=s,
                predicate=p,
                object=o,
                valid_from=NOW,
                source="tool_observed",
            )
            identity = await gate.upsert_fact(fact, now=NOW)
            assert identity == fact.id
            rendered[identity] = fact_text(fact)
        current = await gate.current_facts(**SCOPE, effective_at=NOW)
        ids = [f.id for f in current]
        assert len(ids) == len(inventory) and {f.id: fact_text(f) for f in current} == rendered
        fts.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED,content,"
            "tokenize='unicode61 remove_diacritics 2')"
        )
        fts.executemany("INSERT INTO docs VALUES (?,?)", ((i, rendered[i]) for i in ids))
        tokens = [content_words(rendered[i]) for i in ids]
        orders, values = [], []
        misses = 0
        for _, qid, text, gold in queries:
            q = MemoryQuery(**SCOPE, text=text, effective_at=NOW, keyword_only=True, top_k=8)
            result = await gate.recall(q)
            returned = [m.id for m in result.memories]
            terms = content_words(text)
            scores = [shared_words(terms, rendered[i]) for i in ids]
            assert ranking(ids, scores) == returned and result.abstained == (not returned)
            exact = [len(terms & words) for words in tokens]
            match = to_match_query(text)
            sql = "SELECT id FROM docs WHERE docs MATCH ? ORDER BY rank,rowid LIMIT 8"
            bm25 = [r[0] for r in fts.execute(sql, (match,))] if match else []
            lists = [[], returned, ranking(ids, exact), bm25]
            orders.append([qid, *lists])
            ranks = [lst.index(gold) + 1 if gold in lst else 0 for lst in lists]
            ranks.extend(bounds(scores, exact, ids.index(gold)))
            misses += ranks[-1] == 0
            values.append(list(map(metric, ranks)))
        return values, {
            "seed": seed,
            "ingestion_sha256": digest(list(rendered)),
            "observed_sha256": digest(ids),
            "ranks_sha256": digest(orders),
            "zero_primary": misses,
            "metrics": summary(values),
        }


def interval(groups):
    blocks = []
    for k in sorted(groups):
        rows = groups[k]
        blocks.append([len(rows), *map(sum, zip(*rows, strict=True))])
    n = len(blocks)
    rng = random.Random(301)  # noqa: S311 - paired bootstrap
    draws = []
    for _ in range(10000):
        sample = (blocks[rng.randrange(n)] for _ in blocks)
        count, *controls, bound = map(sum, zip(*sample, strict=True))
        draws.append((bound - max(controls)) / count)
    draws.sort()
    return [draws[249], draws[9749]]


async def screen(dev, evaluation):
    inventory, queries, counts = admit(dev, evaluation)
    if counts["admitted"] < 600 or counts["groups"] < 400:
        return {"counts": counts, "decision": "defer"}
    first, a = await order(inventory, queries, 301)
    second, b = await order(inventory, queries, 853)
    groups = defaultdict(list)
    combined = []
    for query, left, right in zip(queries, first, second, strict=True):
        row = [
            [(x + y) / 2 for x, y in zip(m, n, strict=True)]
            for m, n in zip(left, right, strict=True)
        ]
        combined.append(row)
        groups[query[0]].append([metrics[-1] for metrics in [*row[:-2], row[-1]]])
    means = summary(combined)
    best = max(CONTROLS, key=lambda name: means[name]["ndcg8"])
    gap = means["stable_bound"]["ndcg8"] - means[best]["ndcg8"]
    return {
        "counts": counts,
        "orders": [a, b],
        "changed_order": a["observed_sha256"] != b["observed_sha256"],
        "metrics": means,
        "strongest": best,
        "stable_gap": gap,
        "paired_ci95": interval(groups),
        "decision": "reject" if gap < 0.020 else "feasible",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    assert platform.python_version() == "3.12.3" and sqlite3.sqlite_version == "3.45.1"
    assert len(os.sched_getaffinity(0)) == 1
    configure_logging(logging.CRITICAL)
    return {
        "inputs": PINS,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **asyncio.run(screen(*load((args.dev, args.evaluation)))),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    print(json.dumps(main(), allow_nan=False, sort_keys=True, separators=(",", ":")))
