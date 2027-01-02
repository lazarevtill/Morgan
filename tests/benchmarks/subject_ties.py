"""Bound subject tie promotion on the frozen development sample without ranking a candidate."""

import argparse
import hashlib
import json
import os
import platform
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean

from morgan_brain.memory.knowledge.extract import content_words, shared_words, words
from morgan_brain.memory.store.fts import to_match_query
from tests.benchmarks import fact_ties as t

RECEIPT = (
    Path(__file__).resolve().parents[2]
    / "docs/measurements/2027-01-01-fact-ranking/development.json"
)
SHA = "be1f3a30f57c5cff56328a65cb0132242a7ba793fdbbc7266f61596f88f8578f"
CONTROLS = (*t.CONTROLS, "w1", "w2", "w4", "phrase")
ARMS = (*CONTROLS, "subject_bound")


def tokens(text):
    return words(t.nfc(text).casefold())


def contains(query, subject):
    n = len(subject)
    return bool(n) and any(query[i : i + n] == subject for i in range(len(query) - n + 1))


def index(db, fields):
    db.execute(
        "CREATE VIRTUAL TABLE flat USING fts5(id UNINDEXED,content,"
        "tokenize='unicode61 remove_diacritics 2')"
    )
    db.execute(
        "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED,subject,predicate,object,"
        "tokenize='unicode61 remove_diacritics 2')"
    )
    db.executemany(
        "INSERT INTO flat VALUES (?,?)", ((i, " ".join(row)) for i, row in fields.items())
    )
    db.executemany("INSERT INTO docs VALUES (?,?,?,?)", ((i, *row) for i, row in fields.items()))


def controls(db, text, phrases):
    match = to_match_query(text)
    if not match:
        return [[], [], [], [], []]
    sql = "SELECT id FROM flat WHERE flat MATCH ? ORDER BY rank,rowid LIMIT 8"
    plain = [r[0] for r in db.execute(sql, (match,))]
    sql = "SELECT id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs,0,?,1,1),rowid"
    result = [plain]
    promoted = []
    for weight in (1, 2, 4):
        ids = [r[0] for r in db.execute(sql, (match, weight))]
        result.append(ids[:8])
        if weight == 1:
            assert plain == ids[:8]
            question = tokens(text)
            promoted = sorted(ids, key=lambda i: not contains(question, phrases[i]))[:8]
    return [*result, promoted]


def summary(rows):
    return {
        arm: dict(zip(t.METRICS, map(fmean, zip(*values, strict=True)), strict=True))
        for arm, values in zip(ARMS, zip(*rows, strict=True), strict=True)
    }


def order(inventory, queries, expected):
    seed = expected["seed"]
    fields = {}
    for edge in sorted(inventory, key=lambda e: t.digest([seed, e])):
        s, p, o = inventory[edge]
        fields[t.digest(edge)] = (s, p.replace("_", " "), o)
    ids = list(fields)
    observed = t.digest(ids)
    assert observed == expected["ingestion_sha256"] == expected["observed_sha256"]
    rendered = [" ".join(row) for row in fields.values()]
    full = [content_words(text) for text in rendered]
    subjects = [content_words(row[0]) for row in fields.values()]
    phrases = {i: tokens(row[0]) for i, row in fields.items()}
    orders, values, bounds = [], [], []
    exposed = 0
    with closing(sqlite3.connect(":memory:")) as db:
        index(db, fields)
        for _, qid, text, gold in queries:
            terms = content_words(text)
            primary = [shared_words(terms, row) for row in rendered]
            exact = [len(terms & row) for row in full]
            lists = [
                [],
                t.ranking(ids, primary),
                t.ranking(ids, exact),
                *controls(db, text, phrases),
            ]
            orders.append([qid, *lists])
            ranks = [lst.index(gold) + 1 if gold in lst else 0 for lst in lists]
            subject = [len(terms & row) for row in subjects]
            _, bound = t.bounds(primary, subject, ids.index(gold))
            bounds.append(bound)
            exposed += contains(tokens(text), phrases[gold])
            values.append(list(map(t.metric, [*ranks, bound])))
    original = t.digest([row[: 1 + len(t.CONTROLS)] for row in orders])
    assert original == expected["ranks_sha256"]
    assert bounds.count(0) == expected["zero_primary"]
    return values, {
        "seed": seed,
        "observed_sha256": observed,
        "ranks_sha256": original,
        "controls_sha256": t.digest(orders),
        "bound_ranks_sha256": t.digest(bounds),
        "gold_phrase_exposed": exposed,
        "distinct_subjects": len({s for s, _, _ in fields.values()}),
        "zero_primary": bounds.count(0),
        "metrics": summary(values),
    }


def gap(metrics):
    return metrics["subject_bound"]["ndcg8"] - max(metrics[k]["ndcg8"] for k in CONTROLS)


def decision(means, orders, ci):
    strongest = max(CONTROLS, key=lambda k: means[k]["ndcg8"])
    coverage = max(CONTROLS, key=lambda k: means[k]["hit8"])
    change = means["subject_bound"]["hit8"] - means[coverage]["hit8"]
    deltas = [gap(order["metrics"]) for order in orders]
    failures = []
    if gap(means) < 0.020:
        failures.append("mean")
    if min(deltas) <= 0:
        failures.append("order")
    if ci[0] <= 0:
        failures.append("interval")
    if change < -0.010:
        failures.append("coverage")
    return {
        "strongest": strongest,
        "coverage_control": coverage,
        "hit8_delta": change,
        "order_gaps": deltas,
        "stable_gap": gap(means),
        "paired_ci95": ci,
        "failed": failures,
        "decision": "reject" if failures else "feasible",
    }


def screen(dev, evaluation, reference):
    inventory, queries, counts = t.admit(dev, evaluation)
    assert counts == reference["counts"]
    a, b = reference["orders"]
    left, first = order(inventory, queries, a)
    right, second = order(inventory, queries, b)
    groups = defaultdict(list)
    combined = []
    for query, x, y in zip(queries, left, right, strict=True):
        row = [[(u + v) / 2 for u, v in zip(m, n, strict=True)] for m, n in zip(x, y, strict=True)]
        combined.append(row)
        groups[query[0]].append([metrics[-1] for metrics in row])
    means = summary(combined)
    orders = [first, second]
    return {
        "counts": counts,
        "orders": orders,
        "metrics": means,
        **decision(means, orders, t.interval(groups)),
    }


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    (cpu,) = os.sched_getaffinity(0)
    assert cpu in (4, 9)
    assert platform.python_version() == "3.12.3" and sqlite3.sqlite_version == "3.45.1"
    blob = RECEIPT.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == SHA
    ref = json.loads(blob)
    assert hashlib.sha256(Path(t.__file__).read_bytes()).hexdigest() == ref["script_sha256"]
    assert ref["inputs"] == list(map(list, t.PINS))
    return {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cpu": cpu,
        "inputs": t.PINS,
        "development_sha256": SHA,
        **screen(*t.load((args.dev, args.evaluation)), ref),
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, separators=(",", ":"), allow_nan=False))
