"""Replay frozen MIRACL rankings offline with --dev ROOT or after replication --holdout ROOT.

ROOT contains ru/, fi/ and ja/ as needed. Invalid inputs stop the experiment.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import unicodedata
from collections import Counter, defaultdict
from itertools import batched, zip_longest
from pathlib import Path
from statistics import fmean

from morgan_brain.memory.recall import fusion

SCRIPT = Path(__file__).resolve()
MANIFEST = SCRIPT.parents[2] / "docs/measurements/2026-12-31-shallow-fusion/inputs.json"
PIN = "42c600d0c31c4e33d9fef86745ecb863b83444bf4deab049be17034989df6a13"
FUSION = "296ff4696203ec00b8b701afb2b0b8ca344083a84e6f84d831118763187527e2"
SOURCES = ("mdpr", "bm25", "hybrid")
MATCHED = ("bm25", "mdpr", "alternate", "score_sum", "rrf60", "rrf10")
DISCOUNT = [1 / math.log2(r + 1) for r in range(1, 9)]
COUNTS = ("positive", "zero", "unjudged")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, manifest):
    for language, pins in manifest.items():
        for name, (size, expected) in pins.items():
            path = root / language / (name + (".gz" if name in SOURCES else ".tsv"))
            check(
                path.stat().st_size == size and digest(path) == expected,
                f"Bad {language} {name} pin",
            )


def judgments(directory):
    labels = {}
    equal = defaultdict(set)
    with (directory / "topics.tsv").open(encoding="utf-8") as topics:
        for line in topics:
            row = line.rstrip("\r\n").split("\t")
            check(len(row) == 2 and row[0].strip() and row[1].strip(), "Malformed topic")
            q, text = row
            check(q not in labels, "Repeated topic")
            labels[q] = {}
            key = " ".join(unicodedata.normalize("NFC", text).casefold().split())
            equal["question", key].add(q)
    duplicates = 0
    with (directory / "labels.tsv").open(encoding="utf-8") as qrels:
        for line in qrels:
            row = line.split()
            check(len(row) == 4 and row[0] in labels and row[3] in ("0", "1"), "Bad judgment")
            q, _, doc, value = row
            answers = labels[q]
            duplicates += doc in answers
            check(answers.setdefault(doc, int(value)) == int(value), "Conflicting judgment")
            if value == "1":
                equal["positive", doc].add(q)
    check(all(any(a.values()) for a in labels.values()), "Topic missing a positive")
    edges = defaultdict(set)
    for group in equal.values():
        first = min(group)
        edges[first].update(group)
        for q in group:
            edges[q].add(first)
    components = []
    seen = set()
    for q in sorted(labels):
        if q in seen:
            continue
        group = set()
        todo = {q}
        while todo:
            member = todo.pop()
            group.add(member)
            todo.update(edges[member] - group)
        seen.update(group)
        components.append(sorted(group))
    return labels, components, duplicates


def prefixes(path, batch, known, stats):
    """Rescan compressed streams per batch. Check duplicate IDs even below depth 64."""
    pools = {q: {} for q in batch}
    with gzip.open(path, "rt", encoding="utf-8") as archive:
        for line in archive:
            fields = line.split()
            check(len(fields) == 6 and fields[0] in known, "Unknown topic or malformed run")
            q, _, doc, rank, raw, _ = fields
            if q not in pools:
                continue
            try:
                score = float(raw)
            except ValueError:
                raise ValueError("Malformed score") from None
            check(rank.isdecimal() and math.isfinite(score), "Invalid rank or score")
            check(doc not in pools[q], "Duplicate ranked ID")
            pools[q][doc] = score
    for q, pool in pools.items():
        n = len(pool)
        stats["rows"] += n
        stats["missing"] += n == 0
        for depth in (8, 16, 64):
            stats[f"nonempty_below_{depth}"] += 0 < n < depth
        # Stable sort remembers file order within numeric ties.
        pools[q] = sorted(pool.items(), key=lambda item: item[1], reverse=True)[:64]
    return pools


def score_sum(mdpr, bm25):
    """Normalize within the supplied prefixes, retaining dense-first order on ties."""
    totals = {}
    for source in (mdpr, bm25):
        if source:
            high, low = source[0][1], source[-1][1]
            for doc, score in source:
                scaled = (score - low) / (high - low) if high != low else 0
                totals[doc] = totals.get(doc, 0) + scaled
    return sorted(totals, key=totals.get, reverse=True)[:8]


def references(d, b, hybrid):
    interleave = (doc for pair in zip_longest(d, b) for doc in pair if doc is not None)
    return {
        "empty": [],
        "mdpr": d[:8],
        "bm25": b[:8],
        "hybrid": [doc for doc, _ in hybrid[:8]],
        "alternate": list(dict.fromkeys(interleave))[:8],
    }


def arms(mdpr, bm25, hybrid):
    dense = [doc for doc, _ in mdpr[:64]]
    sparse = [doc for doc, _ in bm25[:64]]
    d, b = dense[:16], sparse[:16]
    lists = references(d, b, hybrid)
    lists["score_sum"] = score_sum(mdpr[:16], bm25[:16])
    for prefix, inputs in (("rrf", [d, b]), ("keyword", [b, d]), ("deep", [dense, sparse])):
        for k in (60, 10):
            lists[prefix + str(k)] = fusion.reciprocal_rank_fusion(inputs, k=k)[:8]
    return lists, {"union16": set(d) | set(b), "union64": set(dense) | set(sparse)}


def metrics(ranking, labels, positives):
    hits = [i for i, doc in enumerate(ranking) if labels.get(doc) == 1]
    zeros = sum(labels.get(doc) == 0 for doc in ranking)
    return {
        "ndcg": sum(DISCOUNT[i] for i in hits) / sum(DISCOUNT[:positives]),
        "mrr": 1 / (hits[0] + 1) if hits else 0,
        "hit1": bool(hits and hits[0] == 0),
        "hit8": bool(hits),
        "recall": len(hits) / positives,
        "all": len(hits) == positives,
        "positive": len(hits),
        "zero": zeros,
        "unjudged": len(ranking) - len(hits) - zeros,
    }


def summarize(rows):
    return {
        key: sum(r[key] for r in rows) if key in COUNTS else fmean(r[key] for r in rows)
        for key in rows[0]
    }


def cohort(directory):
    labels, groups, duplicates = judgments(directory)
    check(len(labels) >= 700 and len(groups) >= 400, "Insufficient topic or component coverage")
    return labels, groups, duplicates


def language(directory):
    return replay(directory, *cohort(directory))


def batches(directory, labels, counts):
    for batch in batched(sorted(labels), 250):
        runs = {s: prefixes(directory / f"{s}.gz", batch, labels, counts[s]) for s in SOURCES}
        for q in batch:
            yield q, tuple(runs[s][q] for s in SOURCES)


def replay(directory, labels, groups, duplicates):
    counts = defaultdict(Counter)
    rankings = ((q, *arms(*sources)) for q, sources in batches(directory, labels, counts))
    return evaluate(labels, groups, duplicates, counts, rankings, MATCHED, (60, 10))


def evaluate(labels, groups, duplicates, counts, rankings, matched, comparison):
    """The last two matched arms are the incumbent and candidate, in that order."""
    before, after = comparison
    incumbent, candidate = matched[-2:]
    scores = defaultdict(list)
    hashes = defaultdict(hashlib.sha256)
    paired = Counter()
    topics = {}
    fully = []
    for q, lists, unions in rankings:
        answers = labels[q]
        n = sum(answers.values())
        old, new = lists[incumbent], lists[candidate]
        for k in comparison:
            lists[f"condensed{k}"] = [doc for doc in lists[f"rrf{k}"] if doc in answers]
        for name, ranking in lists.items():
            hashes[name].update(json.dumps([q, ranking]).encode() + b"\n")
            scores[name].append(metrics(ranking, answers, n))
        for name, union in unions.items():
            covered = sum(answers.get(d, 0) for d in union)
            scores[name].append(
                {
                    "hit": covered > 0,
                    "fraction": covered / n,
                    "all": covered == n,
                    "positive": covered,
                    "oracle_recall8": min(8, covered) / n,
                }
            )
        topics[q] = [scores[name][-1]["ndcg"] for name in matched]
        a, b = topics[q][-2:]
        paired["wins"] += b > a
        paired["ties"] += b == a
        paired["losses"] += b < a
        paired["changed"] += old != new
        paired["unjudged_additions"] += len(set(new) - set(old) - answers.keys())
        if len(lists[f"condensed{before}"]) == len(lists[f"condensed{after}"]) == 8:
            fully.append((a, b))

    stats = {name: summarize(rows) for name, rows in scores.items()}
    deltas = {key: stats[candidate][key] - stats[incumbent][key] for key in ("hit8", "recall")}
    for prefix in ("rrf", "keyword", "condensed", "deep"):
        if f"{prefix}{before}" in stats:
            deltas[prefix] = stats[f"{prefix}{after}"]["ndcg"] - stats[f"{prefix}{before}"]["ndcg"]
    full = {"topics": len(fully)}
    if fully:
        full[incumbent], full[candidate] = map(fmean, zip(*fully, strict=True))
        deltas["fully"] = full[candidate] - full[incumbent]
    blocks = [
        [len(g), *(sum(col) for col in zip(*(topics[q] for q in g), strict=True))] for g in groups
    ]
    report = {
        "topics": len(labels),
        "components": len(groups),
        "duplicate_labels": duplicates,
        "positives": sum(sum(v.values()) for v in labels.values()),
        "groups_sha256": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
        "rankings_sha256": {k: h.hexdigest() for k, h in hashes.items()},
        "lists": counts,
        "arms": stats,
        "paired": paired,
        "common_judged": full,
        "delta": deltas,
        "reversals": [
            k
            for k in ("keyword", "condensed", "deep", "fully")
            if k in deltas and deltas[k] * deltas["rrf"] < 0
        ],
    }
    return report, blocks


def gap(vectors):
    means = [fmean(column) for column in zip(*vectors, strict=True)]
    return means[-1] - max(means[:-1])


def draw(blocks, rng):
    """Pool every topic in each sampled component, keeping multiplicities."""
    count = len(blocks)
    sample = (blocks[rng.randrange(count)] for _ in blocks)
    n, *sums = map(sum, zip(*sample, strict=True))
    return [s / n for s in sums]


def interval(panels):
    rng = random.Random(301)  # noqa: S311 - prescribed component bootstrap
    draws = sorted(gap(draw(blocks, rng) for blocks in panels) for _ in range(10_000))
    return [draws[249], draws[9749]]


def decision(reports, ci, matched=MATCHED):
    failed = []
    vectors = []
    for code, r in reports.items():
        vector = [r["arms"][arm]["ndcg"] for arm in matched]
        vectors.append(vector)
        r["margin"] = gap([vector])
        if r["margin"] <= 0:
            failed.append(code + "_margin")
        for key in ("hit8", "recall", "keyword", "condensed"):
            if r["delta"][key] < (-0.010 if key in ("hit8", "recall") else 0):
                failed.append(code + "_" + key)

    margin = gap(vectors)
    if margin < 0.020:
        failed.append("two_points")
    if ci[0] <= 0:
        failed.append("lower_bound")
    means = {
        name: summarize([r["arms"][name] for r in reports.values()])
        for name in next(iter(reports.values()))["arms"]
    }
    strongest = max(matched[:-1], key=lambda k: means[k]["ndcg"])
    return {
        "passed": not failed,
        "failed": failed,
        "margin": margin,
        "interval": ci,
        "strongest": strongest,
        "arms": means,
    }


def identity():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    root = Path.cwd()
    module = Path(fusion.__file__).resolve()
    check(
        Path(git("rev-parse", "--show-toplevel")) == root and not git("status", "--porcelain"),
        "Run from a clean checkout",
    )
    check(
        module == root / "morgan_brain/memory/recall/fusion.py" and digest(module) == FUSION,
        "Wrong fusion implementation",
    )
    check(
        platform.system() == "Windows"
        and platform.python_version() == "3.12.10"
        and os.environ.get("PYTHONHASHSEED") == "0",
        "Wrong platform or hash seed",
    )
    return {
        "head": git("rev-parse", "HEAD"),
        "runner_sha256": digest(SCRIPT),
        "fusion_sha256": FUSION,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dev", type=Path)
    group.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    source = identity()
    check(digest(MANIFEST) == PIN, "Changed manifest")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    codes = ("ru",) if args.dev else ("fi", "ja")
    root = args.dev or args.holdout
    verify(root, {code: manifest[code] for code in codes})
    reports, panels = {}, []
    for code in codes:
        reports[code], blocks = language(root / code)
        panels.append(blocks)
    result = decision(reports, interval(panels))
    check(identity() == source, "Checkout changed")
    print(
        json.dumps(
            {
                **source,
                "manifest_sha256": PIN,
                "split": "dev" if args.dev else "holdout",
                "languages": reports,
                **result,
            },
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
