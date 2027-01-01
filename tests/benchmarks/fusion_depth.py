"""Replay fixed-k (60) fusion at three depths on fresh MIRACL languages.

Run with --dev ROOT for id/. Only after independent development replication,
use --holdout ROOT for the shared fi/ and ja/ panel. Emit aggregates only.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from morgan_brain.memory.recall.fusion import reciprocal_rank_fusion
from tests.benchmarks import shallow_fusion as base

SCRIPT = Path(__file__).resolve()
INDONESIAN = {
    "topics": [42043, "c5d9d5de2913beeb003ee0ef63e4537c2f632940ed077bfb2e9e8a3b5943096d"],
    "bm25": [9642081, "c7604b9f24f2d01dc576a6705482d9001cd4dee2a27944099f8054f3ad0600f5"],
    "mdpr": [10865465, "bd8d35dbcc4c07974b654fa62e22f5aee7d1ce556765313b2964a3cd6c4313aa"],
    "hybrid": [11320626, "95236af34f6601d5a6f26d51100569074af94e81dc08ada9c7c2a602b53ba452"],
    "labels": [176946, "6270863499b1be946be0883e8815b52ffb21e56181e9dc67596eaeb61494a61c"],
}
DEPTHS = (16, 32, 64)
# Keep the incumbent and candidate last for paired diagnostics and the bootstrap.
MATCHED = (
    "bm25",
    "mdpr",
    "alternate",
    "score_sum16",
    "score_sum32",
    "score_sum64",
    "rrf32",
    "rrf16",
    "rrf64",
)


def arms(mdpr, bm25, hybrid):
    dense = [doc for doc, _ in mdpr[:64]]
    sparse = [doc for doc, _ in bm25[:64]]
    lists = base.references(dense[:16], sparse[:16], hybrid)
    unions = {}
    for depth in DEPTHS:
        d, b = dense[:depth], sparse[:depth]
        unions[f"union{depth}"] = set(d) | set(b)
        fused = reciprocal_rank_fusion([d, b], k=60)
        lists[f"rrf{depth}"] = fused[:8]
        lists[f"score_sum{depth}"] = base.score_sum(mdpr[:depth], bm25[:depth])
        if depth in (16, 64):
            lists[f"keyword{depth}"] = reciprocal_rank_fusion([b, d], k=60)[:8]
        if depth == 64:
            # Keep the original ranks of the second votes, including those beyond 16.
            lists["restricted64"] = [doc for doc in fused if doc in unions["union16"]][:8]
    return lists, unions


def changes(lists, short_union, mdpr, bm25, answers):
    """Count (topic, ID) pairs, separating membership changes from reordering."""
    old, new = set(lists["rrf16"]), set(lists["rrf64"])
    promoted, displaced = new - old, old - new
    entrants = promoted - short_union

    def ids(entries):
        return {doc for doc, _ in entries}

    gained = (ids(mdpr[:16]) & ids(bm25[16:64])) | (ids(bm25[:16]) & ids(mdpr[16:64]))
    positives = {doc for doc, v in answers.items() if v}
    return {
        "promoted": len(promoted),
        "displaced": len(displaced),
        "promoted_positive": len(promoted & positives),
        "displaced_positive": len(displaced & positives),
        "promoted_unjudged": len(promoted - answers.keys()),
        "entrants_outside_short_union": len(entrants),
        "positive_entrants": len(entrants & positives),
        "second_votes_short_union": len(gained),
        "second_votes_top8": len(gained & new),
        "second_votes_promoted": len(gained & promoted),
        "second_votes_promoted_positive": len(gained & promoted & positives),
    }


def replay(directory, labels, groups, duplicates):
    counts = defaultdict(Counter)
    sizes = {d: defaultdict(Counter) for d in DEPTHS}
    pairs = Counter()

    def rankings():
        for q, (mdpr, bm25, hybrid) in base.batches(directory, labels, counts):
            lists, unions = arms(mdpr, bm25, hybrid)
            for depth, hist in sizes.items():
                hist["mdpr"][min(depth, len(mdpr))] += 1
                hist["bm25"][min(depth, len(bm25))] += 1
                hist["union"][len(unions[f"union{depth}"])] += 1
            pairs.update(changes(lists, unions["union16"], mdpr, bm25, labels[q]))
            yield q, lists, unions

    report, blocks = base.evaluate(
        labels, groups, duplicates, counts, rankings(), MATCHED, (16, 64)
    )
    report["length_histograms"] = sizes
    report["membership"] = pairs
    base.check(
        pairs["promoted_unjudged"] == report["paired"]["unjudged_additions"]
        and pairs["promoted_positive"] - pairs["displaced_positive"]
        == report["arms"]["rrf64"]["positive"] - report["arms"]["rrf16"]["positive"],
        "Inconsistent promotions",
    )
    return report, blocks


def identity():
    source = base.identity()
    source["shared_runner_sha256"] = source.pop("runner_sha256")
    source["runner_sha256"] = base.digest(SCRIPT)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dev", type=Path, metavar="ROOT")
    group.add_argument("--holdout", type=Path, metavar="ROOT")
    args = parser.parse_args()
    source = identity()
    base.check(base.digest(base.MANIFEST) == base.PIN, "Changed manifest")
    manifest = json.loads(base.MANIFEST.read_text(encoding="utf-8"))
    pins = {"id": INDONESIAN} if args.dev else {code: manifest[code] for code in ("fi", "ja")}
    root = args.dev or args.holdout
    base.verify(root, pins)
    reports, panels = {}, []
    for code in pins:
        directory = root / code
        reports[code], blocks = replay(directory, *base.cohort(directory))
        panels.append(blocks)
    result = base.decision(reports, base.interval(panels), MATCHED)
    base.check(identity() == source, "Checkout changed")
    receipt = {
        **source,
        "inputs": pins,
        "split": "dev" if args.dev else "holdout",
        "k": 60,
        "matched": MATCHED,
        "languages": reports,
        **result,
    }
    print(json.dumps(receipt, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
