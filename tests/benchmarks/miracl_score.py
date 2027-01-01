"""Pair two Russian reranking receipts. Supply --plan to detect shared omissions."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

HEADS = ("98c49391e0e689aca86d11352760b2f4be01a54f", "66de321c323dd30af51729913d34ce789207af34")
SCREEN = "707a517f1c1b9c4291def7611530667a2c3fa0f2e89c8f577b3bcf098f401b73"
WEIGHTS = [1 / math.log2(i + 2) for i in range(8)]


class Invalid(ValueError):
    """The input violates a study invariant."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def partition(ids):
    raw = "195\n" + "\n".join(sorted(ids))
    return "dev" if int(hashlib.sha256(raw.encode()).hexdigest(), 16) % 100 < 40 else "holdout"


def index(report, revision, split):
    require(report["revision"] == revision and report["split"] == split, "head or split")
    require(re.fullmatch("[0-9a-f]{64}", report["assignment"]), "assignment")
    rows = {}
    for r in report["rows"]:
        k = r["id"]
        require(re.fullmatch("dev_query[0-9]+", k) and k not in rows, "query ID")
        require(isinstance(r["exposed"], bool), "exposure")
        for key in ("positive", "rank", "reverse", "native", "nfc"):
            if revision == HEADS[1] and key in ("native", "nfc") and key not in r:
                continue
            ids = r[key]
            require(isinstance(ids, list) and len(ids) == len(set(ids)), "invalid or repeated IDs")
            require(len(ids) <= 100 if key == "positive" else len(ids) <= 8, "depth or labels")
            require(
                all(re.fullmatch(f"candidate_{k}_000[0-9][0-9]", i) for i in ids), "candidate ID"
            )
        require(len(r["rank"]) == len(r["reverse"]), "tie control length")
        if len(r["rank"]) < 8:
            require(set(r["rank"]) == set(r["reverse"]), "tie control membership")
        rows[k] = r
    return rows


def group_counts(metadata):
    touched = [r for r in metadata if r[2]]
    return {
        "queries": len(metadata),
        "components": len({r[1] for r in metadata}),
        "exposed": len(touched),
        "exposed_components": len({r[1] for r in touched}),
        "positives": sum(len(r[3]) for r in metadata),
    }


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def align(old, new, split):
    a, b = index(old, HEADS[0], split), index(new, HEADS[1], split)
    require(
        old["assignment"] == new["assignment"] and a and a.keys() == b.keys(), "unpaired queries"
    )
    groups = defaultdict(list)
    metadata = []
    for k in sorted(a):
        x, y = a[k], b[k]
        require(x["component"] == y["component"] and x["exposed"] == y["exposed"], "membership")
        require(set(x["positive"]) == set(y["positive"]), "judgments")
        for key in ("native", "nfc"):
            require(key not in y or y[key] == x[key], "inconsistent control")
        groups[x["component"]].append(k)
        metadata.append((k, x["component"], x["exposed"], sorted(x["positive"])))
    for component, ids in groups.items():
        require(component == min(ids) and partition(ids) == split, "component assignment")
    counts = group_counts(metadata)
    yes = group_counts([r for r in metadata if r[3]])
    no = group_counts([r for r in metadata if not r[3]])
    mixed = yes["components"] + no["components"] - counts["components"]
    counts.update(digest=digest(metadata), eligible=yes, ineligible=no, mixed_components=mixed)
    return [(a[k], b[k]) for k in sorted(a)], counts


def metrics(order, positive):
    hits = [i for i, k in enumerate(order) if k in positive]
    return {
        "ndcg8": math.fsum(WEIGHTS[i] for i in hits) / math.fsum(WEIGHTS[: len(positive)]),
        "hit1": int(0 in hits),
        "hit8": int(bool(hits)),
        "recall8": len(hits) / len(positive),
        "mrr8": 1 / (1 + hits[0]) if hits else 0,
        "all8": int(len(hits) == len(positive)),
        "empty": int(not order),
    }


def interval(groups):
    # Draw intact components and weight their questions equally.
    sums = [(math.fsum(groups[k]), len(groups[k])) for k in sorted(groups)]
    n = len(sums)
    rng = random.Random(301)  # noqa: S311 - paired bootstrap
    draws = []
    for _ in range(10000):
        delta, count = zip(*(sums[rng.randrange(n)] for _ in range(n)), strict=True)
        draws.append(math.fsum(delta) / sum(count))
    draws.sort()
    return [draws[249], draws[9749]]


def rankings(x, y):
    return {
        "original": x["rank"],
        "candidate": y["rank"],
        "nfc": x["nfc"],
        "native": x["native"],
        "empty": [],
        "old_reverse": x["reverse"],
        "new_reverse": y["reverse"],
    }


def diagnostics(pairs):
    empty = defaultdict(int)
    passages = defaultdict(int)
    for x, y in pairs:
        for arm, order in rankings(x, y).items():
            empty[arm] += not order
            passages[arm] += len(order)
    return {
        "n": len(pairs),
        "empty_counts": dict(empty),
        "returned": dict(passages),
        "changed": sum(x["rank"] != y["rank"] for x, y in pairs),
        "reverse_changed": sum(x["reverse"] != y["reverse"] for x, y in pairs),
    }


def population(pairs, *, utility=False):
    measure = "utility8" if utility else "ndcg8"
    scores = defaultdict(list)
    changes = defaultdict(list)
    moves = {f"{d}_{m}": [] for d in ("lost", "gained") for m in ("hit1", "hit8")}
    for x, y in pairs:
        labels = set(x["positive"])
        for arm, order in rankings(x, y).items():
            if utility:
                row = {"utility8": metrics(order, labels)["ndcg8"] if labels else 0.0}
            else:
                row = metrics(order, labels)
            scores[arm].append(row)
        old, new = scores["original"][-1], scores["candidate"][-1]
        changes[x["component"]].append(new[measure] - old[measure])
        if utility:
            continue
        for key in ("hit1", "hit8"):
            if old[key] != new[key]:
                direction = "lost" if old[key] else "gained"
                moves[f"{direction}_{key}"].append(x["id"])
    means = {
        a: {k: math.fsum(r[k] for r in rows) / len(rows) for k in rows[0]}
        for a, rows in scores.items()
    }
    diff = [v for group in changes.values() for v in group]
    return {
        "means": means,
        **diagnostics(pairs),
        "components": len(changes),
        "delta": math.fsum(diff) / len(diff),
        "ci95": interval(changes),
        "reverse_delta": means["new_reverse"][measure] - means["old_reverse"][measure],
        "nfc_delta": means["candidate"][measure] - means["nfc"][measure],
        "wins": sum(v > 0 for v in diff),
        "ties": diff.count(0),
        "losses": sum(v < 0 for v in diff),
        **({} if utility else moves),
    }


def decide(split, panels, unchanged):
    failed = [] if unchanged else ["unexposed ranking"]
    gain = split == "holdout"
    for measure in ("conditional", "utility"):
        for name, margin, target in (("all", -0.005, 0.010), ("exposed", -0.020, 0.050)):
            p = panels[measure][name]
            if p["ci95"][0] <= margin:
                failed.append(f"{measure} {name} noninferiority")
            gain &= (
                p["delta"] >= target
                and p["ci95"][0] > 0
                and p["reverse_delta"] >= 0
                and p["nfc_delta"] >= 0
            )
    return {
        "passed": not failed,
        "failed": failed,
        "decision": "stop" if failed else "gain" if gain else "noninferior",
    }


def evaluate(pairs, split):
    panels = {"conditional": {}, "utility": {}}
    missing = {}
    for name, group in (("all", pairs), ("exposed", [(x, y) for x, y in pairs if x["exposed"]])):
        panels["conditional"][name] = population([(x, y) for x, y in group if x["positive"]])
        panels["utility"][name] = population(group, utility=True)
        missing[name] = diagnostics([(x, y) for x, y in group if not x["positive"]])
    changed = [
        x["id"]
        for x, y in pairs
        if not x["exposed"]
        and (x["rank"] != y["rank"] or x["reverse"] != y["reverse"] or x["native"] != y["rank"])
    ]
    native = [x["id"] for x, y in pairs if x["native"] != y["rank"]]
    return {
        **panels,
        **decide(split, panels, not changed),
        "no_positive": missing,
        "unexposed_changes": changed,
        "candidate_native_differences": native,
    }


def score(old, new, split, plan):
    # Pin both preflight splits, including the initial study's admission stop.
    require(digest(plan) == SCREEN, "unexpected screen")
    pairs, counts = align(old, new, split)
    require(
        plan["assignment"] == old["assignment"] and plan[split] == counts, "plan counts or digest"
    )
    out = {
        "heads": HEADS,
        "split": split,
        "assignment": old["assignment"],
        "screen": SCREEN,
        "counts": counts,
    }
    eligible = counts["eligible"]
    if eligible["components"] < 100 or eligible["exposed_components"] < 30:
        return {**out, "passed": False, "decision": "defer", "failed": ["component coverage"]}
    return {**out, **evaluate(pairs, split)}


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--holdout", action="store_true")
    parser.add_argument("reports", nargs=2, type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()

    def load(path):
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)

    old, new = map(load, args.reports)
    return score(old, new, "dev" if args.dev else "holdout", load(args.plan))


if __name__ == "__main__":
    try:
        print(json.dumps(main(), sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as error:
        reason = str(error) if isinstance(error, Invalid) else "invalid input"
        print(json.dumps({"passed": False, "failed": [reason], "decision": "stop"}))
        raise SystemExit(2) from None
