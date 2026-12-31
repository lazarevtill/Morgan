"""Report aggregate positive availability in archived Russian MIRACL runs."""

import argparse
import gzip
import hashlib
import json
import math
from itertools import batched, combinations
from pathlib import Path

from tests.benchmarks.miracl_russian import HASHES, admission, require, rows, vocabulary

RUNS = ("bm25", "mdpr", "hybrid")
PINS = {
    "ru.tsv": HASHES["ru.tsv"],
    "ru-queries.parquet": HASHES["ru-queries.parquet"],
    "official.tsv": "f877b43c7f53b76aab25e406e5a607ef1c5adba4ffaa11e1b252a4326735a19b",
    "bm25.gz": "fbc55cd520cd8cae834498aee8ba5a7b20aa445c168ea0a4fac0822c8c8db3c6",
    "mdpr.gz": "6d985d4bb7248f2d104b3bb0dd5f12b3d4e4021d4fa5d5075f4e18792dae9bf8",
    "hybrid.gz": "710bd6f5294812ee48aaefee27aff40a9407f2c703c0936bfc905128dbee6094",
}


def groups(original, pool):
    topics = {}
    for line in original:
        q, text = line.rstrip("\r\n").split("\t")
        require(q and q not in topics, "Invalid original topic")
        topics[q] = admission(text)
    require(len(set(topics.values())) == len(topics), "Ambiguous original topics")
    by_text = {text: q for q, text in topics.items()}
    shared, seen = set(), set()
    for local, text in pool:
        require(local and local not in seen, "Invalid local topic")
        require(text in by_text and by_text[text] not in shared, "Ambiguous or unmatched topic")
        seen.add(local)
        shared.add(by_text[text])
    exposed = {by_text[text] for text, (_, changed) in vocabulary(by_text) if changed}
    result = {}
    for name, ids in (("all", set(topics)), ("shared", shared), ("extra", topics.keys() - shared)):
        result[name] = ids
        result[name + "_exposed"] = ids & exposed
        result[name + "_unexposed"] = ids - exposed
    return result


def judgments(lines, ids):
    labels = {q: {} for q in ids}
    duplicates = 0
    for line in lines:
        q, _, doc, label = line.split()
        require(q in labels and label in {"0", "1"}, "Invalid judgment")
        duplicates += doc in labels[q]
        require(labels[q].setdefault(doc, int(label)) == int(label), "Conflicting judgments")
    return labels, duplicates


def availability(path, labels):
    """Bound working memory even when run rows interleave many query IDs."""
    result = {}
    for cohort in batched(sorted(labels), 250):
        scores = {q: {} for q in cohort}
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                q, _, doc, _, value, _ = line.split()
                require(q in labels, "Unknown run topic")
                if q in scores:
                    require(doc not in scores[q], "Duplicate ranked passage")
                    score = float(value)
                    require(math.isfinite(score), "Invalid score")
                    scores[q][doc] = score
        for q, ranked in scores.items():
            # Stable sorting preserves insertion order at the truncation boundary.
            top = sorted(ranked, key=ranked.__getitem__, reverse=True)[:100]
            judged = labels[q].keys() & top
            result[q] = (len(top), len(judged), sum(labels[q][doc] for doc in judged))
    return result


def summary(ids, labels, runs):
    positive = {q: sum(labels[q].values()) for q in ids}
    eligible = {q for q in ids if positive[q]}
    totals, found = {}, {}
    for name, run in runs.items():
        found[name] = {q for q in ids if run[q][2]}
        fractions = [run[q][2] / positive[q] for q in eligible]
        counts = [run[q][0] for q in ids]
        judged = sum(run[q][1] for q in ids)
        hits = sum(run[q][2] for q in ids)
        totals[name] = {
            "any_positive": len(found[name]),
            "macro_fraction": math.fsum(fractions) / len(fractions) if fractions else None,
            "missing": counts.count(0),
            "short_nonempty": sum(0 < size < 100 for size in counts),
            "judged": judged,
            "positive": hits,
            "explicit_zero": judged - hits,
            "unjudged": sum(counts) - judged,
        }
    return {
        "queries": len(ids),
        "no_qrels": sum(not labels[q] for q in ids),
        "no_positive": len(ids) - len(eligible),
        "known_positives": sum(positive.values()),
        "runs": totals,
        "paired": {
            f"{a}_vs_{b}": {a: len(found[a] - found[b]), b: len(found[b] - found[a])}
            for a, b in combinations(runs, 2)
        },
    }


def report(directory):
    for name, expected in PINS.items():
        with (directory / name).open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == expected, f"Bad {name} hash"
            )

    import pyarrow as pa
    import pyarrow.parquet as pq

    require(pa.__version__ == "24.0.0", "Require PyArrow 24.0.0")
    schema = pa.schema([("_id", pa.string()), ("text", pa.string())])
    with pq.ParquetFile(directory / "ru-queries.parquet") as pool:
        require(pool.schema_arrow.equals(schema), "Bad query schema")
        with (directory / "ru.tsv").open(encoding="utf-8") as original:
            panels = groups(original, rows(pool))
    ids = panels["all"]
    require(len(ids) == 1252 and len(panels["shared"]) == 1247, "Topic count")
    with (directory / "official.tsv").open(encoding="utf-8") as stream:
        labels, duplicates = judgments(stream, ids)
    require(sum(map(len, labels.values())) + duplicates == 13100, "Judgment count")
    runs = {name: availability(directory / f"{name}.gz", labels) for name in RUNS}
    return {
        "sha256": PINS,
        "duplicate_judgments": duplicates,
        "duplicate_ranked_ids": 0,  # A duplicate rejects the entire run.
        "panels": {name: summary(group, labels, runs) for name, group in panels.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(report(parser.parse_args().data), sort_keys=True, allow_nan=False))
