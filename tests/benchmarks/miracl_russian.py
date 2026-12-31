"""Check frozen Russian MIRACL lists with --plan DATA before any ranking.

Emit only aggregate counts and split fingerprints. Exit nonzero on admission failure.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from morgan_brain.memory.credentials import refuse_credentials

HASHES = {
    "ru-corpus.parquet": "80c59e8dddbb8614bbb52ec9fe948de57bf762a6e9520970bb66b5d0d8581b1e",
    "ru-qrels.parquet": "3644cc0f2565777ed94ce9d044d3fd94cca065ffccc46437b8b45c21c187a408",
    "ru-queries.parquet": "b2db8886d0f40671c9e72aac59e2e72c14069c1b83be378dc9c18b8e12bbd647",
    "ru-top_ranked.parquet": "a6aa5c63c9ee9c20c8183272f0322308e135161b2046c32792c24a4dd642610e",
    "ru.tsv": "91a7c3b6d21f79a12b5330f0a62811962f9370a0bf539cba8b3fecaa095f0616",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def admission(text):
    require(text and text.strip(), "Empty input")
    refuse_credentials(text)
    return text


@dataclass
class Query:
    text: str
    candidates: set[str] = field(default_factory=set)
    positive: set[str] = field(default_factory=set)
    component: str = ""
    split: str = ""
    exposed: bool = False


def dataset(directory):
    for file, expected in HASHES.items():
        with (directory / file).open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == expected, f"Bad {file} hash"
            )

    import pyarrow as pa
    import pyarrow.parquet as pq

    require(pa.__version__ == "24.0.0", "Require PyArrow 24.0.0")
    s = pa.string()
    files = {}
    for name, columns, n in (
        ("queries", [("_id", s), ("text", s)], 1247),
        ("qrels", [("query-id", s), ("corpus-id", s), ("score", pa.int64())], 124700),
        ("top_ranked", [("query-id", s), ("corpus-ids", pa.list_(s))], 1247),
        ("corpus", [("_id", s), ("text", s), ("title", s)], 124700),
    ):
        f = pq.ParquetFile(directory / f"ru-{name}.parquet")
        require(f.schema_arrow.equals(pa.schema(columns)), f"Bad {name} schema")
        require(f.metadata.num_rows == n, f"Bad {name} count")
        files[name] = f
    return files


def rows(file):
    for b in file.iter_batches(batch_size=1000, use_threads=False):
        yield from zip(*(column.to_pylist() for column in b.columns), strict=True)


def metadata(files):
    queries = {}
    for q, text in rows(files["queries"]):
        require(q and q not in queries, "Bad query ID")
        queries[q] = Query(admission(text))
    owners = {}
    for q, p, label in rows(files["qrels"]):
        require(q in queries and p and p not in owners and label in (0, 1), "Bad judgment")
        owners[p] = q
        queries[q].candidates.add(p)
        if label:
            queries[q].positive.add(p)
    seen = set()
    for q, ids in rows(files["top_ranked"]):
        require(q in queries and q not in seen and ids and len(ids) == 100, "Bad pool")
        require(len(set(ids)) == 100 and set(ids) == queries[q].candidates, "Pool mismatch")
        seen.add(q)
    require(seen == queries.keys(), "Missing pool")
    return queries, owners


def pools(corpus, queries, owners):
    """Each 100-row batch of this release contains one complete local pool."""
    seen = set()
    for batch in corpus.iter_batches(batch_size=100, use_threads=False):
        ids, bodies, titles = (column.to_pylist() for column in batch.columns)
        q = owners.get(ids[0])
        require(
            q in queries and q not in seen and set(ids) == queries[q].candidates, "Bad corpus IDs"
        )
        seen.add(q)
        passages = {}
        for p, body, title in zip(ids, bodies, titles, strict=True):
            require(body and body.strip() and title is not None, "Missing passage")
            passages[p] = (body, admission(title + "\n" + body if title else body))
        yield q, passages
    require(seen == queries.keys(), "Missing passages")


def vocabulary(texts):
    """Recover native term order for entire questions and each original quoted operand."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute(
            "CREATE VIRTUAL TABLE source USING fts5(t,tokenize='unicode61 remove_diacritics 2')"
        )
        conn.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(source,instance)")
        for text in sorted(texts):
            pieces = [text, *re.findall(r"\w+", text)]
            groups = [[] for _ in pieces]
            conn.execute("DELETE FROM source")
            conn.executemany("INSERT INTO source(rowid,t) VALUES (?,?)", enumerate(pieces, 1))
            for doc, token in conn.execute("SELECT doc,term FROM vocab ORDER BY doc,offset"):
                groups[doc - 1].append(token)
            yield text, groups[1:] != [[t] for t in groups[0]]


def coverage(path, queries):
    topics = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        q, sep, text = line.partition("\t")
        require(sep and q and q not in topics, "Bad original topic")
        topics[q] = admission(text)
    require(len(topics) == 1252, "Topic count")
    original = Counter(topics.values())
    pool = Counter(x.text for x in queries.values())
    terms = dict(vocabulary(original.keys() | pool.keys()))
    for x in queries.values():
        x.exposed = terms[x.text]
    return {
        side: {
            "unmatched": sum(n for t, n in a.items() if not b[t]),
            "ambiguous": sum(n for t, n in a.items() if b[t] > 1),
            "exposed": sum(n for t, n in a.items() if terms[t]),
            "offset_from_280": sum(n for t, n in a.items() if terms[t]) - 280,
            "unmatched_exposed": sum(n for t, n in a.items() if not b[t] and terms[t]),
        }
        for side, a, b in (("original", original, pool), ("pool", pool, original))
    }


def assign(queries, batches):
    """Connect equal questions and every occurrence of globally positive bodies."""
    links = defaultdict(set)
    questions = defaultdict(set)
    bodies = defaultdict(set)
    positive = set()
    duplicates = conflicts = body_duplicates = body_conflicts = 0
    for q, passages in batches:
        x = queries[q]
        questions[canonical(x.text)].add(q)
        labels = defaultdict(set)
        body_labels = defaultdict(set)
        for p, (body, projection) in passages.items():
            key = sha(canonical(body))
            bodies[key].add(q)
            labels[projection].add(p in x.positive)
            body_labels[key].add(p in x.positive)
            if p in x.positive:
                positive.add(key)
        duplicates += len(passages) - len(labels)
        conflicts += sum(len(v) > 1 for v in labels.values())
        body_duplicates += len(passages) - len(body_labels)
        body_conflicts += sum(len(v) > 1 for v in body_labels.values())
    for group in [*questions.values(), *(bodies[b] for b in positive)]:
        first = min(group)
        links[first].update(group)
        for q in group:
            links[q].add(first)
    for q in sorted(queries):
        if queries[q].component:
            continue
        component = set()
        pending = {q}
        while pending:
            current = pending.pop()
            component.add(current)
            pending.update(links[current] - component)
        bucket = int(sha("195\n" + "\n".join(sorted(component))), 16) % 100
        for member in component:
            queries[member].component = q
            queries[member].split = "dev" if bucket < 40 else "holdout"
    return {
        "duplicate_projections_within_query": duplicates,
        "conflicting_projections_within_query": conflicts,
        "duplicate_canonical_bodies_within_query": body_duplicates,
        "conflicting_canonical_bodies_within_query": body_conflicts,
        "positive_shared_bodies": sum(len(bodies[b]) > 1 for b in positive),
        "negative_only_shared_bodies": sum(
            len(g) > 1 and b not in positive for b, g in bodies.items()
        ),
        "negative_only_cross_split_bodies": sum(
            len(g) > 1 and b not in positive and len({queries[q].split for q in g}) > 1
            for b, g in bodies.items()
        ),
    }


def counts(panel):
    return {
        "queries": len(panel),
        "components": len({c for _, c, _, _ in panel}),
        "exposed": sum(e for _, _, e, _ in panel),
        "exposed_components": len({c for _, c, e, _ in panel if e}),
        "positives": sum(len(p) for _, _, _, p in panel),
    }


def plan(queries):
    ordered = sorted(queries.items())
    result = {
        "assignment": sha(
            "\n".join(f"{q}\t{x.component}\t{x.split}\t{int(x.exposed)}" for q, x in ordered)
        )
    }
    failed = []
    for split in ("dev", "holdout"):
        panel = [
            (q, x.component, x.exposed, sorted(x.positive)) for q, x in ordered if x.split == split
        ]
        overall = counts(panel)
        eligible = counts([r for r in panel if r[3]])
        ineligible = counts([r for r in panel if not r[3]])
        if ineligible["queries"]:
            failed.append(f"{split}: missing positives")
        if overall["components"] < 100 or overall["exposed_components"] < 30:
            failed.append(f"{split}: insufficient component coverage")
        result[split] = {
            **overall,
            "eligible": eligible,
            "ineligible": ineligible,
            "mixed_components": eligible["components"]
            + ineligible["components"]
            - overall["components"],
            "digest": sha(json.dumps(panel, ensure_ascii=False, separators=(",", ":"))),
        }
    return {**result, "failed": failed, "passed": not failed}


def preflight(directory):
    files = dataset(directory)
    queries, owners = metadata(files)
    coverage_report = coverage(directory / "ru.tsv", queries)
    groups = assign(queries, pools(files["corpus"], queries, owners))
    zeros = sum(not x.positive for x in queries.values())
    positives = sum(len(x.positive) for x in queries.values())
    return {
        "files": HASHES,
        "queries": len(queries),
        "missing_positive": zeros,
        "positive_labels": positives,
        "negative_labels": len(owners) - positives,
        "coverage": coverage_report,
        **groups,
        **plan(queries),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path, metavar="DATA")
    result = preflight(parser.parse_args().plan)
    print(json.dumps(result, separators=(",", ":")))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
