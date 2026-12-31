"""Screen Russian MIRACL lists with --plan DATA. The original screen exits 1.

For the conditional study, run --dev DATA from each clean checkout.
Reserve --holdout DATA until both development runs are reproduced.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import platform
import re
import sqlite3
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import sqlite_vec
from pydantic import ValidationError

from morgan_brain.composition import build_memory_module
from morgan_brain.logging_setup import configure_logging
from morgan_brain.memory.credentials import refuse_credentials
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import to_match_query
from morgan_brain.models import Memory, MemoryQuery

ORIGINAL = "98c49391e0e689aca86d11352760b2f4be01a54f"
CANDIDATE = "66de321c323dd30af51729913d34ce789207af34"
SCOPE = {"user_id": "miracl", "project": "russian"}
NOW = datetime(2026, 1, 1, tzinfo=UTC)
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
    native: tuple[str, ...] = ()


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
            yield text, (tuple(groups[0]), groups[1:] != [[t] for t in groups[0]])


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
        x.native, x.exposed = terms[x.text]
    exposed = {text for text, (_, changed) in terms.items() if changed}
    return {
        side: {
            "unmatched": sum(n for t, n in a.items() if not b[t]),
            "ambiguous": sum(n for t, n in a.items() if b[t] > 1),
            "exposed": sum(n for t, n in a.items() if t in exposed),
            "offset_from_280": sum(n for t, n in a.items() if t in exposed) - 280,
            "unmatched_exposed": sum(n for t, n in a.items() if not b[t] and t in exposed),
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
    report = {
        "files": HASHES,
        "queries": len(queries),
        "missing_positive": zeros,
        "positive_labels": positives,
        "negative_labels": len(owners) - positives,
        "coverage": coverage_report,
        **groups,
        **plan(queries),
    }
    return report, queries, pools(files["corpus"], queries, owners)


def conditional(report):
    """Require the entire canonical screen.json from d029899, including both split digests."""
    require(
        sha(json.dumps(report, sort_keys=True, separators=(",", ":")))
        == "707a517f1c1b9c4291def7611530667a2c3fa0f2e89c8f577b3bcf098f401b73",
        "Screen changed",
    )
    for split in ("dev", "holdout"):
        eligible = report[split]["eligible"]
        require(
            eligible["components"] >= 100 and eligible["exposed_components"] >= 30,
            "Insufficient conditional coverage",
        )


def lookup(conn, expression, *, reverse=False):
    if not expression:
        return []
    sql = "SELECT memory_id FROM fts_memories WHERE fts_memories MATCH ? ORDER BY rank"
    if reverse:
        sql += ",rowid DESC"
    return [row[0] for row in conn.execute(sql + " LIMIT 8", (expression,))]


async def rank(x, passages, *, controls):
    with closing(open_db(":memory:")) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: NOW))
        for p in sorted(passages, key=lambda p: sha("195\n" + p)):
            event = Memory(
                **SCOPE, id=p, created_at=NOW, source="tool_observed", content=passages[p][1]
            )
            require(await gate.store(event) == p, "Stored identity mismatch")

        async def recall(text):
            result = await gate.recall(MemoryQuery(**SCOPE, text=text, top_k=8, keyword_only=True))
            found = []
            for m in result.memories:
                require(
                    m.id in passages and m.content == passages[m.id][1], "Wrong identity or content"
                )
                require(
                    m.project == SCOPE["project"]
                    and m.user_id == SCOPE["user_id"]
                    and m.scope == "private"
                    and m.source == "tool_observed"
                    and m.created_at == m.recorded_at == NOW,
                    "Wrong scope or provenance",
                )
                found.append(m.id)
            require(found == lookup(conn, to_match_query(text)), "Direct ranking mismatch")
            return found

        lists = {
            "rank": await recall(x.text),
            "reverse": lookup(conn, to_match_query(x.text), reverse=True),
        }
        if controls:
            lists["nfc"] = await recall(unicodedata.normalize("NFC", x.text))
            expression = " OR ".join('"' + t.replace('"', '""') + '"' for t in x.native)
            lists["native"] = lookup(conn, expression)
        return lists


async def ranked(head, split, queries, batches):
    records = []
    for q, passages in batches:
        x = queries[q]
        if x.split == split:
            lists = await rank(x, passages, controls=head == ORIGINAL)
            records.append(
                {
                    "id": q,
                    "component": x.component,
                    "exposed": x.exposed,
                    "positive": sorted(x.positive),
                    **lists,
                }
            )
    return sorted(records, key=lambda r: r["id"])


def revision():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    root = Path.cwd()
    head = git("rev-parse", "HEAD")
    require(head in (ORIGINAL, CANDIDATE), "Unexpected revision")
    require(
        root == Path(git("rev-parse", "--show-toplevel")) and not git("status", "--porcelain"),
        "Use a clean checkout",
    )
    require(Path(os.environ.get("PYTHONPATH", "").split(os.pathsep)[0]) == root, "Check PYTHONPATH")
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "morgan_brain" and getattr(module, "__file__", None):
            require(
                Path(module.__file__).resolve().is_relative_to(root / "morgan_brain"),
                "Unexpected Morgan import",
            )
    versions = (
        platform.system(),
        platform.python_version(),
        sqlite3.sqlite_version,
        unicodedata.unidata_version,
        sqlite_vec.__version__,
    )
    require(versions == ("Windows", "3.12.10", "3.49.1", "15.0.0", "0.1.9"), "Unexpected platform")
    require(os.environ.get("PYTHONHASHSEED") == "0", "Require hash seed zero")
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    for mode in ("plan", "dev", "holdout"):
        flags.add_argument("--" + mode, action="store_const", const=mode, dest="mode")
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    configure_logging(logging.CRITICAL)
    report, queries, batches = preflight(args.data)
    if args.mode == "plan":
        print(json.dumps(report, separators=(",", ":")))
        raise SystemExit(0 if report["passed"] else 1)
    conditional(report)
    head = revision()
    try:
        records = asyncio.run(ranked(head, args.mode, queries, batches))
    except ValidationError:
        # Pydantic errors can include the rejected passage.
        raise ValueError("Invalid ranking input or result") from None
    require(head == revision(), "Checkout changed during run")
    require(len(records) == report[args.mode]["queries"], "Incomplete split")
    output = {
        "revision": head,
        "split": args.mode,
        "assignment": report["assignment"],
        "rows": records,
    }
    print(json.dumps(output, separators=(",", ":")))


if __name__ == "__main__":
    main()
