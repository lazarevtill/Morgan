"""Compare parent-first sentence packing to all 14 arms in the rationale-budget study."""

import argparse
import asyncio
import hashlib
import io
import json
import os
import platform
import random
import sqlite3
import subprocess
import tarfile
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import structlog

from examples.scifact_recall import NOW, SAFE_EXCLUSION, query_words
from morgan_brain.composition import build_memory_module
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import to_match_query
from morgan_brain.models import Memory, MemoryQuery, MemorySource, OriginKind

ARCHIVE = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
DEV_IDS = "9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde"
M_DEV = "2387bf94c83d8c2be6805855fc1b767603313c618fca62918a0b7acee557483f"
SCOPE = {"user_id": "benchmark", "project": "scifact"}
BUDGET = 2048
PARENTS = ("native_fts", "distinct_fts", "morgan")
CONTROLS = ["empty", "global"] + [
    f"{parent}_{policy}" for parent in PARENTS for policy in ("whole", "lead", "matching", "fusion")
]
ARMS = CONTROLS + [f"{parent}_parent_first" for parent in PARENTS]
CANDIDATE = ARMS.index("morgan_parent_first")
COLUMNS = [
    "complete",
    "rationalized_docs",
    "retrieved_docs",
    "first_doc_rank",
    "first_item_rank",
    "sentences",
    "bytes",
    "oversize_skips",
    "cap_skips",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def components(claims):
    """Union by earliest row so a component touching dev always has a dev representative."""
    parent = list(range(len(claims)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, claim in enumerate(claims):
        text = " ".join(unicodedata.normalize("NFKC", claim["claim"]).casefold().split())
        docs = set(map(str, claim["cited_doc_ids"])) | claim["evidence"].keys()
        for key in [("text", text), *(("doc", d) for d in docs)]:
            a, b = root(i), root(seen.setdefault(key, i))
            parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(claims))]


def select(dev, train, bodies):
    claims = dev + train
    groups = components(claims)
    start = len(dev) if train else 0
    kept, excluded = [], {}
    for i in range(start, len(claims)):
        claim = claims[i]
        reasons = []
        if groups[i] < start:
            reasons.append("dev_component")
        if SAFE_EXCLUSION.search(claim["claim"]):
            reasons.append("screened_text")
        if not claim["evidence"].keys() <= bodies.keys():
            reasons.append("screened_document")
        if reasons:
            excluded[claim["id"]] = reasons
        else:
            kept.append((claim, groups[i]))
    return kept, excluded


def inputs(path, holdout):
    with path.open("rb") as source:
        raw = source.read(15_000_001)
    if len(raw) > 15_000_000 or digest(raw) != ARCHIVE:
        raise ValueError("Expected pinned SciFact release")
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:

        def read(name):
            member = archive.getmember(f"data/{name}.jsonl")
            assert member.isfile() and 0 < member.size <= 32 * 1024**2
            with archive.extractfile(member) as stream:
                data = stream.read(member.size)
            assert len(data) == member.size
            hashes[name] = digest(data)
            return [json.loads(line) for line in data.splitlines()]

        corpus = read("corpus")
        dev = read("claims_dev")
        train = read("claims_train") if holdout else []
    assert len(corpus) == 5183 and len(dev) == 300 and len(train) == (809 if holdout else 0)
    texts, bodies = {}, {}
    for doc in corpus:
        d = str(doc["doc_id"])
        text = doc["title"] + "\n" + "\n".join(doc["abstract"])
        if not SAFE_EXCLUSION.search(text):
            texts[d], bodies[d] = text, doc["abstract"]
    assert len(texts) == 4401
    original, _ = select(dev, [], bodies)
    ids = [c["id"] for c, _ in original if c["evidence"]]
    assert len(ids) == 158 and digest(json.dumps(ids).encode()) == DEV_IDS
    cohort, excluded = select(dev, train, bodies)
    return (
        texts,
        bodies,
        cohort,
        {
            "jsonl_sha256": hashes,
            "dev_ids_sha256": DEV_IDS,
            "excluded_documents": [
                str(x["doc_id"]) for x in corpus if str(x["doc_id"]) not in texts
            ],
            "excluded_claims": excluded,
        },
    )


async def index(db, conn, texts, bodies):
    db.executescript("""
        CREATE VIRTUAL TABLE docs USING fts5(d UNINDEXED, body,
            tokenize='unicode61 remove_diacritics 2');
        CREATE VIRTUAL TABLE sentences USING fts5(d UNINDEXED, sid UNINDEXED, body,
            tokenize='unicode61 remove_diacritics 2');
    """)
    db.executemany("INSERT INTO docs VALUES (?,?)", texts.items())
    db.executemany(
        "INSERT INTO sentences VALUES (?,?,?)",
        ((d, i, text) for d, body in bodies.items() for i, text in enumerate(body)),
    )
    db.commit()
    gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16, clock=lambda: NOW))
    for d, text in texts.items():
        await gate.store(
            Memory(
                **SCOPE,
                id=d,
                content=text,
                created_at=NOW,
                source=MemorySource.TOOL_OBSERVED,
                origin_kind=OriginKind.IMPORT,
                author_id="public:scifact",
            )
        )
    return gate


async def rankings(db, gate, query, texts):
    def parents(match):
        return (
            [
                r[0]
                for r in db.execute(
                    "SELECT d FROM docs WHERE docs MATCH ? ORDER BY rank,d LIMIT 20", (match,)
                )
            ]
            if match
            else []
        )

    distinct = " OR ".join(f'"{word}"' for word in query_words(query))
    sentences = (
        db.execute(
            "SELECT d,sid FROM sentences WHERE sentences MATCH ? ORDER BY rank,d,sid", (distinct,)
        ).fetchall()
        if distinct
        else []
    )
    answer = await gate.recall(
        MemoryQuery(**SCOPE, text=query, keyword_only=True, effective_at=NOW, top_k=20)
    )
    for m in answer.memories:
        assert m.user_id == SCOPE["user_id"] and m.project == SCOPE["project"]
        assert m.source == MemorySource.TOOL_OBSERVED and m.author_id == "public:scifact"
        assert m.origin_kind == OriginKind.IMPORT and m.content == texts[m.id]
    return sentences, (
        parents(to_match_query(query)),
        parents(distinct),
        [m.id for m in answer.memories],
    )


def orders(sentences, parents, bodies):
    yield []
    yield sentences
    parent_first = []
    for docs in parents:
        rank = {d: i for i, d in enumerate(docs, 1)}
        assert len(rank) == len(docs) <= 20
        yield [(d, None) for d in docs]
        yield [(d, i) for d in docs for i in range(len(bodies[d]))]
        # Assign global ordinals before restricting to the parent shortlist.
        matched = [
            (-(Fraction(1, 60 + rank[d]) + Fraction(1, 60 + s)), s, rank[d], (d, i))
            for s, (d, i) in enumerate(sentences, 1)
            if d in rank
        ]
        yield [r[-1] for r in matched]
        yield [r[-1] for r in sorted(matched)]
        # Stable sort preserves the unique global sentence ordinal within each parent.
        parent_first.append([r[-1] for r in sorted(matched, key=lambda r: r[2])])
    yield from parent_first


def pack(order, bodies, encoded):
    chosen, counts = [], Counter()
    size, oversize, capped = 2, 0, 0
    for d, i in order:
        if i is not None and counts[d] == 3:
            capped += 1
            continue
        group = [(d, j) for j in range(len(bodies[d]))] if i is None else [(d, i)]
        if not group:
            continue
        width = sum(len(encoded[key]) + 1 for key in group) - int(not chosen)
        if size + width > BUDGET:
            oversize += 1
            continue
        size += width
        chosen.extend(group)
        counts[d] += len(group)
    package = b"[" + b",".join(encoded[key] for key in chosen) + b"]"
    assert len(package) == size <= BUDGET and len(set(chosen)) == len(chosen)
    assert json.loads(package) == [[d, i, bodies[d][i]] for d, i in chosen]
    return chosen, package, oversize, capped


def outcome(gold, chosen, package, oversize, capped):
    hits = defaultdict(set)
    for d, i in chosen:
        hits[d].add(i)
    complete = sum(
        any(set(r["sentences"]) <= hits[d] for r in options)
        for d, options in gold.items()
        if d in hits
    )
    first = next((i for i, d in enumerate(hits, 1) if d in gold), 0)
    item = next((i for i, (d, _) in enumerate(chosen, 1) if d in gold), 0)
    return [
        int(bool(gold) and complete == len(gold)),
        complete,
        len(gold.keys() & hits.keys()),
        first,
        item,
        len(chosen),
        len(package),
        oversize,
        capped,
    ]


async def evaluate(db, gate, texts, bodies, cohort):
    encoded = {
        (d, i): compact([d, i, text]) for d, body in bodies.items() for i, text in enumerate(body)
    }
    rows = []
    manifests = [hashlib.sha256() for _ in ARMS]
    for claim, group in cohort:
        sentences, parents = await rankings(db, gate, claim["claim"], texts)
        gold = claim["evidence"]
        labels, multi = set(), False
        for d, options in gold.items():
            assert options
            for r in options:
                labels.add(r["label"])
                ids = r["sentences"]
                assert ids and all(0 <= i < len(bodies[d]) for i in ids)
                multi |= len(ids) > 1
        results = []
        for manifest, order in zip(manifests, orders(sentences, parents, bodies), strict=True):
            packed = pack(order, bodies, encoded)
            manifest.update(packed[1])
            results.append(outcome(gold, *packed))
        rows.append(
            {
                "id": claim["id"],
                "component": group,
                "documents": len(gold),
                "labels": sorted(labels),
                "multi_sentence": multi,
                "arms": results,
            }
        )
    return rows, [h.hexdigest() for h in manifests]


def check_controls(rows, hashes):
    """Match both M development receipts, including every unannotated request."""
    n = len(CONTROLS)
    original = [{**r, "arms": r["arms"][:n]} for r in rows]
    data = [CONTROLS, COLUMNS, original, hashes[:n]]
    assert digest(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()) == M_DEV


def summary(rows):
    if not rows:
        return {"count": 0}
    docs = sum(r["documents"] for r in rows)
    stats = {}
    for arm, values in zip(ARMS, zip(*(r["arms"] for r in rows), strict=True), strict=True):
        complete, covered, sources, first, item, spans, sizes, oversize, capped = zip(
            *values, strict=True
        )
        stats[arm] = {
            "nonempty": sum(bool(n) for n in spans),
            "sentences": sum(spans),
            "bytes": sum(sizes),
            "oversize_skips": sum(oversize),
            "cap_skips": sum(capped),
        }
        if docs:
            changes = [r["arms"][CANDIDATE][0] - v for r, v in zip(rows, complete, strict=True)]
            stats[arm].update(
                complete=sum(complete) / len(rows),
                morgan_parent_first_wins_ties_losses=[changes.count(x) for x in (1, 0, -1)],
                per_document=sum(covered) / docs,
                source_recall=mean(s / r["documents"] for s, r in zip(sources, rows, strict=True)),
                source_mrr=mean(1 / n if n else 0 for n in first),
                item_mrr=mean(1 / n if n else 0 for n in item),
            )
    return {"count": len(rows), "documents": docs, "arms": stats}


def comparison(rows):
    controls = range(len(CONTROLS))
    raw = range(len(CONTROLS), CANDIDATE)
    counts = defaultdict(lambda: [0] * (len(ARMS) + 1))
    recalls = [Fraction() for _ in ARMS]
    for row in rows:
        block = counts[row["component"]]
        block[-1] += 1
        for i, outcome in enumerate(row["arms"]):
            block[i] += outcome[0]
            recalls[i] += Fraction(outcome[2], row["documents"])

    def gain(totals, rivals):
        return Fraction(totals[CANDIDATE] - max(totals[i] for i in rivals), totals[-1])

    population = list(counts.values())
    rng = random.Random(301)  # noqa: S311 - frozen bootstrap seed
    samples = [[], []]
    for _ in range(10_000):
        draws = rng.choices(population, k=len(population))
        totals = [sum(col) for col in zip(*draws, strict=True)]
        samples[0].append(gain(totals, controls))
        samples[1].append(gain(totals, raw))

    def judge(rivals, distribution):
        distribution.sort()
        low, high = distribution[249], distribution[9749]
        delta = gain([sum(col) for col in zip(*population, strict=True)], rivals)
        recall = (recalls[CANDIDATE] - max(recalls[i] for i in rivals)) / len(rows)
        return {
            "passed": delta >= Fraction(5, 100) and low > 0 and recall >= Fraction(-2, 100),
            "complete_delta": float(delta),
            "ci95": [float(low), float(high)],
            "source_recall_delta": float(recall),
        }

    return {
        "components": len(population),
        "policy": judge(controls, samples[0]),
        "specific": judge(raw, samples[1]),
    }


async def measure(path, holdout):
    texts, bodies, cohort, meta = inputs(path, holdout)
    with closing(sqlite3.connect(":memory:")) as db, closing(open_db(":memory:")) as conn:
        start = perf_counter()
        gate = await index(db, conn, texts, bodies)
        ready = perf_counter()
        rows, hashes = await evaluate(db, gate, texts, bodies, cohort)
        end = perf_counter()
    if not holdout:
        check_controls(rows, hashes)
    annotated = [r for r in rows if r["documents"]]
    return {
        **meta,
        "archive_sha256": ARCHIVE,
        "m_dev_sha256": M_DEV,
        "documents": len(texts),
        "stage": "holdout" if holdout else "dev",
        "seed": 301,
        "budget": BUDGET,
        "index_seconds": ready - start,
        "evaluation_seconds": end - ready,
        "arm_order": ARMS,
        "outcome_columns": COLUMNS,
        "package_sha256": hashes,
        "rows": rows,
        "annotated": summary(annotated),
        "unannotated": summary([r for r in rows if not r["documents"]]),
        "multi_document": summary([r for r in annotated if r["documents"] > 1]),
        "multi_sentence": summary([r for r in annotated if r["multi_sentence"]]),
        "support": summary([r for r in annotated if "SUPPORT" in r["labels"]]),
        "contradict": summary([r for r in annotated if "CONTRADICT" in r["labels"]]),
        **comparison(annotated),
    }


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--dev", action="store_true")
    stage.add_argument("--holdout", type=Path, metavar="PASSED_DEV_JSON")
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    assert Path(open_db.__code__.co_filename).resolve().is_relative_to(root)

    def revision():
        targets = [
            "morgan_brain",
            "examples/scifact_recall.py",
            "tests/benchmarks/rationale_budget.py",
        ]
        assert not subprocess.check_output(
            ["git", "status", "--porcelain", "--", *targets], cwd=root
        ), "Run from a clean source checkout"
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()

    head = revision()
    script = digest(Path(__file__).read_bytes())
    assert os.environ.get("PYTHONHASHSEED") == "0" and len(os.sched_getaffinity(0)) == 1
    if args.holdout:
        prior = json.loads(args.holdout.read_bytes())
        assert prior["stage"] == "dev" and prior["policy"]["passed"]
        assert prior["archive_sha256"] == ARCHIVE and prior["runner_sha256"] == script
        assert prior["revision"] == head
        assert prior["m_dev_sha256"] == M_DEV and prior["outcome_columns"] == COLUMNS
        check_controls(prior["rows"], prior["package_sha256"])
        annotated = [r for r in prior["rows"] if r["documents"]]
        assert digest(json.dumps([r["id"] for r in annotated]).encode()) == DEV_IDS
        assert prior["arm_order"] == ARMS and prior["policy"] == comparison(annotated)["policy"]
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    result = asyncio.run(measure(args.archive, bool(args.holdout)))
    assert revision() == head
    print(
        json.dumps(
            {
                **result,
                "revision": head,
                "runner_sha256": script,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "sqlite": sqlite3.sqlite_version,
                "sqlite_vec": version("sqlite-vec"),
                "cpu": sorted(os.sched_getaffinity(0)),
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
