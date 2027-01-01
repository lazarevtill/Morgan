"""Offline Han lookup comparisons. Return ranked input positions, never passage text."""

import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing

from morgan_brain.memory.store.fts import to_match_query
from morgan_brain.team_handbook import Chunk, HandbookIndex

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]{2,}")
_LIMIT = 8


def eligible(query: str) -> bool:
    return _HAN.fullmatch(query.strip()) is not None


def _pairs(text: str) -> list[str]:
    return [run[i : i + 2] for run in _HAN.findall(text) for i in range(len(run) - 1)]


def _best(counts: Iterable[int]) -> list[int]:
    hits = sorted((-score, i) for i, score in enumerate(counts) if score)
    return [i for _, i in hits[:_LIMIT]]


def _index(db: sqlite3.Connection, texts: Iterable[str]) -> None:
    db.execute(
        "CREATE VIRTUAL TABLE docs USING fts5(text, tokenize='unicode61 remove_diacritics 2')"
    )
    db.executemany("INSERT INTO docs(rowid, text) VALUES (?, ?)", enumerate(texts))


def _bm25(db: sqlite3.Connection, query: str) -> list[int]:
    match = to_match_query(query)
    if not match:
        return []
    rows = db.execute(
        "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY rank, rowid LIMIT ?", (match, _LIMIT)
    )
    return [i for (i,) in rows]


class _Offline:
    async def embed(self, text: str) -> list[float]:
        raise AssertionError("Unexpected query embedding")

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("Unexpected passage embedding")


async def _lexical(index: HandbookIndex, query: str) -> list[int]:
    result = await index.search(query, _LIMIT, seconds=0)
    matches = result["matches"]
    if result["mode"] != "lexical_only" or not isinstance(matches, list) or len(matches) > _LIMIT:
        raise ValueError("Expected bounded lexical handbook results")
    hits: list[int] = []
    for hit in matches:
        i = int(hit["source"])
        if not 0 <= i < len(index.chunks) or i in hits or hit != index.chunks[i].payload():
            raise ValueError("Unexpected handbook citation")
        hits.append(i)
    return hits


async def rank(
    rows: list[dict[str, str]], queries: list[str], *, headings: bool = False
) -> list[dict[str, list[int]]]:
    """Compare all arms against one panel, in query order. Only A misses trigger fallbacks."""
    chunks = tuple(
        Chunk(str(i), "", "", row["title"] if headings else "", 1, 1, row["body"])
        for i, row in enumerate(rows)
    )
    handbook = HandbookIndex(chunks, _Offline())
    results = []
    with (
        closing(sqlite3.connect(":memory:")) as plain,
        closing(sqlite3.connect(":memory:")) as pair,
    ):
        _index(plain, (c.searchable for c in chunks))
        # Keep repetitions for BM25 frequency, but count each shared pair once for P.
        documents = [_pairs(c.searchable) for c in chunks]
        _index(pair, (" ".join(pairs) for pairs in documents))
        distinct = [set(pairs) for pairs in documents]
        del documents
        for query in queries:
            a = await _lexical(handbook, query)
            literal = query.strip()
            u = a
            if not a and literal:
                u = _best(c.text.count(literal) + c.heading.count(literal) for c in chunks)
            terms = set(_pairs(query))
            p = _best(len(doc & terms) for doc in distinct)
            s = _bm25(pair, " ".join(sorted(terms)))
            results.append(
                {
                    "empty": [],
                    "A": a,
                    "E": u if eligible(query) else a,
                    "U": u,
                    "P": p,
                    "AP": a or p,
                    "S": s,
                    "AS": a or s,
                    "F": _bm25(plain, query),
                }
            )
    return results
