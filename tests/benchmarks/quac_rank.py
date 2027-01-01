"""Two lexical rankers and their uncalibrated signals for a single QuAC section."""

import math
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager

from morgan_brain import team_handbook as h

type Result = tuple[list[int], float, float, float]


def _words(text: str) -> set[str]:
    return set(h.WORDS.findall(text.casefold()))


def _morgan(index: h._LexicalIndex, query: str) -> tuple[list[int], float]:
    lexical, exact = index.rank(query)
    # Morgan exposes positions only. Check the score reconstruction before key precedence.
    terms = sorted(set(h._terms(query)) & index.idf.keys())
    scores = [
        sum(index.idf[t] * (2.2 * count) / (count + norm) for t in terms if (count := doc.get(t)))
        for doc, norm in zip(index.documents, index.norm, strict=True)
    ]
    positive = (i for i, score in enumerate(scores) if score > 0)
    if sorted(positive, key=lambda i: -scores[i]) != lexical:
        raise ValueError("Reconstructed BM25 order differs from Morgan")
    hits = h.HandbookIndex._rank(query, lexical, semantic=None, exact=exact)[:2]
    return hits, scores[hits[0]] if hits else 0.0


def _sqlite(db: sqlite3.Connection, words: list[str]) -> tuple[list[int], float]:
    if not words:
        return [], 0.0
    match = " OR ".join(f'"{word}"' for word in words)
    rows = db.execute(
        "SELECT rowid, rank FROM docs WHERE docs MATCH ? ORDER BY rank, rowid LIMIT 2", (match,)
    ).fetchall()
    return [i for i, _ in rows], -rows[0][1] if rows else 0.0


def _signals(
    hits: list[int], raw: float, docs: list[set[str]], weights: dict[str, float]
) -> Result:
    if not hits or not weights:
        return hits, raw, 0.0, 0.0
    covered = {word for i in hits for word in docs[i]}
    found = [weight for word, weight in weights.items() if word in covered]
    return hits, raw, len(found) / len(weights), sum(found) / sum(weights.values())


@contextmanager
def section(windows: list[str]) -> Iterator[Callable[[str], dict[str, Result]]]:
    """Yield a scorer that sees only this section, in the supplied source order."""
    index = h._LexicalIndex(tuple(h.Chunk("", "", "", "", 1, 1, text) for text in windows))
    docs = [_words(text) for text in windows]
    df = Counter(word for doc in docs for word in doc)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(text)")
        db.executemany("INSERT INTO docs(rowid, text) VALUES (?, ?)", enumerate(windows))

        def rank(query: str) -> dict[str, Result]:
            words = sorted(_words(query))
            weights = {w: math.log((len(docs) + 1) / (df[w] + 0.5)) for w in words}
            return {
                "morgan": _signals(*_morgan(index, query), docs, weights),
                "sqlite": _signals(*_sqlite(db, words), docs, weights),
            }

        yield rank
