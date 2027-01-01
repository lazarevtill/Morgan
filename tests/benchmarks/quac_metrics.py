"""Calibrate QuAC section-level abstention on development rows only.

A score at the cutoff keeps the entire ranked result. A no-hit query stays
empty at every cutoff. Summaries use positive questions as the denominator
for success, negatives for specificity and all nonempty responses for
positive_given_return and hit_given_return. Undefined rates are JSON null.
"""

from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from sys import float_info

METHODS = ("turn", "raw", "coverage", "idf")
REJECT_ALL = float_info.max


@dataclass(frozen=True)
class Row:
    negative: bool
    hit1: bool
    hit2: bool
    count: int
    words: int
    turn: int
    raw: float
    coverage: float
    idf: float

    def __post_init__(self):
        if self.count not in (0, 1, 2) or self.turn < 1 or self.words < 0:
            raise ValueError("Invalid retrieval counts or turn number")
        if (self.hit1 and not self.hit2) or (self.hit2 and (self.negative or not self.count)):
            raise ValueError("Evidence hits require returned positive results")
        if not (0 <= self.coverage <= 1 and 0 <= self.idf <= 1 and 0 <= self.raw < REJECT_ALL):
            raise ValueError("Expected finite relevance and fractional coverage scores")


def score(row, method):
    if method == "none":
        return 0
    if method not in METHODS:
        raise ValueError("Unknown abstention rule")
    return -row.turn if method == "turn" else getattr(row, method)


def keep(row, method, threshold):
    if method == "none":
        if threshold is not None:
            raise ValueError("Raw retrieval takes no threshold")
        return bool(row.count)
    if threshold is None or not isfinite(threshold):
        raise ValueError("A calibrated rule needs a finite threshold")
    return score(row, method) >= threshold and bool(row.count)


def summary(rows: list[Row], method="none", threshold=None):
    """Apply a frozen threshold to an entire panel or an arbitrary stratum."""
    returned = [r for r in rows if keep(r, method, threshold)]
    n = sum(r.negative for r in rows)
    p = len(rows) - n
    hits1 = sum(r.hit1 for r in returned)
    hits2 = sum(r.hit2 for r in returned)
    false = sum(r.negative for r in returned)
    correct = n - false
    total = len(returned)
    return {
        "threshold": threshold,
        "queries": len(rows),
        "positives": p,
        "negatives": n,
        "hits1": hits1,
        "hits2": hits2,
        "correct_abstentions": correct,
        "false_returns": false,
        "returns": total,
        "windows": sum(r.count for r in returned),
        "words": sum(r.words for r in returned),
        "success1": hits1 / p if p else None,
        "success": hits2 / p if p else None,
        "specificity": correct / n if n else None,
        "utility": (hits2 * n + correct * p) / (2 * p * n) if p and n else None,
        "positive_given_return": (total - false) / total if total else None,
        "hit_given_return": hits2 / total if total else None,
    }


def _frontier(rows, method):
    """Descending cutoffs, with all tied rows entering in the same step."""
    hits = false = 0
    yield REJECT_ALL, hits, false

    def value(row):
        return score(row, method)

    for cutoff, group in groupby(sorted(rows, key=value, reverse=True), key=value):
        for r in group:
            hits += r.hit2
            false += r.negative and bool(r.count)
        yield cutoff, hits, false


def report(rows: list[Row]):
    """Select each rule independently, comparing integer utility numerators."""
    raw = summary(rows)
    p, n = raw["positives"], raw["negatives"]
    if not p or not n:
        raise ValueError("Calibration requires both positive and negative turns")
    results = {"none": raw}
    for method in METHODS:
        # The common utility denominator is 2*p*n. A loss of 1/50 is admissible.
        _, _, negative_cutoff = max(
            (hits * n + (n - false) * p, hits, -cutoff)
            for cutoff, hits, false in _frontier(rows, method)
            if 50 * (raw["hits2"] - hits) <= p
        )
        results[method] = summary(rows, method, -negative_cutoff)
    return results
