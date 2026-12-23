"""Measure evidence retrieval on the pinned LongMemEval-S test release, not QA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from morgan_brain.team_handbook import CHUNK_CHARS, Chunk, _LexicalIndex

SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
K = 5
Sample = tuple[tuple[float, float, float, float] | None, bool, float]


def ordered_unique(ids: list[str], ordering: list[int]) -> list[str]:
    return list(dict.fromkeys(ids[index] for index in ordering))


def recent_rank(row: dict[str, Any]) -> list[str]:
    dates: list[str] = row["haystack_dates"]
    identifiers: list[str] = row["haystack_session_ids"]
    if len(dates) != len(identifiers):
        raise ValueError("Mismatched timestamps and sessions")
    order = sorted(
        range(len(dates)),
        key=lambda i: (re.sub(r" \(\w+\)", "", dates[i]), i),
        reverse=True,
    )
    return ordered_unique(identifiers, order)


def lexical_rank(row: dict[str, Any]) -> list[str]:
    chunks = []
    ids = []
    for identifier, turns in zip(
        row["haystack_session_ids"], row["haystack_sessions"], strict=True
    ):
        for turn in turns:
            content = f"{turn['role']}: {turn['content']}"
            for offset in range(0, len(content), CHUNK_CHARS):
                chunks.append(Chunk("", "", "", "", 1, 1, content[offset : offset + CHUNK_CHARS]))
                ids.append(identifier)
    order, exact = _LexicalIndex(tuple(chunks)).rank(row["question"])
    order.sort(key=lambda index: -exact[index])
    return ordered_unique(ids, order)


def measures(gold: set[str], ranking: list[str]) -> tuple[float, float, float, float]:
    top = ranking[:K]
    positions = [rank for rank, identifier in enumerate(top, 1) if identifier in gold]
    return (
        len(set(top) & gold) / len(gold),
        float(bool(positions)),
        float(gold <= set(top)),
        1 / positions[0] if positions else 0.0,
    )


def summary(samples: list[Sample]) -> dict[str, float | int | None]:
    answerable = [item for item, _, _ in samples if item is not None]
    abstain = [empty for item, empty, _ in samples if item is None]
    ranked = (
        dict(
            zip(
                ("recall_at_5", "hit_at_5", "all_evidence_at_5", "mrr_at_5"),
                (sum(col) / len(col) for col in zip(*answerable, strict=True)),
                strict=True,
            )
        )
        if answerable
        else {}
    )
    return {
        "answerable": len(answerable),
        "unanswerable": len(abstain),
        **ranked,
        "no_candidate_at_5_rate": sum(abstain) / len(abstain) if abstain else None,
        "median_rank_ms": median(elapsed for _, _, elapsed in samples),
        "p95_rank_ms": sorted(elapsed for _, _, elapsed in samples)[
            math.ceil(0.95 * len(samples)) - 1
        ],
    }


def evaluate(data: list[dict[str, Any]]) -> dict[str, Any]:
    samples: dict[str, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for row in data:
        unanswerable = row["question_id"].endswith("_abs")
        gold: set[str] = set(row["answer_session_ids"])
        if not unanswerable and (not gold or not gold <= set(row["haystack_session_ids"])):
            raise ValueError("Missing answerable evidence")
        for mode, function in (
            ("recent", recent_rank),
            ("morgan_lexical", lexical_rank),
        ):
            start = perf_counter()
            ranking = function(row)
            elapsed = (perf_counter() - start) * 1000
            result = (None if unanswerable else measures(gold, ranking), not ranking, elapsed)
            for key in ("all", row["question_type"]):
                samples[mode][key].append(result)
    return {
        mode: {group: summary(rows) for group, rows in groups.items()}
        for mode, groups in samples.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    with args.dataset.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the pinned LongMemEval-S release")
    rows = json.loads(args.dataset.read_bytes())
    if len(rows) != 500:
        raise ValueError("Expected all 500 published test questions")
    print(json.dumps({"dataset_sha256": SHA256, "k": K, "modes": evaluate(rows)}, indent=2))


if __name__ == "__main__":
    main()
