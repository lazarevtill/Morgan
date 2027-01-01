"""Bound selective Han retrieval on frozen development questions, without ranking candidates."""

import asyncio
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from tests.benchmarks import han_panels, han_ranking
from tests.benchmarks.han_lookup import ASSIGNMENT

DEV = Path(__file__).resolve().parents[2] / "docs/measurements/2027-01-01-han-lookup/dev.json"
DEV_SHA256 = "7591d56f79a99bc0df6f5b0e0ca7af6de0bf400f46c8dec4d08f61d7c40229db"


def failures(possible, additional):
    reasons = []
    if possible < 175:
        reasons.append("fewer_than_175_possible_gains")
    if additional >= 70:
        reasons.append("at_least_70_additional_returns")
    return reasons


async def ceiling(rows):
    chunks = tuple(
        han_ranking.Chunk(str(i), "", "", "", 1, 1, row["body"]) for i, row in enumerate(rows)
    )
    index = han_ranking.HandbookIndex(chunks, han_ranking._Offline())
    passages = [(r["component"], set(han_ranking._pairs(r["body"]))) for r in rows]
    excluded = Counter(no_question_mark=0, no_han_run=0, too_few=0, too_many=0, lexical_hit=0)
    total = empty = triggered = possible = additional = both = 0
    for i, row in enumerate(rows):
        for query in row["questions"]:
            total += 1
            hits = await han_ranking._lexical(index, query)
            empty += not hits
            trimmed = query.strip()
            if not trimmed.endswith(("?", "？")):
                excluded["no_question_mark"] += 1
                continue
            if not han_ranking._HAN.fullmatch(trimmed[:-1]):
                excluded["no_han_run"] += 1
                continue
            terms = set(han_ranking._pairs(trimmed[:-1]))
            if not 8 <= len(terms) <= 32:
                excluded["too_few" if len(terms) < 8 else "too_many"] += 1
                continue
            if hits:
                excluded["lexical_hit"] += 1
                continue
            triggered += 1
            required = (len(terms) + 1) // 2
            covered = len(terms & passages[i][1]) >= required
            outside = any(
                len(terms & pairs) >= required
                for component, pairs in passages
                if component != row["component"]
            )
            possible += covered
            additional += outside
            both += covered and outside
    either = possible + additional - both
    if triggered + excluded.total() != total or not either <= triggered <= empty:
        raise ValueError("Inconsistent question counts")
    return {
        "questions": total,
        "lexical_empty": empty,
        "excluded_first_reason": excluded,
        "triggered": triggered,
        "possible_gains": possible,
        "insufficient_source_overlap": triggered - possible,
        "additional_returns": additional,
        "both": both,
    }


async def main(directory):
    raw = DEV.read_text(encoding="utf-8")
    if sha256(raw.encode()).hexdigest() != DEV_SHA256:
        raise ValueError("Unexpected development receipt")
    frozen = json.loads(raw)
    rows, manifest = han_panels.load(directory, "dev")
    if manifest["assignment_sha256"] != ASSIGNMENT or manifest != frozen["manifest"]:
        raise ValueError("Unexpected development manifest")
    result = await ceiling(rows)
    baseline = frozen["body"]["questions"]["scores"]["A"]["empty"]
    if result["questions"] != 3499 or result["lexical_empty"] / 3499 != baseline:
        raise ValueError("Unexpected full-index lexical baseline")
    reasons = failures(result["possible_gains"], result["additional_returns"])
    return result | {
        "dev_sha256": DEV_SHA256,
        "assignment_sha256": ASSIGNMENT,
        "decision": "reject" if reasons else "proceed_to_timing",
        "reasons": reasons,
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main(Path(sys.argv[1]))), sort_keys=True))
