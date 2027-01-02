"""Score the preregistered DRCD development panel. Emit aggregate data only."""

import asyncio
import hashlib
import json
import math
import platform
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from tests.benchmarks import han_panels, han_ranking

ASSIGNMENT = "4f582ba7c64600268cdc0ae85086f86e48bea520f60fac131f4fdff9f1c949f2"
ARMS = ("empty", "A", "E", "U", "P", "AP", "S", "AS", "F")
WEIGHTS = tuple(1 / math.log2(i + 2) for i in range(8))


def metrics(hits, labels):
    if len(hits) > 8 or len(hits) != len(set(hits)):
        raise ValueError("Invalid ranking")
    pos = [i for i, h in enumerate(hits) if h in labels]
    return {
        "hit1": int(0 in pos),
        "hit8": int(bool(pos)),
        "mrr8": 1 / (pos[0] + 1) if pos else 0,
        "recall8": len(pos) / len(labels),
        "all8": int(len(pos) == len(labels)),
        "ndcg8": sum(WEIGHTS[i] for i in pos) / sum(WEIGHTS[: len(labels)]),
        "empty": int(not hits),
    }


def bootstrap(groups):
    """Resample components, keeping the original number of queries in each draw's groups."""
    draws = defaultdict(list)
    rng = random.Random(301)  # noqa: S311 - fixed resampling
    for _ in range(10000):
        sampled = rng.choices(groups, k=len(groups))
        count, *totals = map(sum, zip(*sampled, strict=True))
        for metric, values in (("hit8", totals[::2]), ("mrr8", totals[1::2])):
            _, a, e, *others = values
            draws[metric + "_A"].append((e - a) / count)
            draws[metric + "_best"].append((e - max(a, *others)) / count)
    return {k: [sorted(v)[249], sorted(v)[9749]] for k, v in draws.items()}


def score(cases, responses, *, primary=False):
    groups = defaultdict(lambda: [0] * (1 + 2 * len(ARMS)))
    totals = {a: defaultdict(float) for a in ARMS}
    wins = losses = 0
    for (_, labels, group), response in zip(cases, responses, strict=True):
        row = groups[group]
        row[0] += 1
        for j, arm in enumerate(ARMS):
            result = metrics(response[arm], labels)
            for key, value in result.items():
                totals[arm][key] += value
            row[2 * j + 1] += result["hit8"]
            row[2 * j + 2] += result["mrr8"]
        a, e = (bool(labels.intersection(response[k])) for k in ("A", "E"))
        wins += e and not a
        losses += a and not e
    result = {
        "queries": len(cases),
        "components": len(groups),
        "wins": wins,
        "losses": losses,
        "scores": {arm: {k: v / len(cases) for k, v in d.items()} for arm, d in totals.items()},
        "ranks_sha256": han_panels._digest(responses),
    }
    if primary:
        result["ci95"] = bootstrap([groups[k] for k in sorted(groups)])
    return result


def tasks(rows):
    by_title, by_prompt = defaultdict(set), defaultdict(set)
    questions = []
    for i, row in enumerate(rows):
        by_title[row["title"]].add(i)
        for q in row["questions"]:
            by_prompt[q].add(i)
            questions.append((q, {i}, row["component"]))
    names = [(t, g, rows[min(g)]["component"]) for t, g in sorted(by_title.items())]
    union = [(q, by_prompt[q], c) for q, _, c in questions]
    return names, questions, union


def gates(names, questions):
    def delta(record, metric, base):
        scores = record["scores"]
        rival = (
            scores["A"][metric]
            if base == "A"
            else max(s[metric] for k, s in scores.items() if k != "E")
        )
        return scores["E"][metric] - rival

    def improvement(record):
        return delta(record, "hit8", "A") >= 0.05 and record["ci95"]["hit8_A"][0] > 0

    return {
        "title_gain": improvement(names),
        "title_parity": all(delta(names, m, "best") >= -0.02 for m in ("hit8", "mrr8")),
        "question_retention": all(delta(questions, m, "A") >= -0.02 for m in ("hit8", "mrr8")),
        "question_gain": improvement(questions),
    }


async def panel(rows, *, headings=False, primary=False):
    names, questions, union = tasks(rows)
    queries = [q for q, _, _ in names + questions]
    responses = await han_ranking.rank(rows, queries, headings=headings)
    nq = len(names)
    titles = score(names, responses[:nq], primary=primary)
    prompts = score(questions, responses[nq:], primary=primary)
    out = {"names": titles, "questions": prompts}
    if primary:
        out["union_questions"] = score(union, responses[nq:])
        out["gates"] = gates(titles, prompts)
        for name, cases, answers in (
            ("names", names, responses[:nq]),
            ("questions", questions, responses[nq:]),
        ):
            out[name]["eligible"] = sum(han_ranking.eligible(q) for q, _, _ in cases)
            out[name]["triggered"] = sum(
                han_ranking.eligible(q) and not r["A"]
                for (q, _, _), r in zip(cases, answers, strict=True)
            )
    return out


async def main(directory):
    rows, manifest = han_panels.load(directory, "dev")
    frozen = hashlib.sha256((json.dumps(manifest, sort_keys=True) + "\n").encode()).hexdigest()
    if (
        manifest["assignment_sha256"] != ASSIGNMENT
        or frozen != "e6bdbd90342750f3d6ea1eede7d6cea5676c94ce9c1784d7dfade70839cc9430"
    ):
        raise ValueError("Unexpected partition or Unicode version")
    possible = [
        q
        for r in rows
        for q in r["questions"]
        if han_ranking.eligible(q) and q.strip() in r["body"]
    ]
    ceiling = sum(not a["A"] for a in await han_ranking.rank(rows, possible)) if possible else 0
    result = {
        "manifest": manifest,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "sources": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in map(Path, (__file__, han_panels.__file__, han_ranking.__file__))
        },
        "question_gain_ceiling_count": ceiling,
        "body": await panel(rows, primary=True),
        "reversed": await panel(rows[::-1]),
        "headings": await panel(rows, headings=True),
    }
    return result


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main(Path(sys.argv[1]))), sort_keys=True, allow_nan=False))
