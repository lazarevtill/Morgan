"""Inventory first, then screen a scoped two-window confidence rule on development only."""

import argparse
import json
import os
import platform
import sqlite3
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from tests.benchmarks.quac_inputs import labels, partition, windows
from tests.benchmarks.quac_metrics import Row, report, summary
from tests.benchmarks.quac_rank import section


def supports(spans, bounds):
    """One reference can require adjacent windows. Do not bridge a missing window."""
    groups = []
    for a, b in spans:
        assert 0 <= a < b <= bounds[-1][1]
        group = {i for i, (left, right) in enumerate(bounds) if a < right and b > left}
        assert group
        groups.append(group)
    return groups


def observation(result, negative, gold, sizes, turn):
    ids, raw, coverage, idf = result
    assert len(ids) == len(set(ids)) <= 2 and all(0 <= i < len(sizes) for i in ids)
    first = any(group <= set(ids[:1]) for group in gold)
    both = any(group <= set(ids) for group in gold)
    assert not (negative and gold)
    return Row(
        negative, first, both, len(ids), sum(sizes[i] for i in ids), turn, raw, coverage, idf
    )


def collect(dialogues):
    rows = defaultdict(list)
    strata = defaultdict(list)
    counts = Counter()
    digest = sha256()
    for component, p in dialogues:
        text = p["context"]
        bounds = windows(text)
        chunks = [text[a:b] for a, b in bounds]
        sizes = [len(s.split()) for s in chunks]
        assert "".join(chunks) == text and 0 < min(sizes) <= max(sizes) <= 100
        counts["indexed_windows"] += len(chunks)
        previous = ""
        with section(chunks) as rank:
            for turn, qa in enumerate(p["qas"], 1):
                # Finish both queries before reading votes or offsets.
                current = qa["question"]
                context = f"{previous} {current}" if turn > 1 else current
                found = {
                    "empty": ([], 0, 0, 0),
                    "first": (list(range(min(2, len(sizes)))), 0, 0, 0),
                }
                for mode, query in (("current", current), ("context", context)):
                    for engine, hits in rank(query).items():
                        found[f"{mode}/{engine}"] = hits
                previous = current
                absent, spans, disputed, tied, invalid = labels(qa, text)
                gold = supports([] if absent else spans, bounds)
                counts["invalid_references"] += invalid
                counts["mixed_votes"] += disputed
                counts["ties"] += tied
                counts["no_valid_positive"] += not absent and not gold
                minimum = min(map(len, gold), default=0)
                counts["ceiling_1"] += minimum == 1
                counts["ceiling_2"] += minimum in (1, 2)
                counts["needs_boundary"] += minimum > 1
                counts["over_budget"] += minimum > 2
                i = len(rows["empty"])
                strata["first" if turn == 1 else "later"].append(i)
                strata["mixed" if disputed else "unanimous"].append(i)
                strata["short" if len(chunks) <= 2 else "long"].append(i)
                for key, result in found.items():
                    rows[key].append(observation(result, absent, gold, sizes, turn))
                record = (component, qa["id"], absent, spans, found)
                digest.update(json.dumps(record, sort_keys=True, allow_nan=False).encode() + b"\n")
    assert len(rows) == 6 and len({len(v) for v in rows.values()}) == 1
    return rows, strata, counts, digest.hexdigest()


def decision(arms):
    # The arms share denominators. Compare fractions before rounding.
    m, s = arms["context/morgan"], arms["context/sqlite"]
    cand = m["idf"]
    pos, neg = cand["positives"], cand["negatives"]

    def merit(cell):
        return (Fraction(cell["hits2"], pos) + Fraction(cell["correct_abstentions"], neg)) / 2

    simple = {
        f"{key}/{method}": cell
        for key, table in (("morgan", m), ("sqlite", s))
        for method, cell in table.items()
        if method != "idf"
    }
    rival = max(simple, key=lambda k: merit(simple[k]))
    delta = merit(cand) - merit(simple[rival])
    recovery = cand["hits2"] - max(m["none"]["hits2"], s["none"]["hits2"])
    abstention = cand["correct_abstentions"] - m["none"]["correct_abstentions"]
    gates = {
        "utility_gain": delta >= Fraction(5, 100),
        "positive_retention": 100 * recovery >= -2 * pos,
        "specificity_gain": 100 * abstention >= 10 * neg,
    }
    return {
        "simple_rival": rival,
        "utility_gain": float(delta),
        "versus_sqlite_idf": float(merit(cand) - merit(s["idf"])),
        "positive_change": recovery / pos,
        "specificity_change": abstention / neg,
        "gates": gates,
        "proceed": all(gates.values()),
    }


def screen(assigned, manifest):
    rows, strata, counts, digest = collect(assigned)
    assert len(rows["empty"]) == manifest["dev"]["questions"]
    arms = {
        key: report(items) if "/" in key else {"none": summary(items)}
        for key, items in rows.items()
    }
    outcome = decision(arms)
    subgroups = {}
    for method in ("morgan/none", "morgan/idf", outcome["simple_rival"], "sqlite/idf"):
        engine, name = method.split("/")
        key = f"context/{engine}"
        threshold = arms[key][name]["threshold"]
        subgroups[method] = {
            label: summary([rows[key][i] for i in ids], name, threshold)
            for label, ids in strata.items()
        }
    return {
        "assignment": manifest["assignment_sha256"],
        "observations": digest,
        "counts": counts,
        "arms": arms,
        "strata": subgroups,
        "decision": outcome,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--dev", type=Path, metavar="MANIFEST")
    args = parser.parse_args()
    assert platform.python_version() == "3.12.3" and sqlite3.sqlite_version == "3.45.1"
    assert os.environ["PYTHONHASHSEED"] == "0"
    manifest, split = partition(args.data)
    if args.inventory:
        result = manifest
    else:
        assert json.loads(args.dev.read_bytes()) == manifest
        result = screen(split["dev"], manifest)
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main()
