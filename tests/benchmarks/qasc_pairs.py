"""Offline QASC paired-evidence study. Output contains no questions or note text."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from examples.scifact_recall import SAFE_EXCLUSION

INPUTS = {
    "train": (8134, "4fd28ca6998b0d2bc903a498f8cbf9634b700ac035eec1745ea189782dcc3805"),
    "validation": (926, "6994d2a59820ff428a350e24e17afe9ed1ca5a9f9859b8f10b0bc535d498f3d7"),
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Row:
    id: str
    question: str
    fact1: str
    fact2: str

    @property
    def gold(self):
        return (digest(normalize(self.fact1)), digest(normalize(self.fact2)))


def load(directory):
    raw = {k: (directory / f"{k}.jsonl").read_bytes() for k in INPUTS}
    for split, (_, expected) in INPUTS.items():
        if hashlib.sha256(raw[split]).hexdigest() != expected:
            raise ValueError(f"Unexpected {split} projection digest")
    rows = {}
    for split, (count, _) in INPUTS.items():
        rows[split] = [Row(**json.loads(line)) for line in raw[split].splitlines()]
        if len(rows[split]) != count:
            raise ValueError(f"Unexpected {split} row count")
    return rows


def components(rows):
    """Link rows before screening. An excluded bridge can still couple two pools."""
    parent = {r.id: r.id for r in rows}
    if len(parent) != len(rows) or not all(parent):
        raise ValueError("Missing or duplicate question ID")

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for r in rows:
        for kind, text in (("q", r.question), ("f", r.fact1), ("f", r.fact2)):
            if key := normalize(text):
                a, b = root(r.id), root(seen.setdefault((kind, key), r.id))
                parent[max(a, b)] = min(a, b)
    return {i: root(i) for i in parent}


def screen(rows, groups, reserved):
    eligible, excluded = [], Counter()
    for r in rows:
        fields = [normalize(s) for s in (r.question, r.fact1, r.fact2)]
        if not all(fields):
            excluded["empty"] += 1
        elif fields[1] == fields[2]:
            excluded["duplicate_gold"] += 1
        elif any(SAFE_EXCLUSION.search(s) for s in fields):
            excluded["lexical_screen"] += 1
        elif groups[r.id] in reserved:
            excluded["validation_component"] += 1
        else:
            eligible.append(r)
    return eligible, {"rows": len(rows), "eligible": len(eligible), "excluded": dict(excluded)}


@dataclass
class Pool:
    questions: list[Row]
    notes: dict[str, str]
    groups: dict[str, str]


def histogram(groups):
    return {str(k): n for k, n in sorted(Counter(Counter(groups).values()).items())}


def assemble(selected, inventory, groups, size):
    choices = {}
    for row in inventory:
        for text in (row.fact1, row.fact2):
            key = digest(normalize(text))
            choices[key] = min(text, choices.get(key, text))
    included = {key for row in selected for key in row.gold}
    gold_count = len(included)
    for key in sorted(choices):
        if len(included) >= size:
            break
        included.add(key)
    notes = {k: choices[k] for k in sorted(included, key=lambda k: digest("notes:" + k))}
    labels = {r.id: groups[r.id] for r in selected}
    queries = [(r.id, groups[r.id], r.question, r.gold) for r in selected]
    return Pool(selected, notes, labels), {
        "inventory_rows": len(inventory),
        "inventory_sources": len(choices),
        "selected_gold_sources": gold_count,
        "questions": len(selected),
        "components": len(set(labels.values())),
        "component_size_histogram": histogram(labels.values()),
        "notes": len(notes),
        "ordered_queries_sha256": digest(compact(queries)),
        "ordered_notes_sha256": digest(compact(list(notes.items()))),
    }


def prepare(train, validation, *, sample=512, size=4096, minimum=100):
    groups = components(train + validation)
    reserved = {groups[r.id] for r in validation}
    train, train_counts = screen(train, groups, reserved)
    valid, valid_counts = screen(validation, groups, set())
    ordered = sorted({groups[r.id] for r in train}, key=lambda i: digest("4421:" + i))
    dev_groups = set(ordered[::2])
    dev = [r for r in train if groups[r.id] in dev_groups]
    fill = [r for r in train if groups[r.id] not in dev_groups]
    chosen = sorted(dev, key=lambda r: digest("4421:" + r.id))[:sample]
    first, dev_info = assemble(chosen, dev, groups, size)
    second, confirm_info = assemble(valid, valid + fill, groups, size)
    overlap = {normalize(r.question) for r in chosen} & {normalize(r.question) for r in valid}
    checks = {
        "separate_questions": not overlap,
        "separate_notes": first.notes.keys().isdisjoint(second.notes),
        "development_sample": len(chosen) == sample,
        "validation_retention": 5 * len(valid) >= 4 * valid_counts["rows"],
        "enough_components": min(dev_info["components"], confirm_info["components"]) >= minimum,
        "pools_fit": len(first.notes) == len(second.notes) == size,
    }
    return (
        first,
        second,
        {
            "components_before_screening": len(set(groups.values())),
            "original_component_size_histogram": histogram(groups.values()),
            "train": train_counts,
            "validation": valid_counts,
            "development": dev_info,
            "confirmation": confirm_info,
            "checks": checks,
            "passed": all(checks.values()),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=["preflight"])
    args = parser.parse_args()
    _, _, report = prepare(**load(args.directory))
    report["projection_sha256"] = {k: v[1] for k, v in INPUTS.items()}
    print(json.dumps(report, sort_keys=True))
    if not report["passed"]:
        raise SystemExit("QASC preflight failed")


if __name__ == "__main__":
    main()
