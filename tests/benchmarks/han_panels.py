"""Partition pinned DRCD files before retrieval. Run with a directory to print metadata only."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize, unidata_version

SOURCES = {
    "DRCD_dev": (2184379, "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928", 3524),
    "DRCD_test": (
        2125600,
        "d9de0b4d247a8391ac8daee6c02c2c8272b75562a1e2377b50ae04ecc09a7438",
        3493,
    ),
}
UNITS = ("titles", "passages", "questions")


def _digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def _read(directory):
    articles = {}
    sources = {}
    for stem, (length, expected, count) in SOURCES.items():
        raw = (directory / f"{stem}.json").read_bytes()
        if len(raw) != length or sha256(raw).hexdigest() != expected:
            raise ValueError(f"Wrong DRCD input: {stem}")
        questions = passages = 0
        data = json.loads(raw.decode("utf-8"))["data"]
        for article in data:
            key = f"{stem}/{article['id']}"
            if key in articles or not article["paragraphs"]:
                raise ValueError("Duplicate or empty article")
            articles[key] = []
            for p in article["paragraphs"]:
                prompts = [q["question"] for q in p["qas"]]
                articles[key].append(
                    {
                        "id": f"{stem}/{p['id']}",
                        "title": article["title"],
                        "body": p["context"],
                        "questions": prompts,
                    }
                )
                questions += len(prompts)
                passages += 1
        if questions != count or passages != 1000:
            raise ValueError("Incomplete source")
        sources[stem] = {
            "bytes": length,
            "sha256": expected,
            "articles": len(data),
            "passages": passages,
            "questions": questions,
        }
    return articles, sources


def _key(text):
    return "".join(c for c in normalize("NFKC", text).casefold() if c.isalnum())


def _components(articles):
    parents = {a: a for a in articles}

    def root(a):
        while a != parents[a]:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a

    seen = {kind: {} for kind in ("titles", "questions", "spans64")}
    shared = {kind: {} for kind in seen}

    def link(kind, text, a):
        first = seen[kind].setdefault(text, a)
        if first != a:
            shared[kind].setdefault(text, {first}).add(a)
            left, right = root(first), root(a)
            parents[max(left, right)] = min(left, right)

    for article, rows in articles.items():
        link("titles", _key(rows[0]["title"]), article)
        for row in rows:
            for prompt in row["questions"]:
                link("questions", _key(prompt), article)
            body = _key(row["body"])
            for i in range(len(body) - 63):
                link("spans64", body[i : i + 64], article)
    return {a: root(a) for a in articles}, shared


def _counts(rows):
    return len({r["title"] for r in rows}), len(rows), sum(len(r["questions"]) for r in rows)


def _partition(articles):
    roots, overlap = _components(articles)
    groups = defaultdict(list)
    for article, rows in articles.items():
        groups[roots[article]].extend(dict(row, component=roots[article]) for row in rows)

    def priority(group):
        return -len(groups[group]), sha256(("morgan-drcd-301/" + group).encode()).digest()

    totals = _counts([r for rows in groups.values() for r in rows])
    gap = [0, 0, 0]
    panels = {"dev": [], "held": []}
    side = {}
    for group in sorted(groups, key=priority):
        size = _counts(groups[group])
        # (gap + n)^2 - (gap - n)^2 = 4*gap*n. Keep ties exact.
        cost = sum(Fraction(g * n, t * t) for g, n, t in zip(gap, size, totals, strict=True))
        stage = "dev" if cost <= 0 else "held"
        side[group] = stage
        panels[stage].extend(groups[group])
        sign = 1 if stage == "dev" else -1
        gap = [g + sign * n for g, n in zip(gap, size, strict=True)]
    assignment = sorted((a, root, side[root]) for a, root in roots.items())
    crossing = {
        kind: sum(len({side[roots[a]] for a in ids}) > 1 for ids in keys.values())
        for kind, keys in overlap.items()
    }
    if any(crossing.values()):
        raise ValueError("Overlapping panels")
    manifest = {
        "assignment_sha256": _digest(assignment),
        "shared_keys_across_articles": {kind: len(keys) for kind, keys in overlap.items()},
        "shared_keys_across_panels": crossing,
    }
    for stage, rows in panels.items():
        rows.sort(key=lambda r: sha256(("morgan-drcd-order/" + r["id"]).encode()).digest())
        sizes = Counter(r["component"] for r in rows)
        manifest[stage] = {
            **dict(zip(UNITS, _counts(rows), strict=True)),
            "components": len(sizes),
            "component_sizes": dict(Counter(str(n) for n in sizes.values())),
            "corpus_sha256": _digest(rows),
        }
    return panels, manifest


def load(directory: Path, stage: str):
    if stage not in ("dev", "held"):
        raise ValueError("Choose dev or held")
    articles, sources = _read(directory)
    rows = [r for group in articles.values() for r in group]
    if (
        _counts(rows) != (506, 2000, 7017)
        or len({r["id"] for r in rows}) != len(rows)
        or any(not 0 < len(r["body"]) <= 1200 for r in rows)
    ):
        raise ValueError("Invalid inventory")
    panels, manifest = _partition(articles)
    for name in panels:
        m = manifest[name]
        if (
            m["titles"] < 200
            or m["passages"] < 800
            or m["questions"] < 2500
            or m["components"] < 100
        ):
            raise ValueError(f"Underfilled panel: {name}")
    return panels[stage], {"sources": sources, "unicode": unidata_version, **manifest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(load(parser.parse_args().directory, "dev")[1], sort_keys=True))
