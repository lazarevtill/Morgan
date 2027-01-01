"""Check bare decision lookup. Use --dev or --held to capture, then --compare A.json C.json."""

import argparse
import asyncio
import json
import os
import platform
import random
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from morgan_brain import team_handbook as h
from morgan_brain.team_decisions import read_decision

BASE = "9226100f5596468749b3f58f12690eca59c704ae"
KINDS = ("link", "body", "heading", "path", "moved", "crowd")
MODES = ("lexical", "hybrid", "reverse")
LIMITS = (1, 3, 8, 20)


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


class Doubles:
    def __init__(self):
        self.calls = []

    async def embed_batch(self, texts):
        self.calls.append(("batch", texts))
        return [[1.0] for _ in texts]

    async def embed(self, text):
        self.calls.append(("query", text))
        return [1.0]

    async def order(self, query, texts, *, seconds):
        self.calls.append(("reverse", query, texts))
        return list(reversed(range(len(texts))))


def chunks(files):
    paths = [name for name, _ in files]
    assert len(set(paths)) == len(paths)
    pin = digest(sorted(files))
    src = h.HandbookSource(name="fixture", checkout="/stand-in", commit=pin, files=paths)
    result = []
    for path, text in files:
        assert (
            h.DOC_NAME.fullmatch(path) and len(path) <= 240 and 0 < len(text.encode()) <= h.MAX_FILE
        )
        decision = read_decision(text)
        result.extend(replace(c, decision=decision) for c in h._chunks(src, path, text))
    assert len(result) <= h.MAX_CHUNKS
    return tuple(result)


def labels(case, parts):
    key = case["key"]
    query = case["query"].strip()
    assert query.isascii() and query.upper() == key and h.IDENTIFIER.fullmatch(query)
    # Direct exact metadata lookup needs access to all declarations in this space.
    known = [p for p, t in case["files"] if (d := read_decision(t)) and d.id.upper() == key]
    assert known == [case["owner"]]
    assert any(c.decision and key in c.decision.supersedes for c in parts)
    owner = [i for i, c in enumerate(parts) if c.path == known[0]]
    body = [i for i in owner if parts[i].heading and parts[i].text.partition("\n")[2].strip()]
    assert body

    def mentions(s):
        return key.lower() in h.IDENTIFIER.findall(s.casefold())

    literal = [i for i, c in enumerate(parts) if mentions(c.searchable)]
    assert set(owner) & set(literal)
    if case["kind"] == "crowd":
        assert len(set(literal) - set(owner)) >= 21
    return {
        "owner": owner,
        "body": body,
        "literal": literal,
        "titled": any(mentions(parts[i].text) for i in owner if parts[i].heading),
    }


def validate(cases):
    assert Counter(c["kind"] for c in cases) == dict.fromkeys(KINDS, 8)
    assert len({c["key"] for c in cases}) == 48
    titled = Counter(c["kind"] for c in cases if labels(c, chunks(c["files"]))["titled"])
    assert titled == dict.fromkeys(KINDS, 4)


async def search(parts, query, mode, at=None, full=False):
    double = Doubles()
    index = h.HandbookIndex(parts, double, double if mode == "reverse" else None)
    if mode != "lexical":
        await index.prepare()
    limits = (*LIMITS, len(parts)) if full and len(parts) > 20 and mode != "reverse" else LIMITS
    responses = [await index.search(query, k, as_of=at) for k in limits]
    longest = responses[-1]
    hits = longest["matches"]
    assert longest["mode"] == ("lexical_only" if mode == "lexical" else "hybrid")
    if mode == "reverse":
        assert longest["reranked"] == (len(hits) >= 2)
    for response, k in zip(responses, limits, strict=True):
        assert len(response["matches"]) <= k
        assert digest(response) == digest(dict(longest, matches=hits[:k]))
    if mode == "lexical":
        assert not double.calls
    return longest, digest(responses), digest(double.calls)


async def observe(case, parts, mode, marks):
    reply, stamp, calls = await search(parts, case["query"], mode, full=True)
    coords = {(c.path, c.first_line): i for i, c in enumerate(parts)}
    order = []
    for hit in reply.pop("matches"):
        i = coords[hit["path"], hit["first_line"]]
        c = parts[i]
        assert all(hit[k] == v for k, v in c.payload().items())
        assert hit.get("decision") == (c.decision.id if c.decision else None)
        order.append(i)
        assert marks.setdefault(str(i), digest(hit)) == digest(hit)
    assert len(order) == len(set(order))
    return {"order": order, "fields": reply, "responses": stamp, "model": calls}


async def controls():
    def page(key, other=""):
        return (
            f"---\ndecision: {key}\nstatus: accepted\neffective: "
            + ("2021-01-01\nsupersedes: ADR-5, REF-4" if other else "2020-01-01")
            + "\n---\n# Archive\nStorage INC-42.\n"
        )

    parts = chunks(
        [
            ("guide.md", page("ADR-5")),
            ("new.md", page("ADR-6", True)),
            ("one.md", page("DUP-1")),
            ("two.md", page("dup-1")),
            ("notes.md", "# Related\nREF-4 and ADR-5.\n"),
        ]
    )
    change = datetime(2021, 1, 1, tzinfo=UTC)
    probes = [
        (s, None)
        for s in ("REF-4", "DUP-1", "dup-1", "ZZ-888", "INC-42", "Explain ADR-5", "ADR-5 INC-42")
    ]
    probes.extend([("ADR-5", change - timedelta(microseconds=1)), ("ADR-5", change)])
    out = {}
    for mode in MODES:
        for query, at in probes:
            reply, stamp, calls = await search(parts, query, mode, at)
            hits = reply["matches"]
            if query == "ZZ-888":
                assert not hits
            if at:
                assert {m["decision"] for m in hits} == {"ADR-5" if at < change else "ADR-6"}
            out[f"{mode}/{query}/{at}"] = [stamp, calls]
    return out


def identity():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    assert not git("status", "--porcelain", "--untracked-files=all")
    assert platform.python_version() == "3.12.3" and os.environ.get("PYTHONHASHSEED") == "0"
    for name, m in list(sys.modules.items()):
        if name.split(".")[0] == "morgan_brain" and getattr(m, "__file__", None):
            assert Path(m.__file__).resolve().is_relative_to(Path.cwd() / "morgan_brain")
    return {"head": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD:morgan_brain")}


async def observe_family(case, reverse):
    parts = chunks(case["files"][::-1] if reverse else case["files"])
    truth = labels(case, parts)
    marks = {}
    modes = {mode: await observe(case, parts, mode, marks) for mode in MODES}
    for mode, out in modes.items():
        rank = out["order"]
        assert set(rank) <= set(truth["literal"])
        assert len(rank) == (
            min(20, len(truth["literal"])) if mode == "reverse" else len(truth["literal"])
        )
    return {
        "key": case["key"],
        "kind": case["kind"],
        "labels": truth,
        "marks": marks,
        "modes": modes,
    }


def promote(order, owner, backup=()):
    first = next((i for seq in (order, backup) for i in seq if i in owner), None)
    if first is None:
        return order
    return ([first] + [i for i in order if i != first])[: len(order)]


def ranks(order, truth):
    def rank(ids):
        return next((j for j, i in enumerate(order[:20], 1) if i in ids), 0)

    return rank(truth["owner"]), rank(truth["body"])


def metrics(values):
    out = {}
    for key, ids in zip(("document", "content"), zip(*values, strict=True), strict=True):
        out[key] = {f"hit{k}": sum(0 < i <= k for i in ids) for k in (1, 3, 8)}
        out[key].update(missing=ids.count(0), mrr=float(reciprocal(ids)))
    return out


def reciprocal(ids):
    return sum(Fraction(1, i) for i in ids if i) / len(ids)


def scripts(module):
    return [sha256(Path(f).read_bytes()).hexdigest() for f in (__file__, module.__file__)]


async def capture(stage):
    start = identity()
    module = import_module(
        f"{__package__ + '.' if __package__ else ''}decision_{'hold' if stage == 'held' else 'dev'}"
    )
    cases = module.families()
    validate(cases)
    rows = {}
    summary = {}
    for orientation in ("normal", "reversed"):
        items = [await observe_family(c, orientation == "reversed") for c in cases]
        rows[orientation] = items
        for mode in MODES:
            summary[f"{orientation}/{mode}"] = metrics(
                [ranks(item["modes"][mode]["order"], item["labels"]) for item in items]
            )
    report = {
        **start,
        "stage": stage,
        "inputs": digest(cases),
        "scripts": scripts(module),
        "python": sys.version,
        "controls": await controls(),
        "summary": summary,
        "rows": rows,
    }
    assert identity() == start
    return report


def evaluate(values):
    a, client, c = (values[k] for k in ("A", "client", "C"))
    delta = [int(y[0] == 1) - int(x[0] == 1) for x, y in zip(a, c, strict=True)]
    rng = random.Random(301)  # noqa: S311 - paired bootstrap
    draws = sorted(sum(rng.choices(delta, k=48)) for _ in range(10000))
    old, new = [tuple(x[1] for x in rows) for rows in (a, c)]
    gains = [
        Fraction(sum(0 < n <= k for n in new) - sum(0 < n <= k for n in old), 48) for k in (1, 3)
    ]
    gains.append(reciprocal(new) - reciprocal(old))
    ok = (
        all(x[0] == 1 for x in c)
        and 100 * sum(delta) >= 5 * 48
        and draws[249] > 0
        and min(gains) >= Fraction(-2, 100)
    )
    return {
        **{k: metrics(v) for k, v in values.items()},
        "passed": ok,
        "client_ties": client == c,
        "client_document_ties": all(x[0] == y[0] for x, y in zip(client, c, strict=True)),
        "delta": sum(delta) / 48,
        "ci95": [draws[i] / 48 for i in (249, 9749)],
        "content_delta": list(map(float, gains)),
    }


def compare(old, new):
    for field in ("stage", "controls", "inputs", "scripts", "python"):
        assert old[field] == new[field], field
    assert old["head"] == BASE and old["tree"] != new["tree"]
    groups = {}
    for orientation in ("normal", "reversed"):
        a = old["rows"][orientation]
        c = new["rows"][orientation]
        assert len({r["key"] for r in a}) == len(a) == 48
        for mode in MODES:
            values = {"A": [], "client": [], "C": []}
            for x, y in zip(a, c, strict=True):
                for field in ("key", "kind", "marks", "labels"):
                    assert x[field] == y[field], (x["key"], field)
                before, after = (item["modes"][mode] for item in (x, y))
                assert digest(before["fields"]) == digest(after["fields"])
                assert before["model"] == after["model"]
                truth = x["labels"]
                prior = before["order"]
                expected = promote(prior, truth["owner"], x["modes"]["hybrid"]["order"])
                assert after["order"] == expected, (
                    orientation,
                    mode,
                    x["key"],
                    expected,
                    after["order"],
                )
                values["A"].append(ranks(prior, truth))
                values["client"].append(ranks(promote(prior[:20], truth["owner"]), truth))
                values["C"].append(ranks(after["order"], truth))
            groups[f"{orientation}/{mode}"] = evaluate(values)
    return {
        "stage": old["stage"],
        "inputs": old["inputs"],
        "heads": [old["head"], new["head"]],
        "direct_document_hit1": sum(bool(r["labels"]["owner"]) for r in a),
        "records": [digest(old), digest(new)],
        "groups": groups,
        "passed": all(v["passed"] for v in groups.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_mutually_exclusive_group(required=True)
    cli.add_argument("--dev", action="store_true")
    cli.add_argument("--held", action="store_true")
    cli.add_argument("--compare", type=Path, nargs=2)
    args = parser.parse_args()
    if args.compare:
        arms = []
        for path in args.compare:
            report = json.loads(path.read_bytes())
            stamp = report.pop("sha256")
            assert digest(report) == stamp
            assert report["scripts"][0] == sha256(Path(__file__).read_bytes()).hexdigest()
            arms.append(report)
        old, new = arms
        data = compare(old, new)
    else:
        data = asyncio.run(capture("held" if args.held else "dev"))
    print(json.dumps({**data, "sha256": digest(data)}, separators=(",", ":")))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main()
