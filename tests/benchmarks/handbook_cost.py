"""Use one pinned CPU and two clean trusted checkouts. See the handbook cost protocol."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from unittest.mock import Mock

SCRIPT = Path(__file__).resolve()
GROUPS = ("sparse", "common", "unseen", "bare", "mixed", "repeated", "multilingual", "tie")
COMMON = ["review", "handoff", "restore", "incident", "alert", "record", "deploy", "verify"]
LANG = ["Straße", "карта", "café", "Αθήνα", "página", "変更", "izveštaj", "Архив"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def synthetic(h):
    spaces = {}
    for space in ("east", "west"):
        files = {}
        for start in range(0, 1024, 32):
            files[f"{space}/{start}.md"] = "".join(
                f"## OPS-{1000 + i}\n{space} {' '.join(COMMON)} {LANG[i % 8]} "
                f"rack{i % 61} zone{i % 53} pool{i % 47} desk{i % 32}\n"
                for i in range(start, start + 32)
            )
        source = h.HandbookSource(name=space, checkout=".", commit=digest(files), files=list(files))
        assert max(len(text.encode()) for text in files.values()) <= h.MAX_FILE
        spaces[space] = tuple(c for p, t in files.items() for c in h._chunks(source, p, t))
        assert len(spaces[space]) == 1024
    assert h.MAX_FILES >= 64 and h.MAX_CHUNKS >= 2048
    probes = []
    for r in range(8):
        i = 73 + 123 * r
        key = f"OPS-{1000 + i}"
        rack = f"rack{i % 61}"
        terms = (
            f"{rack} zone{i % 53} pool{i % 47}",
            COMMON[r],
            f"unknownword{r}",
            key if r % 4 < 2 else f"OPS-{9000 + i}",
            f"{key} {rack} zone{i % 53}",
            f"{rack} {rack} pool{i % 47}",
            f"{LANG[i % 8].upper()} {rack}",
            f"desk{r}",
        )
        for j, (group, text) in enumerate(zip(GROUPS, terms, strict=True)):
            probes.append((("east", "west")[(r + j) % 2], group, text, key))
    return spaces, probes


def check_matches(chunks, group, query, key, hits):
    for hit in hits:
        index = int(hit["heading"].removeprefix("OPS-")) - 1000
        assert 0 <= index < len(chunks) and hit == chunks[index].payload()
    if group == "unseen" or (group == "bare" and query != key):
        assert not hits
    elif group in ("bare", "mixed"):
        assert hits[0]["heading"] == key and len(hits) == (1 if group == "bare" else 8)
    elif group == "tie":
        first = int(query.removeprefix("desk"))
        assert hits == [chunks[first + 32 * i].payload() for i in range(8)]
    else:
        assert len(hits) == 8


async def block(archive):
    from morgan_brain import team_handbook as h
    from morgan_brain.eval import handbook_arguana as sample

    assert all(Path(m.__file__).is_relative_to(Path.cwd()) for m in (h, sample))
    if archive:
        chunks, pairs, positives = sample.load_sample(archive)
        assert (len(chunks), len(pairs), positives, sample.LIMIT) == (496, 96, 96, 10)
        spaces = {"public": chunks}
        probes = [("public", qid, query, path) for qid, (query, path) in pairs.items()]
        limit = sample.LIMIT
    else:
        spaces, probes = synthetic(h)
        limit = 8
    embedder = Mock(spec=["embed", "embed_batch"])
    indexes = {space: h.HandbookIndex(rows, embedder) for space, rows in spaces.items()}
    for space, _, query, _ in probes[:8]:
        await indexes[space].search(query, limit)
    times, answers = [], []
    for space, _, query, _ in probes:
        index = indexes[space]
        start = time.perf_counter_ns()
        result = await index.search(query, limit)
        times.append(time.perf_counter_ns() - start)
        answers.append(result)
    assert not embedder.mock_calls
    rankings, identifiers, ranks = [], [], []
    for (space, group, query, target), result in zip(probes, answers, strict=True):
        assert result["mode"] == "lexical_only"
        order, exact = indexes[space]._lexical.rank(query)
        rankings.append(order)
        identifiers.append(exact)
        if archive:
            paths = [item["path"] for item in result["matches"]]
            ranks.append(paths.index(target) + 1 if target in paths else 0)
        else:
            check_matches(spaces[space], group, query, target, result["matches"])
    return {
        "archive_sha256": sample.ARCHIVE_SHA256 if archive else None,
        "sections": {s: len(rows) for s, rows in spaces.items()},
        "corpus_sha256": digest({s: [c.payload() for c in rows] for s, rows in spaces.items()}),
        "queries_sha256": digest(probes),
        "queries": len(probes),
        "limit": limit,
        "rankings_sha256": digest(rankings),
        "identifiers_sha256": digest(identifiers),
        "answers_sha256": digest(answers),
        "ranks": ranks,
        "quality": sample.score_ranks(ranks) if archive else None,
        "ns": times,
    }


def summarize(blocks, synthetic_panel):
    savings = [(sum(a) - sum(b)) / sum(a) for a, b in blocks]
    rng = random.Random(301)  # noqa: S311 - bootstrap only
    samples = sorted(median(rng.choices(savings, k=8)) for _ in range(10000))
    arms = list(zip(*blocks, strict=True))
    percentiles = {
        f"p{p}": [median(sorted(b)[math.ceil(len(b) * p / 100) - 1] for b in arm) for arm in arms]
        for p in (50, 95, 99)
    }
    groups = {}
    if synthetic_panel:
        groups = {
            g: [median(sum(b[i::8]) for b in arm) for arm in arms] for i, g in enumerate(GROUPS)
        }
    guards = [percentiles["p95"]] + [groups[g] for g in ("common", "unseen") if g in groups]
    wins = sum(s > 0 for s in savings)
    return {
        "passed": median(savings) >= 0.2
        and wins >= 7
        and samples[249] > 0
        and all(10 * b <= 11 * a for a, b in guards),
        "wins": wins,
        "paired_savings": savings,
        "median_saving": median(savings),
        "ci95": [samples[249], samples[9749]],
        "median_percentiles_ns": percentiles,
        "median_group_totals_ns": groups,
    }


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    assert not git("status", "--porcelain", "--", "morgan_brain")
    return git("rev-parse", "HEAD")


def compare(roots, archive):
    heads = list(map(revision, roots))
    cpu = sorted(os.sched_getaffinity(0))
    assert len(cpu) == 1 and heads[0] != heads[1]
    command = [sys.executable, "-B", str(SCRIPT), "--block"]
    if archive:
        command.append(str(archive.resolve()))
    blocks = []
    reference = None
    for i in range(8):
        pair = {}
        for arm in (i % 2, 1 - i % 2):
            root = roots[arm]
            result = json.loads(
                subprocess.check_output(
                    command,
                    cwd=root,
                    env={**os.environ, "PYTHONPATH": str(root), "PYTHONHASHSEED": "0"},
                )
            )
            pair[arm] = result.pop("ns")
            if reference is None:
                reference = result
            assert result == reference, "Handbook inputs, rankings or responses changed"
        blocks.append([pair[0], pair[1]])
    assert heads == list(map(revision, roots))
    return {
        **reference,
        **summarize(blocks, not archive),
        "blocks_ns": blocks,
        "heads": heads,
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_affinity": cpu,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required for handbook corpus and equality checks")
    if sys.argv[1:2] == ["--block"]:
        print(json.dumps(asyncio.run(block(Path(sys.argv[2]) if len(sys.argv) > 2 else None))))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        stage = parser.add_mutually_exclusive_group(required=True)
        stage.add_argument("--dev", type=Path, metavar="ARGUANA_ZIP")
        stage.add_argument("--holdout", action="store_true")
        parser.add_argument("main", type=Path)
        parser.add_argument("candidate", type=Path)
        args = parser.parse_args()
        print(json.dumps(compare([args.main.resolve(), args.candidate.resolve()], args.dev)))
