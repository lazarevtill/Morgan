"""Run the frozen handbook request comparison on one pinned CPU and two clean checkouts."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import secrets
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import httpx
import structlog

SCRIPT = Path(__file__).resolve()
SOURCE = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
HEADS = ["6293b51420f7e36554d40e276e5dc9274c2d8455", "51b47c28ef18720845bcb1a67bb17ebd9e489aec"]


def digest(value):
    return hashlib.sha256(
        value if isinstance(value, bytes) else json.dumps(value).encode()
    ).hexdigest()


def label(kind, name):
    return digest(f"morgan-I-{kind}/{name}".encode())


def inputs(path, dev):
    raw = path.read_bytes()
    assert len(raw) == 4370528 and digest(raw) == SOURCE
    articles = json.loads(raw)["data"]
    paragraphs = [p for a in articles for p in a["paragraphs"]]
    assert (len(articles), len(paragraphs)) == (35, 1204)
    ids = {id(p): i for i, p in enumerate(paragraphs)}
    ordered = sorted(articles, key=lambda a: label("article", a["title"]))
    probes = []
    for article in ordered[:10] if dev else ordered[10:]:
        key = label("article", article["title"])
        pool = [(q, ids[id(p)]) for p in article["paragraphs"] for q in p["qas"]]
        pool.sort(key=lambda item: label("v1", item[0]["id"]))
        used = set()
        for i in range(8):
            question, pid = next(
                (q, p) for q, p in pool if q["is_impossible"] == bool(i % 2) and p not in used
            )
            used.add(pid)
            spans = []
            for answer in question["answers"]:
                start = answer["answer_start"]
                end = start + len(answer["text"])
                assert paragraphs[pid]["context"][start:end] == answer["text"]
                spans.append((start, end))
            assert bool(spans) != question["is_impossible"]
            probes.append((question["id"], key, pid, spans, question["question"]))
    probes.sort(key=lambda q: label("order", q[0]))
    assert len({q[0] for q in probes}) == (80 if dev else 200)
    ordered_ids = digest("".join(q[0] for q in probes).encode())
    if dev:
        assert ordered_ids == "f171b8438ff209b84d8da42f3533c3185939df47fcd65630c6bde19ca6186fdb"
    return paragraphs, probes, ordered_ids


def git(root, *args):
    env = {"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "Morgan"
        env[f"GIT_{role}_EMAIL"] = "fixture@example.test"
        env[f"GIT_{role}_DATE"] = "2026-12-01T00:00:00Z"
    return subprocess.check_output(["git", *args], cwd=root, env=env, text=True).strip()


def snapshot(root, paragraphs):
    files, offsets, expected = {}, [], []
    name, size, line = "", 0, 1
    for pid, paragraph in enumerate(paragraphs):
        text = paragraph["context"].replace("\r", " ").replace("\n", " ")
        start = 0
        while start < len(text):
            end = min(start + 1100, len(text))
            if end < len(text):
                while end > start and not text[end - 1].isspace():
                    end -= 1
            assert end > start
            piece = "## ...\n" + text[start:end]
            width = len(piece.encode()) + 1
            if not name or size + width > 60 * 1024:
                name, size, line = f"p{len(files):03}.md", 0, 1
                files[name] = ""
            files[name] += piece + "\n"
            expected.append((name, line, piece))
            offsets.append((pid, start, end))
            start, size, line = end, size + width, line + 2
    assert len(files) == 17 and len(expected) == 1378
    repo = root / "snapshot"
    repo.mkdir()
    git(repo, "init", "-q", "--template=", "--object-format=sha1")
    for name, text in files.items():
        (repo / name).write_bytes(text.encode())
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "morgan-I")
    source = {
        "name": "public",
        "checkout": str(repo),
        "commit": git(repo, "rev-parse", "HEAD"),
        "files": list(files),
    }
    assert source["commit"] == "599ab7c0b07d3b25a35bc6de3835daaea8aff19e"
    return source, offsets, expected, digest(files)


async def requests(root, source, expected, probes):
    from morgan_brain.surfaces import team_memory, team_models
    from morgan_brain.team_handbook import Chunk

    path, deny = root / "team.json", root / "deny.json"
    names = {s: "MORGAN_TEAM_KEY_" + s.upper() for s in ("alpha", "beta")}
    env = {key: secrets.token_urlsafe(32) for key in names.values()}
    config = {
        "version": 1,
        "data_dir": str(root / "store"),
        "spaces": list(names),
        "agents": {s: {"token_env": key, "grants": {s: ["read"]}} for s, key in names.items()},
        "handbooks": {"alpha": [source]},
        "handbook_embedding": {"endpoint": "http://127.0.0.1:1/v1", "model": "offline"},
    }
    path.write_text(json.dumps(config))
    deny.touch(mode=0o600)
    deny.write_text('{"version":1,"revoked_agents":[]}')
    offline = Mock(embed_batch=AsyncMock(side_effect=TimeoutError))
    with patch.object(team_models, "_handbook_embedder", return_value=offline):
        service = team_memory.TeamMemory.from_file(path, env)
        chunks = service.handbooks["alpha"].chunks
        assert chunks == tuple(
            Chunk("public", source["commit"], name, "...", line, line + 1, piece)
            for name, line, piece in expected
        )
        app = team_memory.build_team_app(service, revocations=deny)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://team") as client:

            async def post(text, agent="alpha", space="alpha"):
                return await client.post(
                    f"/v1/spaces/{space}/recall",
                    json={"query": text, "limit": 8},
                    headers={"Authorization": f"Bearer {env[names[agent]]}"},
                )

            denied = await post(probes[0][-1], "beta")
            assert denied.status_code == 403 and denied.json() == {"error": "space_access_denied"}
            other = await post(probes[0][-1], "beta", "beta")
            assert other.status_code == 200 and other.json() == {"space": "beta", "memories": []}
            assert not offline.mock_calls
            for *_, text in probes[:8]:
                warm = await post(text)
                assert warm.status_code == 200 and warm.json()["handbook"]["mode"] == "lexical_only"
            offline.embed_batch.assert_awaited_once()
            times, responses = [], []
            for *_, text in probes:
                start = time.perf_counter_ns()
                response = await post(text)
                times.append(time.perf_counter_ns() - start)
                responses.append(response)
            deny.write_text('{"version":1,"revoked_agents":["alpha"]}')
            assert await app.state.reload(path, env)
            revoked = await post(probes[0][-1])
            assert revoked.status_code == 401 and revoked.json() == {
                "error": "authentication_required"
            }
            assert len(offline.mock_calls) == 1
    return chunks, responses, times


def recover(indices, offsets, pid, spans):
    rank, covered = 0, False
    for place, i in enumerate(indices, 1):
        target, start, end = offsets[i]
        if target == pid:
            rank = rank or place
            covered |= any(start <= a and b <= end for a, b in spans)
    return rank, covered, len(indices)


def score(chunks, responses, offsets, probes):
    from morgan_brain.memory.store.fts import to_match_query

    locations = {(c.path, c.first_line): i for i, c in enumerate(chunks)}
    rows, times, reference = [], [], []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(text, tokenize='unicode61 remove_diacritics 2')"
        )
        db.executemany("INSERT INTO docs VALUES (?)", [(c.searchable,) for c in chunks])
        db.commit()
        for (qid, article, pid, spans, text), reply in zip(probes, responses, strict=True):
            assert reply.status_code == 200
            data = reply.json()
            hits = data["handbook"]["matches"]
            ids = [locations[h["path"], h["first_line"]] for h in hits]
            assert len(ids) <= 8 and len(set(ids)) == len(ids)
            assert data == {
                "space": "alpha",
                "memories": [],
                "handbook": {"mode": "lexical_only", "matches": [chunks[i].payload() for i in ids]},
            }
            start = time.perf_counter_ns()
            fts = [
                r[0]
                for r in db.execute(
                    "SELECT rowid - 1 FROM docs WHERE docs MATCH ? ORDER BY rank, rowid LIMIT 8",
                    (to_match_query(text),),
                )
            ]
            times.append(time.perf_counter_ns() - start)
            reference.append(fts)
            rows.append(
                {
                    "id": qid,
                    "article": article,
                    "answerable": bool(spans),
                    "morgan": recover(ids, offsets, pid, spans),
                    "fts": recover(fts, offsets, pid, spans),
                    "empty": (0, False, 0),
                }
            )
    return rows, times, digest(reference)


def block(data, dev):
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    paragraphs, probes, ordered_ids = inputs(data, dev)
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        os.environ.update(
            HOME=str(root), XDG_CONFIG_HOME=str(root), MORGAN_DATA_DIR=str(root / "local")
        )
        source, offsets, expected, snapshot_hash = snapshot(root, paragraphs)
        chunks, replies, times = asyncio.run(requests(root, source, expected, probes))
        rows, fts, fts_hash = score(chunks, replies, offsets, probes)
    for name, mod in sys.modules.items():
        if name.startswith("morgan_brain."):
            assert Path(mod.__file__).resolve().is_relative_to(Path.cwd())
    return {
        "ns": times,
        "fts_ns": fts,
        "rows": rows,
        "snapshot_sha256": snapshot_hash,
        "files": source["files"],
        "commit": source["commit"],
        "sections": len(chunks),
        "queries_sha256": digest(probes),
        "ordered_ids_sha256": ordered_ids,
        "offsets_sha256": digest(offsets),
        "fts_sha256": fts_hash,
        "response_sha256": digest([digest(r.content) for r in replies]),
        "controls": {
            "denied": 403,
            "other": 200,
            "revoked": 401,
            "warm_failures": 1,
            "timed_calls": 0,
        },
    }


def interval(values, statistic):
    rng = random.Random(301)  # noqa: S311 - bootstrap only
    draws = sorted(statistic(rng.choices(values, k=len(values))) for _ in range(10000))
    return [draws[249], draws[9749]]


def metrics(rows):
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    result = {"answerable": len(yes), "impossible": len(no)}
    for arm in ("empty", "fts", "morgan"):
        ranks = [r[arm][0] for r in yes]
        result[arm] = {
            "recall@1": mean(p == 1 for p in ranks),
            "recall@8": mean(bool(p) for p in ranks),
            "mrr@8": mean(1 / p if p else 0 for p in ranks),
            "ndcg@8": mean(1 / math.log2(1 + p) if p else 0 for p in ranks),
            "span@8": mean(r[arm][1] for r in yes),
            "impossible_nonempty": sum(bool(r[arm][2]) for r in no),
            "impossible_designated": sum(bool(r[arm][0]) for r in no),
        }
    changes = [
        mean(bool(r["morgan"][0]) - bool(r["fts"][0]) for r in yes if r["article"] == article)
        for article in sorted({r["article"] for r in yes})
    ]
    result["recall@8_delta"] = {"mean": mean(changes), "article_ci95": interval(changes, mean)}
    return result


def compare(roots, data, prior):
    def verify():
        for root, head in zip(roots, HEADS, strict=True):
            assert git(root, "rev-parse", "HEAD") == head and not git(root, "status", "--porcelain")

    verify()
    blocks, reference = [], None
    command = [sys.executable, "-B", str(SCRIPT), "--block", str(data)]
    command += ["--holdout", str(prior.resolve())] if prior else ["--dev"]
    for i in range(8):
        pair = {}
        for j in (i % 2, 1 - i % 2):
            raw = subprocess.check_output(
                command,
                cwd=roots[j],
                env={**os.environ, "PYTHONPATH": str(roots[j]), "PYTHONHASHSEED": "0"},
            )
            row = json.loads(raw)
            pair[j] = [row.pop("ns"), row.pop("fts_ns")]
            if reference is None:
                reference = row
            assert reference == row, "Inputs, results, or integrity controls changed"
        blocks.append([pair[0][0], pair[1][0], pair[0][1], pair[1][1]])
    verify()
    savings = [1 - sum(b) / sum(a) for a, b, *_ in blocks]
    wins = sum(v > 0 for v in savings)
    bounds = interval(savings, median)
    quantiles = {
        f"p{p}": [
            median(sorted(b)[math.ceil(len(b) * p / 100) - 1] for b in arm)
            for arm in zip(*blocks, strict=True)
        ]
        for p in (50, 95, 99)
    }
    return {
        **reference,
        "quality": metrics(reference["rows"]),
        "heads": HEADS,
        "stage": "holdout" if prior else "dev",
        "data_sha256": SOURCE,
        "runner_sha256": digest(SCRIPT.read_bytes()),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "cpu": os.sched_getaffinity(0).pop(),
        "block_order": ["control", "candidate", "fts_control", "fts_candidate"],
        "outcome_fields": ["first_rank_or_zero", "full_span", "hit_count"],
        "blocks_ns": blocks,
        "median_percentiles_ns": quantiles,
        "paired_savings": savings,
        "median_saving": median(savings),
        "wins": wins,
        "ci95": bounds,
        "passed": median(savings) >= 0.2
        and wins >= 7
        and bounds[0] > 0
        and 10 * quantiles["p95"][1] <= 11 * quantiles["p95"][0],
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required")
    assert len(os.sched_getaffinity(0)) == 1
    parser = argparse.ArgumentParser(description=__doc__)
    panel = parser.add_mutually_exclusive_group(required=True)
    panel.add_argument("--dev", action="store_true")
    panel.add_argument("--holdout", type=Path, metavar="PASSED_DEV_RECEIPT")
    parser.add_argument("--block", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("data", type=Path)
    parser.add_argument("roots", type=Path, nargs="*")
    args = parser.parse_args()
    if args.holdout:
        prior = json.loads(args.holdout.read_bytes())
        assert prior["stage"] == "dev" and prior["passed"] and prior["heads"] == HEADS
        assert prior["runner_sha256"] == digest(SCRIPT.read_bytes())
    if args.block:
        assert os.environ["PYTHONHASHSEED"] == "0" and git(Path.cwd(), "rev-parse", "HEAD") in HEADS
        print(json.dumps(block(args.data, args.dev)))
    else:
        if len(args.roots) != 2:
            parser.error("Supply control and candidate checkouts")
        print(
            json.dumps(
                compare([r.resolve() for r in args.roots], args.data.resolve(), args.holdout)
            )
        )
