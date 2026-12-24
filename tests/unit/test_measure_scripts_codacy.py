"""Synthetic checks for the benchmark and image contract; no network or container startup."""

import json
import os
import struct
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from scripts import measure_partition_key as partition
from scripts import measure_repeat_distribution as repeat


def test_partition_queries_and_cli(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    conn = partition.connect(source)
    conn.execute(
        "CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[2] distance_metric=cosine,"
        "user_id TEXT,project TEXT)"
    )
    rows = [
        (1, struct.pack("2f", 1, 0), "synthetic", "p1"),
        (2, struct.pack("2f", 0, 1), "synthetic", "p2"),
    ]
    conn.executemany(
        "INSERT INTO vec_items(rowid,embedding,user_id,project) VALUES (?,?,?,?)", rows
    )
    conn.commit()
    query = partition.sample_queries(conn, 1)[0]
    with pytest.raises(ValueError, match="unknown vector table"):
        partition.query_once(conn, "unknown", query, 1, scoped_to_project=True)
    conn.close()
    before = source.read_bytes()
    result = tmp_path / "result.json"
    subprocess.run(
        [
            sys.executable,
            "scripts/measure_partition_key.py",
            "--db",
            str(source),
            "--queries",
            "2",
            "--k",
            "1",
            "--runs",
            "1",
            "--synthetic-projects",
            "2",
            "--results-json",
            str(result),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    assert source.read_bytes() == before
    payload = json.loads(result.read_text())
    assert len(payload["runs"]) == 2
    assert all(run["id_set_mismatches"] == 0 for run in payload["runs"])


async def test_repeat_round_robin_order(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        calls.append(texts)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(t)]}
                    for i, t in reversed(list(enumerate(texts)))
                ]
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        repeat.httpx, "AsyncClient", lambda: original(transport=httpx.MockTransport(handler))
    )
    endpoint = repeat.Endpoint(
        "https://fixture.invalid", "https://fixture.invalid/ps", "fixture", {}, 1, timedelta(), 0
    )
    vectors, elapsed = await repeat.embed_condition(
        endpoint,
        ["1", "2", "3", "4", "5"],
        repeat.Condition(2, "warm", 2),
        repeat.ColdState(),
    )
    assert vectors == [[1.0], [2.0], [3.0], [4.0], [5.0]]
    assert sorted(calls) == [["1", "2"], ["3", "4"], ["5"]]
    assert elapsed >= 0


def test_container_default_is_unprivileged() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    # Static configuration check only: the Docker runtime is not exercised here.
    assert "USER 10001:10001" in dockerfile
    assert "install -d -o 10001 -g 10001 -m 0750 /app/data" in dockerfile
    assert dockerfile.index("USER 10001:10001") < dockerfile.index("CMD [")
    assert not any(line.lstrip().startswith("user:") for line in compose.splitlines())
    assert os.path.isfile("docs/WIRING.md")
