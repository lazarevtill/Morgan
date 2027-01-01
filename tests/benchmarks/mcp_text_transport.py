"""Exercise personal MCP on native stdio and an in-process HTTP app, with no listener."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp_text import AT, FOREIGN, Fixture, check, compact, unique, verify_environment
from pydantic_core import to_json
from starlette.testclient import TestClient

from morgan_brain.logging_setup import configure_logging
from morgan_brain.surfaces.mcp_server import _BearerAuthMiddleware, build_server

VERSION = "2025-11-25"


def frames(f):
    yield (
        "initialize",
        {
            "protocolVersion": VERSION,
            "capabilities": {},
            "clientInfo": {"name": "fixture", "version": "1"},
        },
    )
    yield "notifications/initialized", {}
    yield "tools/list", {}
    for name, size, args in f.cases():
        if size == 1:
            args["project"] = f.project
            if name != "facts":
                args["effective_at"] = AT
            yield "tools/call", {"name": name, "arguments": args}
    yield "tools/call", {"name": "facts", "arguments": {"limit": 201}}
    yield "tools/call", {"name": "recall", "arguments": {}}


async def stdio(requests):
    pipe = asyncio.subprocess.PIPE
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-m",
        "morgan_brain.surfaces.mcp_server",
        "--transport",
        "stdio",
        stdin=pipe,
        stdout=pipe,
        stderr=asyncio.subprocess.DEVNULL,
    )
    replies = []
    try:
        for request in requests:
            process.stdin.write(to_json(request) + b"\n")
            await process.stdin.drain()
            if "id" in request:
                line = await asyncio.wait_for(process.stdout.readline(), 10)
                replies.append(json.loads(line, object_pairs_hook=unique))
        tail, _ = await asyncio.wait_for(process.communicate(), 10)
        check(not tail and process.returncode == 0, "Unexpected stdout or exit")
        return replies
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


def http(requests):
    server = build_server()
    app = server.mcp.streamable_http_app()
    app.add_middleware(_BearerAuthMiddleware, settings=server.settings)
    with TestClient(app, base_url="http://127.0.0.1:8090") as client:
        client.headers["Accept"] = "application/json, text/event-stream"
        denied = client.post("/mcp", json=requests[0])
        check(denied.status_code == 401 and FOREIGN not in denied.text, "Wrong refusal")
        client.headers["Authorization"] = "Bearer " + server.settings.api_key
        replies = []
        for request in requests:
            response = client.post("/mcp", json=request)
            response.raise_for_status()
            if request["method"] == "initialize":
                client.headers["Mcp-Session-Id"] = response.headers["mcp-session-id"]
                client.headers["MCP-Protocol-Version"] = VERSION
            if "id" in request:
                lines = [
                    line[6:] for line in response.text.splitlines() if line.startswith("data: ")
                ]
                check(len(lines) == 1, "Expected one SSE reply")
                replies.append(json.loads(lines[0], object_pairs_hook=unique))
        return replies


def check_replies(f, requests, replies, expect_compact):
    ids = [r["id"] for r in requests if "id" in r]
    check([r.get("id") for r in replies] == ids, "Wrong reply IDs")
    check(FOREIGN not in compact(replies), "Foreign evidence")
    check(all(r["jsonrpc"] == "2.0" for r in replies), "Wrong protocol")
    init, listing, *calls = [r["result"] for r in replies]
    check(init["protocolVersion"] == VERSION and len(listing["tools"]) == 7, "Discovery")
    checks = [case for case in f.cases() if case[1] == 1]
    for (name, size, args), result in zip(checks, calls[:-2], strict=True):
        obj = result["structuredContent"]
        f.verify(name, size, args, obj)
        check(result["isError"] is False and len(result["content"]) == 1, "Read error")
        block = result["content"][0]
        expected = to_json(obj, indent=None if expect_compact else 2).decode()
        check(block["type"] == "text" and block["text"] == expected, "Wrong text")
        block["text"] = to_json(obj).decode()
    check(all(r["isError"] and "structuredContent" not in r for r in calls[-2:]), "Missing error")
    return hashlib.sha256(to_json(replies)).hexdigest()


async def main(head, expect_compact):
    configure_logging(logging.CRITICAL)
    verify_environment(head)
    for key in list(os.environ):
        if key.startswith(("MORGAN_", "FASTMCP_")):
            del os.environ[key]
    fixture = Fixture(137, 15)
    requests = []
    for i, (method, params) in enumerate(frames(fixture)):
        request = {"jsonrpc": "2.0", "method": method, "params": params}
        if not method.startswith("notifications/"):
            request["id"] = i
        requests.append(request)
    with TemporaryDirectory() as tmp, chdir(tmp):
        for key in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "MORGAN_DATA_DIR"):
            os.environ[key] = tmp
        os.environ.update(
            MORGAN_EMBEDDING_BACKEND="none",
            MORGAN_EMBEDDING_DIM="16",
            MORGAN_OWNER_USER_ID=fixture.owner,
            MORGAN_API_KEY="transport-fixture",
        )
        db = Path(tmp) / "morgan.db"
        await fixture.seed(db)
        before = db.read_bytes()
        pipes = check_replies(fixture, requests, await stdio(requests), expect_compact)
        http_digest = check_replies(
            fixture, requests, await asyncio.to_thread(http, requests), expect_compact
        )
        check(pipes == http_digest, "Transport replies differ")
        wal = db.with_name("morgan.db-wal")
        check(
            before == db.read_bytes() and (not wal.exists() or not wal.stat().st_size),
            "Read changed the database",
        )
    verify_environment(head)
    print(compact({"head": head, "stdio": pipes, "http": http_digest}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.head, args.compact))
