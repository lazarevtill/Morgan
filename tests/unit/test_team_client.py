from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import cast

from morgan_brain.team_client import (
    SlackMemoryAccessDenied,
    SlackMemoryBridge,
    SlackSpaceRoute,
    TeamMemoryClient,
    TeamMemoryRequestError,
    VerifiedSlackContext,
)


class _FixtureServer(ThreadingHTTPServer):
    received: list[tuple[str, str | None, dict[str, object]]]
    redirect_url: str


class _FixtureHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        server = cast(_FixtureServer, self.server)
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        server.received.append((self.path, self.headers.get("Authorization"), body))
        if self.path == "/v1/spaces/redirect/remember":
            self.send_response(307)
            self.send_header("Location", server.redirect_url)
            self.end_headers()
            return
        if self.path == "/v1/spaces/denied/recall":
            self.send_response(403)
            payload = b"server-private error detail"
        elif self.path == "/v1/spaces/bounded/evidence":
            self.send_response(200)
            # A synthetic, bounded exact-evidence response can exceed the ordinary recall budget.
            payload = json.dumps({"records": [{"text": "x" * 70000} for _ in range(32)]}).encode()
        elif self.path == "/v1/spaces/malformed/recall":
            self.send_response(200)
            payload = b"not JSON"
        else:
            self.send_response(200)
            space = self.path.split("/")[3]
            payload = json.dumps(
                {"memory_id": "synthetic", "space": space}
                if "text" in body
                else {"memories": [], "space": space}
            ).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        server = cast(_FixtureServer, self.server)
        server.received.append((self.path, self.headers.get("Authorization"), {}))
        payload = b'{"agent": "local", "spaces": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args: object) -> None:
        pass


class TeamClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _FixtureServer(("127.0.0.1", 0), _FixtureHandler)
        self.server.received = []
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.server.redirect_url = f"{self.url}/v1/spaces/redirect-target/remember"
        self.client = TeamMemoryClient(self.url, "fixture-token")

    def test_evidence_has_a_separate_bounded_response_budget(self) -> None:
        found = self.client.evidence("bounded", [str(i) for i in range(32)])
        records = found["records"]
        assert isinstance(records, list)
        self.assertEqual(len(records), 32)

    def test_local_write_and_recall_preserve_scope_and_utf8(self) -> None:
        self.assertEqual(
            self.client.remember("alpha", "Пилот"),
            {"memory_id": "synthetic", "space": "alpha"},
        )
        self.assertEqual(
            self.client.recall("alpha", "Кто?", limit=2), {"memories": [], "space": "alpha"}
        )
        self.assertEqual(
            self.server.received,
            [
                ("/v1/spaces/alpha/remember", "Bearer fixture-token", {"text": "Пилот"}),
                ("/v1/spaces/alpha/recall", "Bearer fixture-token", {"query": "Кто?", "limit": 2}),
            ],
        )

    def test_slack_routes_only_trusted_context_and_provisioned_user(self) -> None:
        routes = {
            ("T1", "C1"): SlackSpaceRoute("alpha", frozenset({"U1"})),
            ("T2", "C1"): SlackSpaceRoute("beta", frozenset({"U2"})),
            ("T1", "C2"): SlackSpaceRoute("empty", frozenset()),
        }
        bridge = SlackMemoryBridge(self.client, routes)
        self.assertEqual(
            bridge.remember(VerifiedSlackContext("T1", "C1", "U1"), "store beta literally"),
            {"memory_id": "synthetic", "space": "alpha"},
        )
        self.assertEqual(
            bridge.recall(VerifiedSlackContext("T2", "C1", "U2"), "find alpha literally"),
            {"memories": [], "space": "beta"},
        )
        routes[("T1", "C1")] = SlackSpaceRoute("beta", frozenset({"U3"}))
        for context in (
            VerifiedSlackContext("T2", "C1", "U1"),
            VerifiedSlackContext("T1", "C2", "U1"),
            VerifiedSlackContext("T1", "C1", "U3"),
            VerifiedSlackContext("T1", "C3", "U1"),
            VerifiedSlackContext("T1", "C1", ""),
        ):
            with self.subTest(context=context), self.assertRaises(SlackMemoryAccessDenied):
                bridge.recall(context, "synthetic")
        self.assertEqual(
            [path for path, _, _ in self.server.received],
            ["/v1/spaces/alpha/remember", "/v1/spaces/beta/recall"],
        )

    def test_refused_redirect_does_not_send_a_second_request(self) -> None:
        with self.assertRaises(TeamMemoryRequestError) as exc:
            self.client.remember("redirect", "synthetic")
        self.assertEqual(exc.exception.status, 307)
        self.assertEqual(
            [path for path, _, _ in self.server.received], ["/v1/spaces/redirect/remember"]
        )

    def test_errors_do_not_return_raw_body(self) -> None:
        with self.assertRaises(TeamMemoryRequestError) as exc:
            self.client.recall("denied", "synthetic")
        self.assertEqual(str(exc.exception), "Team memory server returned HTTP 403.")
        self.assertEqual(exc.exception.status, 403)
        with self.assertRaisesRegex(TeamMemoryRequestError, "invalid JSON"):
            self.client.recall("malformed", "synthetic")

    def test_rejects_unintended_origins_and_invalid_space(self) -> None:
        for url in (
            "http://team.invalid",
            "file:///etc/hosts",
            "https://username:password@team.invalid",
            "https://team.invalid/prefix",
            "https://team.invalid#",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                TeamMemoryClient(url, "fixture-token")
        with self.assertRaises(ValueError):
            self.client.recall("non-space/path", "synthetic")
        with self.assertRaises(ValueError):
            self.client.remember("alpha", "a" * 65_536)
        self.assertEqual(self.server.received, [])

    def test_a_slack_correction_and_past_recall_keep_the_routed_space(self) -> None:
        context = VerifiedSlackContext("T1", "C1", "U1")
        bridge = SlackMemoryBridge(
            self.client, {("T1", "C1"): SlackSpaceRoute("alpha", frozenset({"U1"}))}
        )
        bridge.remember(context, "10 s", revises=["old"])
        bridge.recall(context, "timeout", as_of="2026-12-01T00:00:00Z")
        self.assertEqual(
            [(path, body) for path, _, body in self.server.received],
            [
                ("/v1/spaces/alpha/remember", {"text": "10 s", "revises": ["old"]}),
                (
                    "/v1/spaces/alpha/recall",
                    {"query": "timeout", "as_of": "2026-12-01T00:00:00Z"},
                ),
            ],
        )

    def test_cli_corrects_reads_the_past_and_lists_spaces(self) -> None:
        def run(*args: str) -> subprocess.CompletedProcess[bytes]:
            return subprocess.run(
                [sys.executable, "-m", "morgan_brain.team_client", *args],
                env={**os.environ, "MORGAN_TEAM_URL": self.url, "MORGAN_TEAM_TOKEN": "token"},
                input=b"text",
                capture_output=True,
                timeout=15,
            )

        run("--space", "alpha", "remember", "--revises", "a", "--revises", "b")
        run("--space", "alpha", "recall", "--as-of", "2026-12-01T00:00:00Z")
        listed = run("spaces")
        self.assertEqual(json.loads(listed.stdout), {"agent": "local", "spaces": []})
        self.assertEqual(run("recall").returncode, 2)
        self.assertEqual(
            [(path, body) for path, _, body in self.server.received],
            [
                ("/v1/spaces/alpha/remember", {"text": "text", "revises": ["a", "b"]}),
                ("/v1/spaces/alpha/recall", {"query": "text", "as_of": "2026-12-01T00:00:00Z"}),
                ("/v1/spaces", {}),
            ],
        )

    def test_local_cli_uses_env_and_stdin(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "morgan_brain.team_client", "--space", "alpha", "remember"],
            env={**os.environ, "MORGAN_TEAM_URL": self.url, "MORGAN_TEAM_TOKEN": "local-token"},
            input="Пилот".encode(),
            capture_output=True,
            check=True,
            timeout=5,
        )
        self.assertEqual(json.loads(result.stdout), {"memory_id": "synthetic", "space": "alpha"})
        self.assertEqual(result.stderr, b"")
        self.assertEqual(
            self.server.received,
            [("/v1/spaces/alpha/remember", "Bearer local-token", {"text": "Пилот"})],
        )
