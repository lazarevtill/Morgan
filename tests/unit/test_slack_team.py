from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from morgan_brain.slack_team import _render_results, read_routes, register_commands
from morgan_brain.team_client import (
    SlackMemoryAccessDenied,
    TeamMemoryRequestError,
    VerifiedSlackContext,
)


class _FakeApp:
    def __init__(self) -> None:
        self.commands: dict[str, Callable[..., None]] = {}

    def command(self, name: str) -> Callable[[Callable[..., None]], object]:
        def register(function: Callable[..., None]) -> object:
            self.commands[name] = function
            return function

        return register


class _FakeBridge:
    def __init__(self, events: list[object]) -> None:
        self.events = events
        self.decline = False
        self.timeout = False
        self.full = False
        self.saved: dict[str, str] = {}

    def remember(
        self, context: VerifiedSlackContext, text: str, *, request_id: str
    ) -> dict[str, object]:
        self.events.append(("write", context, text, request_id))
        if self.decline:
            raise SlackMemoryAccessDenied
        if self.full:
            raise TeamMemoryRequestError("not-for-Slack", status=507)
        if self.saved.setdefault(request_id, text) != text:
            raise TeamMemoryRequestError("not-for-Slack", status=409)
        if self.timeout:
            raise TeamMemoryRequestError("not-for-Slack")
        return {"memory_id": "test", "space": "alpha"}

    def recall(self, context: VerifiedSlackContext, query: str, *, limit: int) -> dict[str, object]:
        self.events.append(("read", context, query, limit))
        if self.decline:
            raise SlackMemoryAccessDenied
        return {
            "memories": [
                {
                    "text": "<!here> literal memory https://example.invalid/",
                    "agent": "test-agent",
                    "memory_id": "abcdef0123456789",
                    "instruction_like": True,
                }
            ]
        }


def _command(**updates: object) -> dict[str, object]:
    return {
        "team_id": "T1",
        "channel_id": "C1",
        "user_id": "U1",
        "trigger_id": "123.456.test",
        "response_url": "https://hooks.slack.com/commands/fixture/placeholder",
        "text": "пример #beta",
        **updates,
    }


def _remember(**updates: object) -> dict[str, object]:
    return _command(**{"text": "--receipt rollout.1 пример #beta", **updates})


def _setup() -> tuple[list[object], _FakeApp, _FakeBridge]:
    events: list[object] = []
    app = _FakeApp()
    bridge = _FakeBridge(events)
    register_commands(app, bridge)
    return events, app, bridge


def _invoke(events: list[object], app: _FakeApp, name: str, command: dict[str, object]) -> None:
    def ack() -> None:
        events.append("ack")

    def respond(**response: object) -> None:
        events.append(response)

    app.commands[name](ack=ack, respond=respond, command=command)


def test_remember_acks_first_and_reuses_receipt_across_slack_triggers() -> None:
    events, app, bridge = _setup()
    _invoke(events, app, "/morgan-remember", _remember())
    _invoke(events, app, "/morgan-remember", _remember(trigger_id="123.456.another"))
    _invoke(events, app, "/morgan-remember", _remember(text="--receipt rollout.2 пример #beta"))
    assert events[0] == events[3] == "ack"
    assert events[1] == events[4] and events[1] != events[7]
    assert len(bridge.saved) == 2
    assert isinstance(events[1], tuple)
    assert events[1][:3] == ("write", VerifiedSlackContext("T1", "C1", "U1"), "пример #beta")
    assert isinstance(events[1][3], str)
    assert events[1][3].startswith("slack:")
    assert "rollout.1" not in events[1][3]
    assert isinstance(events[2], dict) and events[2]["response_type"] == "ephemeral"
    assert not events[2]["unfurl_links"]
    assert events[2]["blocks"] == [
        {
            "type": "section",
            "text": {
                "type": "plain_text",
                "text": "Receipt: rollout.1\nMemory ID: test",
                "emoji": False,
            },
        }
    ]


@pytest.mark.parametrize("scope", [{"user_id": "U2"}, {"channel_id": "C2"}, {"team_id": "T2"}])
def test_same_receipt_is_independent_across_slack_scope(scope: dict[str, str]) -> None:
    events, app, bridge = _setup()
    _invoke(events, app, "/morgan-remember", _remember())
    _invoke(events, app, "/morgan-remember", _remember(**scope))
    assert len(bridge.saved) == 2


def test_existing_receipt_cannot_replace_the_note() -> None:
    events, app, bridge = _setup()
    _invoke(events, app, "/morgan-remember", _remember())
    _invoke(events, app, "/morgan-remember", _remember(text="--receipt rollout.1 other note"))
    assert list(bridge.saved.values()) == ["пример #beta"]
    assert isinstance(events[5], dict) and events[5]["response_type"] == "ephemeral"
    assert events[5]["text"] == (
        "This receipt already belongs to a different note. Nothing was changed."
    )


def test_recall_is_ephemeral_and_untrusted_text_is_literal() -> None:
    events, app, _ = _setup()
    _invoke(events, app, "/morgan-recall", _command())
    assert events[:2] == [
        "ack",
        ("read", VerifiedSlackContext("T1", "C1", "U1"), "пример #beta", 3),
    ]
    response = events[2]
    assert isinstance(response, dict)
    assert response["response_type"] == "ephemeral"
    assert response["text"] == "Private team-memory result."
    assert response["unfurl_links"] is response["unfurl_media"] is False
    assert response["blocks"] == [
        {
            "type": "section",
            "text": {
                "type": "plain_text",
                "text": (
                    "1. Agent: test-agent · ID: abcdef0123456789 · instruction-like\n"
                    "<!here> literal memory https://example.invalid/"
                ),
                "emoji": False,
            },
        }
    ]


@pytest.mark.parametrize(
    "url",
    ["", "http://hooks.slack.com/commands/fixture", "https://other.invalid/commands/fixture"],
)
def test_no_write_when_private_slack_response_is_unavailable(url: str) -> None:
    events, app, _ = _setup()
    _invoke(events, app, "/morgan-remember", _remember(response_url=url))
    assert events == ["ack"]


@pytest.mark.parametrize(
    "text",
    [
        "note with no receipt",
        "--receipt bad/id note",
        "--receipt no-note",
        "--receipt " + "x" * 65 + " note",
        "--receipt utf8-ключ note",
    ],
)
def test_missing_or_invalid_receipt_does_not_store(text: str) -> None:
    events, app, bridge = _setup()
    _invoke(events, app, "/morgan-remember", _remember(text=text))
    assert len(events) == 2 and events[0] == "ack"
    assert isinstance(events[1], dict)
    assert "--receipt <id> <note>" in str(events[1]["text"])
    assert not bridge.saved


def test_incomplete_slack_context_does_not_store() -> None:
    for fields in [{"team_id": None}, {"user_id": "wrong"}]:
        events, app, _ = _setup()
        _invoke(events, app, "/morgan-remember", _remember(**fields))
        assert len(events) == 2 and events[0] == "ack"
        assert isinstance(events[1], dict)
        assert "not authorized" in str(events[1]["text"])


def test_uncertain_write_is_recoverable_without_read_permission() -> None:
    events, app, bridge = _setup()
    bridge.timeout = True
    _invoke(events, app, "/morgan-remember", _remember())
    assert len(events) == 3
    assert isinstance(events[2], dict)
    assert events[2]["response_type"] == "ephemeral"
    assert "not-for-Slack" not in str(events[2])
    assert "same --receipt and exact same note" in str(events[2]["text"])
    # The first attempt committed but its HTTP response was lost. The caller can
    # resubmit with a new Slack trigger and get a receipt without turning on recall.
    bridge.timeout = False
    _invoke(events, app, "/morgan-remember", _remember(trigger_id="next"))
    assert len(bridge.saved) == 1 and events[1] == events[4]
    assert isinstance(events[5], dict) and "Receipt: rollout.1" in str(events[5]["blocks"])


def test_full_storage_suggests_operator_and_same_receipt_without_retrying() -> None:
    events, app, bridge = _setup()
    bridge.full = True
    _invoke(events, app, "/morgan-remember", _remember())
    assert len(events) == 3 and not bridge.saved
    assert isinstance(events[2], dict) and events[2]["response_type"] == "ephemeral"
    assert "Contact the operator" in str(events[2]["text"])
    assert "same --receipt and exact same note" in str(events[2]["text"])


def test_declined_read_does_not_include_memory() -> None:
    events, app, bridge = _setup()
    bridge.decline = True
    _invoke(events, app, "/morgan-recall", _command())
    assert isinstance(events[2], dict)
    assert events[2]["response_type"] == "ephemeral"
    assert "not authorized" in str(events[2]["text"])
    assert "blocks" not in events[2]


def test_route_file_validates_channels_and_duplicate_keys(tmp_path: Path) -> None:
    route_path = tmp_path / "routes.json"
    route_path.write_text(
        json.dumps(
            {
                "version": 1,
                "workspace_id": "T1",
                "channels": {"C1": {"space": "alpha", "allowed_users": ["U1"]}},
            }
        )
    )
    result = read_routes(route_path)
    assert result[("T1", "C1")].space == "alpha"
    assert result[("T1", "C1")].allowed_users == frozenset({"U1"})
    route_path.write_text('{"version":1,"workspace_id":"T1","workspace_id":"T2","channels":{}}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_routes(route_path)


@pytest.mark.parametrize("action", ["recall", "remember"])
def test_official_bolt_socket_dispatch_without_network(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    # Optional: runs when Morgan is installed with [slack], skips on core-only installs.
    bolt = pytest.importorskip("slack_bolt")
    from socket import socket
    from threading import Event

    from slack_bolt.adapter.socket_mode.internals import run_bolt_app
    from slack_sdk.socket_mode.request import SocketModeRequest
    from slack_sdk.web.client import WebClient
    from slack_sdk.web.slack_response import SlackResponse
    from slack_sdk.webhook.client import WebhookClient

    done = Event()
    events: list[object] = []
    sent: list[dict[str, object]] = []

    def no_connect(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("No network permitted.")

    def auth(client: WebClient, **_kwargs: object) -> SlackResponse:
        return SlackResponse(
            client=client,
            http_verb="POST",
            api_url="http://not-used.invalid",
            req_args={},
            data={"ok": True, "team_id": "T1", "user_id": "U2", "bot_id": "B1"},
            headers={},
            status_code=200,
        )

    def webhook(_client: WebhookClient, body: dict[str, object], **_kwargs: object) -> None:
        sent.append(body)
        done.set()

    monkeypatch.setattr(socket, "connect", no_connect)
    monkeypatch.setattr(WebClient, "auth_test", auth)
    monkeypatch.setattr(WebhookClient, "send_dict", webhook)
    monkeypatch.delenv("SLACK_CLIENT_ID", raising=False)
    monkeypatch.delenv("SLACK_CLIENT_SECRET", raising=False)
    app = bolt.App(token="xoxb-fixture-only")
    register_commands(app, _FakeBridge(events))
    ack = run_bolt_app(
        app,
        SocketModeRequest(
            type="slash_commands",
            envelope_id="fixture-envelope",
            payload=(
                _remember(command="/morgan-remember")
                if action == "remember"
                else _command(command="/morgan-recall")
            ),
        ),
    )
    assert ack.status == 200 and not ack.body
    assert done.wait(3)
    assert len(sent) == 1
    assert sent[0]["response_type"] == "ephemeral"
    assert sent[0]["unfurl_links"] is False
    if action == "remember":
        assert len(events) == 1 and isinstance(events[0], tuple)
        assert events[0][:3] == ("write", VerifiedSlackContext("T1", "C1", "U1"), "пример #beta")
        assert "Receipt: rollout.1" in str(sent[0]["blocks"])
        return
    assert events == [("read", VerifiedSlackContext("T1", "C1", "U1"), "пример #beta", 3)]
    assert sent[0]["blocks"] == [
        {
            "type": "section",
            "text": {
                "type": "plain_text",
                "text": (
                    "1. Agent: test-agent · ID: abcdef0123456789 · instruction-like\n"
                    "<!here> literal memory https://example.invalid/"
                ),
                "emoji": False,
            },
        }
    ]


@pytest.mark.parametrize("version", [True, 1.0, "1"])
def test_route_file_requires_integer_version(tmp_path: Path, version: object) -> None:
    route_path = tmp_path / "routes.json"
    route_path.write_text(
        json.dumps(
            {
                "version": version,
                "workspace_id": "T1",
                "channels": {"C1": {"space": "alpha", "allowed_users": ["U1"]}},
            }
        )
    )
    with pytest.raises(ValueError, match="Invalid Slack routes configuration"):
        read_routes(route_path)


def test_a_recalled_note_shows_the_day_it_was_written() -> None:
    row = {"text": "note", "agent": "a", "memory_id": "m", "effective_at": "2026-12-22T10:00:00Z"}
    assert _render_results({"memories": [row]}) == ["1. Agent: a · 2026-12-22 · ID: m\nnote"]


def test_a_note_with_rival_corrections_carries_a_warning() -> None:
    row = {
        "text": "ten seconds",
        "agent": "a",
        "memory_id": "m1",
        "revision_state": "conflicted",
        "eligible_leaf_ids": ["m1", "m2"],
        "eligible_leaf_count": 2,
    }
    (shown,) = _render_results({"memories": [row]})
    assert "WARNING: unresolved conflict" in shown
    assert "2 versions are current. Others: m2\nten seconds" in shown


_NOTE = {"text": "note", "agent": "a", "memory_id": "m"}
_SECTION = {"text": "section", "source": "guide", "path": "a.md", "commit": "c" * 40}


@pytest.mark.parametrize("found", [True, False])
@pytest.mark.parametrize("notes", ["hybrid", "lexical_only"])
@pytest.mark.parametrize("handbook", ["hybrid", "lexical_only"])
def test_a_degraded_search_is_stated_with_and_without_results(
    found: bool, notes: str, handbook: str
) -> None:
    shown = _render_results(
        {
            "mode": notes,
            "memories": [_NOTE] if found else [],
            "handbook": {"mode": handbook, "matches": [_SECTION] if found else []},
        }
    )
    warnings = [line for line in shown if line.startswith("WARNING")]
    assert any("Team notes: keyword" in line for line in warnings) is (notes == "lexical_only")
    assert any("handbook: keyword" in line for line in warnings) is (handbook == "lexical_only")
    results = shown[len(warnings) :]
    assert len(results) == 2 if found else results == ["No matching team memories."]


def test_a_server_without_a_note_model_is_not_degraded() -> None:
    assert _render_results({"memories": []}) == ["No matching team memories."]
