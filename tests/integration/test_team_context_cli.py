"""Invoke the actual selective-context CLI against disposable authorized HTTP memory."""

from __future__ import annotations

import io
import json
import os
import runpy
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from morgan_brain.team_artifacts import TeamArtifact, publish_artifact
from morgan_brain.team_client import TeamMemoryClient
from morgan_brain.team_context import preview_artifact_context, verify_context_preview
from morgan_brain.team_context_cli import _parser, _run, main
from tests.integration.test_team_context_preview import DEMO


def _cli(*args: str, payload: bytes = b"", env: dict[str, str] | None = None):
    return subprocess.run(
        [sys.executable, "-m", "morgan_brain.team_context_cli", *args],
        input=payload,
        env={"PATH": os.defpath, **(env or {})},
        capture_output=True,
        check=False,
        timeout=15,
    )


def _anchors(preview: dict[str, Any]) -> list[str]:
    return [
        "--expected-sha256",
        preview["preview_sha256"],
        "--expected-namespace",
        preview["source"]["namespace"],
    ]


def _ok(result):
    assert result.returncode == 0, result.stderr
    assert result.stderr == b""
    return json.loads(result.stdout.decode("utf-8"))


def _refused(result, *forbidden: str) -> None:
    assert result.returncode == 1
    assert result.stdout == b""
    assert result.stderr.startswith(b"Context ")
    for text in forbidden:
        assert text.encode("utf-8") not in result.stderr


def _capture(writer, request, text, *, revises=()):
    return str(
        publish_artifact(
            writer,
            "platform",
            TeamArtifact(kind="capture", title=request, text=text, origin="fixture"),
            request_id=request,
            revises=revises,
        )["memory_id"]
    )


def _reject_duplicate_keys(raw, preview, trusted, withheld_text):
    # A duplicate of the *same valid* key would normally be collapsed by JSON parsing.
    duplicate = b'{"root_id":' + json.dumps(preview["root_id"]).encode() + b"," + raw[1:]
    assert json.loads(duplicate) == preview
    _refused(_cli("verify", *trusted, payload=duplicate), withheld_text)
    namespace = preview["source"]["namespace"]
    nested = raw.replace(b'"source":{', b'"source":{"namespace":"' + namespace.encode() + b'",', 1)
    assert nested != raw and json.loads(nested) == preview
    _refused(_cli("verify", *trusted, payload=nested), withheld_text)


def _assert_sdk_parity(reader, root, selected, preview):
    direct = preview_artifact_context(reader, "platform", root, selected_ids=[selected])
    assert direct["included"] == preview["included"]
    assert direct["references"] == preview["references"]
    assert direct["source"]["namespace"] == preview["source"]["namespace"]


@dataclass
class _Fixture:
    writer: TeamMemoryClient
    reader: TeamMemoryClient
    env: dict[str, str]
    other_env: dict[str, str]
    keys: dict[str, str]
    root: str
    selected: str
    withheld: str

    @property
    def args(self) -> list[str]:
        return ["preview", "--space", "platform", "--root", self.root]


_SELECTED = "  точный текст 東京 🧪\n"
_WITHHELD = "PRIVATE-SYNTHETIC-WITHHELD"


@pytest.fixture
def context_fixture(tmp_path: Path):
    demo = runpy.run_path(str(DEMO))
    service, keys = demo["make_demo_service"](tmp_path)
    with demo["serve_demo"](service) as origin:
        writer = TeamMemoryClient(origin, keys["slack-demo"])
        reader = TeamMemoryClient(origin, keys["local-demo"])
        env = {"MORGAN_TEAM_URL": origin, "MORGAN_TEAM_TOKEN": keys["local-demo"]}
        other_env = {**env, "MORGAN_TEAM_TOKEN": keys["other-demo"]}
        selected = _capture(writer, "selected", _SELECTED)
        withheld = _capture(writer, "withheld", _WITHHELD)
        root = str(
            publish_artifact(
                writer,
                "platform",
                TeamArtifact(
                    kind="distill",
                    title="root",
                    text="Synthetic approved summary for review",
                    origin="fixture",
                    source_ids=[selected, withheld],
                ),
                request_id="root",
            )["memory_id"]
        )
        yield _Fixture(writer, reader, env, other_env, keys, root, selected, withheld)


def test_cli_selective_context_workflow(context_fixture: _Fixture) -> None:
    fixture = context_fixture
    before = fixture.reader.evidence("platform", [fixture.root, fixture.selected, fixture.withheld])
    default = _ok(_cli(*fixture.args, env=fixture.env))
    assert [row["memory_id"] for row in default["included"]] == [fixture.root]
    result = _cli(*fixture.args, "--select", fixture.selected, env=fixture.env)
    preview = _ok(result)
    assert _WITHHELD.encode() not in result.stdout
    assert [row["memory_id"] for row in preview["included"]] == [fixture.root, fixture.selected]
    assert TeamArtifact.decode(preview["included"][1]["text"]).text == _SELECTED
    assert preview["transfer_authorized"] is preview["execution_authorized"] is False
    verify_context_preview(
        preview,
        expected_sha256=preview["preview_sha256"],
        expected_namespace=preview["source"]["namespace"],
    )
    trusted = _anchors(preview)
    _assert_sdk_parity(fixture.reader, fixture.root, fixture.selected, preview)
    # Offline verify works with an unusable source configuration and no token.
    assert _ok(
        _cli("verify", *trusted, payload=result.stdout, env={"MORGAN_TEAM_URL": "not-an-origin"})
    ) == {"valid": True}
    _reject_duplicate_keys(result.stdout, preview, trusted, _WITHHELD)
    revalidate = ["revalidate", "--space", "platform", *trusted]
    refreshed = _ok(_cli(*revalidate, payload=result.stdout, env=fixture.env))
    assert refreshed["included"] == preview["included"]
    assert refreshed["references"] == preview["references"]
    for key in fixture.keys.values():
        assert key.encode() not in result.stdout
    assert (
        fixture.reader.evidence("platform", [fixture.root, fixture.selected, fixture.withheld])
        == before
    )
    _capture(fixture.writer, "correction", "new synthetic text", revises=[fixture.withheld])
    _refused(_cli(*revalidate, payload=result.stdout, env=fixture.env), _WITHHELD)
    assert _ok(_cli("verify", *trusted, payload=result.stdout)) == {"valid": True}


def test_cli_refuses_unauthorized_and_unknown_selection(context_fixture: _Fixture) -> None:
    fixture = context_fixture
    before = fixture.reader.evidence("platform", [fixture.root, fixture.selected, fixture.withheld])
    result = _cli(*fixture.args, "--select", fixture.selected, env=fixture.env)
    preview = _ok(result)
    trusted = _anchors(preview)
    revalidate = ["revalidate", "--space", "platform", *trusted]
    _refused(_cli(*fixture.args, env=fixture.other_env), _WITHHELD, fixture.keys["other-demo"])
    _refused(
        _cli(*revalidate, payload=result.stdout, env=fixture.other_env),
        _WITHHELD,
        fixture.keys["other-demo"],
    )
    _refused(_cli(*fixture.args, "--select", "unknown", env=fixture.env), _WITHHELD)
    _refused(
        _cli(
            *fixture.args,
            "--select",
            fixture.selected,
            "--select",
            fixture.selected,
            env=fixture.env,
        ),
        _WITHHELD,
    )
    tampered = result.stdout.replace(_SELECTED.strip().encode(), b"forged")
    assert tampered != result.stdout
    _refused(_cli("verify", *trusted, payload=tampered), _WITHHELD, "forged")
    wrong_anchor = list(trusted)
    wrong_anchor[1] = "f" * 64
    _refused(
        _cli(*revalidate[:3], *wrong_anchor, payload=result.stdout, env=fixture.env), _WITHHELD
    )
    assert (
        fixture.reader.evidence("platform", [fixture.root, fixture.selected, fixture.withheld])
        == before
    )


@pytest.mark.parametrize(
    "payload",
    [
        b'{"test":"UNTRUSTED-DATA","test":1}',
        b'{"nested":{"test":"UNTRUSTED-DATA","test":2}}',
        b'{"text":"UNTRUSTED-DATA","x":NaN}',
        b'{"text":"UNTRUSTED-DATA","x":"\xff"}',
        b"[" * 2000 + b"]" * 2000,
        b" " * (4 * 1024 * 1024 + 129),
    ],
)
def test_cli_rejects_invalid_input_without_echo(payload: bytes) -> None:
    _refused(
        _cli(
            "verify",
            "--expected-sha256",
            "a" * 64,
            "--expected-namespace",
            "b" * 64,
            payload=payload,
        ),
        "UNTRUSTED-DATA",
    )


def test_anchor_refusal_precedes_client_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_connect(_env):
        pytest.fail("Invalid retained preview must not resolve source credentials")

    monkeypatch.setattr("morgan_brain.team_context_cli.client_from_env", must_not_connect)
    monkeypatch.setattr("morgan_brain.team_context_cli._read_preview", lambda: {"invalid": True})
    args = _parser().parse_args(
        [
            "revalidate",
            "--space",
            "platform",
            "--expected-sha256",
            "a" * 64,
            "--expected-namespace",
            "b" * 64,
        ]
    )
    with pytest.raises(ValueError):
        _run(args)


@pytest.mark.parametrize("large_output", [False, True])
@pytest.mark.parametrize("sink", ["closed-pipe", "full-device"])
def test_cli_refuses_failed_stdout(
    context_fixture: _Fixture, large_output: bool, sink: str
) -> None:
    fixture = context_fixture
    if large_output:
        # Exercise the direct write path as well as buffering/flush.
        root = _capture(fixture.writer, "large-output", "東京 " * 2000)
        args = ["preview", "--space", "platform", "--root", root]
        payload = b""
        env = fixture.env
        assert len(_cli(*args, env=env).stdout) > io.DEFAULT_BUFFER_SIZE
    else:
        preview = _cli(*fixture.args, env=fixture.env)
        args = ["verify", *_anchors(_ok(preview))]
        payload = preview.stdout
        env = {}
        assert _ok(_cli(*args, payload=payload)) == {"valid": True}

    result = _failed_sink_cli("stdout", sink, *args, payload=payload, env=env)
    assert result.returncode == 1
    assert result.stderr.splitlines() == [b"Context preview refused or unavailable."]


def _closed_fd_cli(fd: int, *args: str, payload: bytes = b"", env: dict[str, str] | None = None):
    # Start CPython with the actual descriptor closed, rather than just an unread pipe.
    # A separate launcher avoids preexec_fn while the synthetic HTTP server is threaded.
    launcher = (
        "import os,sys; os.close(int(sys.argv[1])); "
        "os.execv(sys.executable,[sys.executable,'-m','morgan_brain.team_context_cli',"
        "*sys.argv[2:]])"
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", launcher, str(fd), *args],
        input=payload,
        env={"PATH": os.defpath, **(env or {})},
        capture_output=True,
        check=False,
        timeout=15,
    )


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX exec with a closed descriptor")
@pytest.mark.parametrize(("fd", "action"), [(1, "preview"), (0, "verify"), (0, "revalidate")])
def test_cli_refuses_closed_standard_descriptor(
    context_fixture: _Fixture, fd: int, action: str
) -> None:
    fixture = context_fixture
    if action == "preview":
        args = fixture.args
    else:
        preview = _ok(_cli(*fixture.args, env=fixture.env))
        args = [action, *_anchors(preview)]
        if action == "revalidate":
            args.extend(["--space", "platform"])
    result = _closed_fd_cli(fd, *args, env=fixture.env)
    assert result.returncode == 1
    assert result.stdout == b""
    assert result.stderr.splitlines() == [b"Context preview refused or unavailable."]


@pytest.mark.parametrize(
    ("stream", "args"),
    [
        ("stdout", ["preview", "--space", "platform", "--root", "fixture"]),
        ("stdin", ["verify", "--expected-sha256", "a" * 64, "--expected-namespace", "b" * 64]),
        (
            "stdin",
            [
                "revalidate",
                "--space",
                "platform",
                "--expected-sha256",
                "a" * 64,
                "--expected-namespace",
                "b" * 64,
            ],
        ),
    ],
)
def test_missing_required_stream_refuses_before_run(
    stream: str,
    args: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def must_not_run(_args):
        pytest.fail("Missing required stream must refuse before preview or source setup")

    with monkeypatch.context() as patch:
        patch.setattr(sys, stream, None)
        patch.setattr("morgan_brain.team_context_cli._run", must_not_run)
        assert main(args) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.splitlines() == ["Context preview refused or unavailable."]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX exec with a closed descriptor")
@pytest.mark.parametrize("fd", [0, 2])
def test_cli_preview_does_not_require_unused_standard_descriptor(
    context_fixture: _Fixture, fd: int
) -> None:
    fixture = context_fixture
    preview = _ok(_closed_fd_cli(fd, *fixture.args, env=fixture.env))
    assert [row["memory_id"] for row in preview["included"]] == [fixture.root]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX exec with a closed descriptor")
def test_cli_refusal_with_closed_stderr_never_writes_to_stdout() -> None:
    result = _closed_fd_cli(
        2,
        "verify",
        "--expected-sha256",
        "a" * 64,
        "--expected-namespace",
        "b" * 64,
        payload=b"{}",
    )
    assert result.returncode == 1
    assert result.stdout == result.stderr == b""


def _failed_sink_cli(
    stream: str, sink: str, *args: str, payload: bytes = b"", env: dict[str, str] | None = None
):
    if sink == "closed-pipe":
        reader, writer = os.pipe()
        os.close(reader)
    else:
        if not Path("/dev/full").exists():
            pytest.skip("No synthetic ENOSPC device on this platform")
        writer = os.open("/dev/full", os.O_WRONLY)
    try:
        return subprocess.run(
            [sys.executable, "-m", "morgan_brain.team_context_cli", *args],
            input=payload,
            env={"PATH": os.defpath, **(env or {})},
            stdout=writer if stream in ("stdout", "both") else subprocess.PIPE,
            stderr=writer if stream in ("stderr", "both") else subprocess.PIPE,
            check=False,
            timeout=15,
        )
    finally:
        os.close(writer)


_BAD_VERIFY = ["verify", "--expected-sha256", "a" * 64, "--expected-namespace", "b" * 64]
_ERROR_LINE = b"Context preview refused or unavailable."


@pytest.mark.parametrize("sink", ["closed-pipe", "full-device"])
@pytest.mark.parametrize(
    ("stream", "args", "payload", "expected"),
    [
        ("stderr", _BAD_VERIFY, b"{", 1),
        ("stderr", ["verify"], b"", 2),
        ("stdout", ["--help"], b"", 1),
    ],
)
def test_cli_refuses_failed_diagnostic_or_help_sink(
    sink: str, stream: str, args: list[str], payload: bytes, expected: int
) -> None:
    result = _failed_sink_cli(stream, sink, *args, payload=payload)
    assert result.returncode == expected
    if stream == "stderr":
        assert result.stdout == b""
    else:
        assert result.stderr.splitlines() == [_ERROR_LINE]


@pytest.mark.parametrize("sink", ["closed-pipe", "full-device"])
def test_cli_refuses_when_both_output_sinks_fail(context_fixture: _Fixture, sink: str) -> None:
    fixture = context_fixture
    result = _failed_sink_cli("both", sink, *fixture.args, env=fixture.env)
    assert result.returncode == 1


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX exec with a closed descriptor")
@pytest.mark.parametrize(
    ("fd", "args", "expected"),
    [(2, ["verify"], 2), (1, ["--help"], 1)],
)
def test_cli_argparse_does_not_fall_back_to_the_other_stream(
    fd: int, args: list[str], expected: int
) -> None:
    result = _closed_fd_cli(fd, *args)
    assert result.returncode == expected
    assert result.stdout == b""
    assert result.stderr.splitlines() == ([_ERROR_LINE] if fd == 1 else [])


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX closed file descriptor")
@pytest.mark.parametrize(
    ("fd", "args", "payload", "expected"),
    [(2, _BAD_VERIFY, b"{", 1), (2, ["verify"], b"", 2), (1, ["--help"], b"", 1)],
)
def test_cli_refuses_descriptor_closed_after_interpreter_startup(
    fd: int, args: list[str], payload: bytes, expected: int
) -> None:
    # Here the TextIOWrapper exists, but its descriptor becomes invalid (EBADF).
    launcher = (
        "import os,sys; from morgan_brain.team_context_cli import main; "
        "os.close(int(sys.argv[1])); sys.exit(main(sys.argv[2:]))"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", launcher, str(fd), *args],
        input=payload,
        env={"PATH": os.defpath},
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == expected
    assert result.stdout == b""
    assert result.stderr.splitlines() == ([_ERROR_LINE] if fd == 1 else [])


def test_cli_argparse_normal_help_and_usage_statuses() -> None:
    help_result = _cli("--help")
    assert help_result.returncode == 0
    assert help_result.stdout.startswith(b"usage:")
    assert b"preview" in help_result.stdout
    assert help_result.stderr == b""
    bad_result = _cli("verify")
    assert bad_result.returncode == 2
    assert bad_result.stdout == b""
    assert bad_result.stderr.startswith(b"usage:")
    assert b"error:" in bad_result.stderr


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX descriptor limit and pipe")
@pytest.mark.parametrize("no_spare_fd", [False, True])
def test_cli_failed_buffered_stderr_flush_even_without_spare_fd(no_spare_fd: bool) -> None:
    # Explicitly buffered stderr exercises flush, not just the usual line-buffered write.
    # The child-only fd limit also checks fallback when opening the null device fails.
    launcher = (
        "import resource,sys; from morgan_brain.team_context_cli import main; "
        "sys.stderr.reconfigure(line_buffering=False,write_through=False); "
        "resource.setrlimit(resource.RLIMIT_NOFILE,"
        "(3,resource.getrlimit(resource.RLIMIT_NOFILE)[1])) "
        "if sys.argv[1]=='True' else None; sys.exit(main(sys.argv[2:]))"
    )
    reader, writer = os.pipe()
    os.close(reader)
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", launcher, str(no_spare_fd), *_BAD_VERIFY],
            input=b"{",
            env={"PATH": os.defpath},
            stdout=subprocess.PIPE,
            stderr=writer,
            check=False,
            timeout=15,
        )
    finally:
        os.close(writer)
    assert result.returncode == 1
    assert result.stdout == b""
