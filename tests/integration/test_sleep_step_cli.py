"""Exercise the JSON transport with real processes and disposable local SQLite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = str(Path(__file__).resolve().parents[2])
VERSION = "morgan.sleep-step.v1"
RUN = {
    "schema_version": VERSION,
    "action": "run",
    "user_id": "synthetic-owner",
    "project": "synthetic-project",
    "run_id": "synthetic-run",
    "event_ids": [],
}
PREVIEW = {k: v for k, v in RUN.items() if k != "event_ids"} | {"action": "preview"}


@pytest.fixture
def invoke(tmp_path):
    database = tmp_path / "step.sqlite"
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("MORGAN_") and not name.lower().endswith("_proxy")
    }
    env.update(
        {
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "MORGAN_DATA_DIR": str(tmp_path),
            "MORGAN_TEMPORAL_DB_URL": f"sqlite:///{database}",
            "MORGAN_EMBEDDING_BACKEND": "hash",
            "MORGAN_EMBEDDING_DIM": "16",
            "MORGAN_LLM_ENDPOINT": "http://127.0.0.1:1/v1",
            "PYTHONPATH": ROOT,
        }
    )

    def run(doc, *flags, env_overrides=None, harness=None):
        raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
        proc = subprocess.run(
            [sys.executable, *(harness or ("-m", "morgan_brain.sleep_step_cli")), *flags],
            cwd=tmp_path,
            env=env | (env_overrides or {}),
            input=raw,
            capture_output=True,
            check=False,
            timeout=20,
        )
        assert len(proc.stdout.splitlines()) == 1, proc.stderr.decode(errors="replace")
        result = json.loads(proc.stdout)
        assert result["schema_version"] == VERSION
        assert not set(RUN) & result.keys() - {"schema_version"}
        for secret in (b"synthetic-owner", b"synthetic-project", b"synthetic-run", b"do-not-echo"):
            assert secret not in proc.stdout
        return proc.returncode, result

    return database, run


@pytest.mark.parametrize(
    ("raw", "flags", "expected"),
    [
        (b"\xff", (), "invalid_request"),
        (b'{"action":"run","action":"preview"}', (), "invalid_request"),
        (b'{"value":NaN}', (), "invalid_request"),
        (b" " * 65537, (), "request_too_large"),
        (RUN | {"endpoint": "https://do-not-echo.invalid"}, ("--apply",), "invalid_request"),
        (RUN, (), "apply_required"),
        (RUN, ("--unknown",), "invalid_arguments"),
        (PREVIEW, ("--apply",), "invalid_arguments"),
    ],
)
def test_refusals_emit_one_error_without_creating_any_database(invoke, raw, flags, expected):
    database, call = invoke
    status, out = call(raw, *flags)
    assert status == 2
    assert out["status"] == "error" and out["error"]["code"] == expected
    assert not database.exists()


def test_empty_run_replay_and_preview_use_one_existing_receipt(invoke):
    database, call = invoke
    status, run = call(RUN, "--apply")
    assert status == 0 and run["status"] == "ok"
    assert run["receipt"]["shown"] == 0
    assert run["receipt"]["saved"] == 0
    before = database.read_bytes()
    # A proxy-dependent client cannot be built here without the optional
    # transport; read-only preview does not build any chat client.
    status, preview = call(PREVIEW, env_overrides={"ALL_PROXY": "socks5://127.0.0.1:1"})
    assert status == 0
    assert preview["receipt"] == run["receipt"]
    assert database.read_bytes() == before
    assert call(RUN, "--apply") == (0, run)
    assert database.read_bytes() == before


def test_bootstrap_failure_is_payload_free(invoke):
    database, call = invoke
    status, out = call(PREVIEW)
    assert status == 3
    assert out["status"] == "error" and out["error"]["code"] == "step_unavailable"
    assert not database.exists()


# The child runs the real transport and step; only the model seam is scripted.
# A second generation for a replay makes this harness fail.
FAKE_PROVIDER = r"""
import asyncio, os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from morgan_brain import sleep_step_cli as cli
from morgan_brain.composition import build_memory_context
from morgan_brain.memory.knowledge.consolidation import MemoryConsolidator
from morgan_brain.models import Memory, MemorySource
from tests.fakes import FakeChatClient

clock = lambda: datetime(2026, 12, 20, tzinfo=UTC)
response = ('{"ops":[{"op":"ADD","subject":"box","predicate":"state","object":"ready",'
            '"support_event_ids":["source-1"]}]}')

class LocalModel(FakeChatClient):
    async def agenerate(self, *args, **kwargs):
        marker = Path("generation-called")
        assert not marker.exists()
        marker.touch()
        return await super().agenerate(*args, **kwargs)

    async def aclose(self):
        pass

def app(settings):
    context = build_memory_context(settings)
    client = LocalModel(reply=response)
    return SimpleNamespace(
        conn=context.conn, gate=context.gate, client=client,
        consolidator=MemoryConsolidator(
            gate=context.gate, client=client, model="fake", clock=clock,
        ),
    )

if os.environ.get("SLEEP_FIXTURE_SEED") == "1":
    context = build_memory_context(cli.settings_for("cli"))
    try:
        asyncio.run(context.gate.store(Memory(
            id="source-1", user_id="synthetic-owner", project="synthetic-project",
            content="The box is ready.", source=MemorySource.USER_STATED, created_at=clock(),
            author_id="person:fixture",
        )))
    finally:
        context.conn.close()

cli.build_app_context = app
cli.main()
"""


def test_nonempty_external_call_uses_one_generation_across_replay(invoke):
    database, call = invoke
    request = RUN | {"event_ids": ["source-1"]}
    status, first = call(
        request, "--apply", harness=("-c", FAKE_PROVIDER), env_overrides={"SLEEP_FIXTURE_SEED": "1"}
    )
    assert status == 0 and first["status"] == "ok"
    assert first["enqueued"] == 1 and first["receipt"]["saved"] == 1
    assert (database.parent / "generation-called").is_file()
    assert call(request, "--apply", harness=("-c", FAKE_PROVIDER)) == (0, first)
    status, preview = call(PREVIEW)
    assert status == 0 and preview["receipt"] == first["receipt"]


def test_schema_command_is_database_and_stdin_independent(tmp_path):
    from jsonschema import Draft202012Validator

    missing = tmp_path / "not-created.sqlite"
    proc = subprocess.run(
        [sys.executable, "-m", "morgan_brain.sleep_step_cli", "--schema"],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": ROOT, "MORGAN_TEMPORAL_DB_URL": f"sqlite:///{missing}"},
        input=b"not json and must not be read",
        capture_output=True,
        check=True,
        timeout=20,
    )
    schema = json.loads(proc.stdout)
    assert len(proc.stdout.splitlines()) == 1
    assert not missing.exists()
    assert schema["$schema"].endswith("draft/2020-12/schema")
    Draft202012Validator.check_schema(schema)
    assert schema["x-morgan-transport"]["apply_actions"] == ["run", "abandon"]


@pytest.mark.parametrize(
    ("document", "valid"),
    [
        (RUN, True),
        (RUN | {"event_ids": None, "cap": None}, True),
        (RUN | {"event_ids": ["fixture", "another"], "cap": 30}, True),
        (PREVIEW, True),
        (PREVIEW | {"action": "abandon"}, True),
        (PREVIEW | {"event_ids": None}, False),
        (PREVIEW | {"action": "abandon", "cap": None}, False),
        (RUN | {"event_ids": ["fixture", "fixture"]}, False),
        (RUN | {"cap": 31}, False),
        (RUN | {"project": "   "}, False),
        (RUN | {"user_id": "a" * 257}, False),
        (RUN | {"endpoint": "forbidden.invalid"}, False),
    ],
)
def test_runtime_and_standard_schema_request_parity(document, valid):
    from jsonschema import Draft202012Validator
    from pydantic import ValidationError

    from morgan_brain.sleep_step import SleepStepRequest, sleep_step_wire_schema

    schema = sleep_step_wire_schema()
    assert Draft202012Validator(schema).is_valid(document) == valid
    if valid:
        assert SleepStepRequest.model_validate(document)
    else:
        with pytest.raises(ValidationError):
            SleepStepRequest.model_validate(document)


def test_transport_reports_documented_normalization_difference(invoke):
    from jsonschema import Draft202012Validator

    from morgan_brain.sleep_step import sleep_step_wire_schema

    request = RUN | {"event_ids": ["fixture", " fixture "]}
    schema = sleep_step_wire_schema()
    assert Draft202012Validator(schema).is_valid(request)
    assert "trims" in schema["x-morgan-transport"]["runtime_normalization"]
    database, call = invoke
    status, result = call(request, "--apply")
    assert status == 2 and result["error"]["code"] == "invalid_request"
    assert not database.exists()


def test_schema_envelope_rejects_private_fields_and_redacted_counts(invoke):
    from jsonschema import Draft202012Validator

    from morgan_brain.sleep_step import sleep_step_wire_schema

    _, call = invoke
    schema = Draft202012Validator(sleep_step_wire_schema())
    _, result = call(RUN, "--apply")
    assert schema.is_valid(result)
    _, failure = call(RUN)
    assert schema.is_valid(failure)
    assert not schema.is_valid(result | {"user_id": "fixture"})
    assert not schema.is_valid(result | {"receipt": result["receipt"] | {"source_ids": ["a"]}})
    assert not schema.is_valid(result | {"receipt": result["receipt"] | {"saved": -1}})
    assert not schema.is_valid(result | {"receipt": result["receipt"] | {"redacted": True}})
    assert not schema.is_valid(failure | {"receipt": result["receipt"]})
    assert schema.is_valid({"schema_version": VERSION, "status": "ok", "abandoned": True})
    assert all(
        schema.is_valid({"schema_version": VERSION, "status": "error", "error": {"code": code}})
        for code in ("backlog_over_limit", "backlog_unclaimed")
    )


CLAIM_ONLY = r"""
import asyncio
from datetime import UTC, datetime
from morgan_brain.composition import build_memory_context
from morgan_brain.config import settings_for
from morgan_brain.memory.knowledge.consolidation import MemoryConsolidator
from morgan_brain.models import Memory, MemorySource
from morgan_brain.sleep_runner import SleepRunner
from morgan_brain.sleep_step import SleepStepEnvelope

async def claim():
    ctx = build_memory_context(settings_for("cli"))
    class StoppedModel:
        async def agenerate(self, *args, **kwargs):
            raise RuntimeError("fixture stopped before model completion")

    clock = lambda: datetime(2026, 12, 20, tzinfo=UTC)
    try:
        await ctx.gate.store(Memory(
            id="fixture", user_id="synthetic-owner", project="synthetic-project",
            content="No real data.", source=MemorySource.USER_STATED,
            created_at=datetime(2026, 12, 20, tzinfo=UTC), author_id="person:fixture",
        ))
        model = MemoryConsolidator(gate=ctx.gate, client=StoppedModel(), model="fake", clock=clock)
        runner = SleepRunner(ctx.conn, ctx.gate, model)
        await runner.claim_step(
            "synthetic-owner", "synthetic-project", "synthetic-run",
            cap=30, event_ids=["fixture"],
        )
        try:
            await runner.run("synthetic-owner", "synthetic-project", "synthetic-run",
                             step_claimed=True)
        except RuntimeError as error:
            assert str(error) == "fixture stopped before model completion"
        else:
            raise AssertionError("expected interruption")
    finally:
        ctx.conn.close()

asyncio.run(claim())
print(SleepStepEnvelope(status="ok", abandoned=True).model_dump_json(exclude_none=True))
"""


def test_abandon_is_explicit_provider_free_and_preserves_queue(invoke):
    import sqlite3

    database, call = invoke
    abandon = PREVIEW | {"action": "abandon"}
    status, refuse = call(abandon)
    assert status == 2 and refuse["error"]["code"] == "apply_required"
    status, refuse = call(abandon | {"event_ids": None}, "--apply")
    assert status == 2 and refuse["error"]["code"] == "invalid_request"
    status, absent = call(abandon, "--apply")
    assert status == 3 and absent["error"]["code"] == "not_pending" and not database.exists()
    assert call({}, harness=("-c", CLAIM_ONLY))[0] == 0
    status, result = call(
        abandon,
        "--apply",
        env_overrides={
            "ALL_PROXY": "socks5://127.0.0.1:1",
            "MORGAN_EMBEDDING_BACKEND": "provider",
        },
    )
    assert status == 0 and result == {
        "schema_version": VERSION,
        "status": "ok",
        "abandoned": True,
    }
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sleep_plan").fetchone() == (0,)
        assert conn.execute("SELECT status FROM sleep_queue").fetchall() == [("new",)]
        assert conn.execute("SELECT generation FROM sleep_scope").fetchone() == (1,)
    status, repeated = call(abandon, "--apply")
    assert status == 3 and repeated["error"]["code"] == "not_pending"
    status, prior = call(RUN | {"event_ids": ["fixture"]}, "--apply")
    assert status == 3 and prior["error"]["code"] == "abandoned"
    replacement = RUN | {"run_id": "replacement", "event_ids": ["fixture"]}
    status, replacement_receipt = call(
        replacement, "--apply", harness=("-c", FAKE_PROVIDER.replace("source-1", "fixture"))
    )
    assert status == 0 and replacement_receipt["receipt"]["saved"] == 1
