"""Real MemoryGate and persistent SQLite, with no network or real data."""

from datetime import UTC, datetime

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.knowledge.consolidation import MemoryConsolidator
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemorySource
from morgan_brain.sleep_runner import SleepRunner
from tests.fakes import FakeChatClient

NOW = datetime(2026, 12, 20, tzinfo=UTC)


def stack(path, reply='{"ops":[{"op":"NOOP","subject":"s","predicate":"p"}]}'):
    conn = open_db(str(path))
    gate = MemoryGate(
        build_memory_module(conn, embedder=FakeEmbedder(dim=16), dim=16, clock=lambda: NOW)
    )
    client = FakeChatClient(reply=reply)
    model = MemoryConsolidator(gate=gate, client=client, model="fixture", clock=lambda: NOW)
    return conn, gate, client, SleepRunner(conn, gate, model)


async def test_deferred_noop_and_reopen(tmp_path):
    path = tmp_path / "sleep.db"
    conn, gate, client, runner = stack(path)
    for event in ("a", "b"):
        await gate.store(
            Memory(
                id=event,
                user_id="owner",
                project="p",
                content=event,
                created_at=NOW,
                author_id="person:owner",
                source=MemorySource.USER_STATED,
            )
        )
    assert await runner.enqueue("owner", "p", ["a", "b"]) == 2
    receipt = await runner.run("owner", "p", "first", cap=1)
    assert (receipt.shown, receipt.saved, receipt.deferred, receipt.pending) == (1, 0, 1, 1)
    assert receipt.source_outcomes == {"unrepresented": 1, "deferred": 1}
    conn.close()
    conn, _, client, runner = stack(path)
    assert await runner.run("owner", "p", "first") == receipt
    assert client.calls == 0
    receipt = await runner.run("owner", "p", "second")
    assert (receipt.shown, receipt.deferred, receipt.pending) == (1, 0, 1)
    assert receipt.source_outcomes == {"unrepresented": 1}
    receipt = await runner.run("owner", "p", "empty")
    assert (receipt.shown, receipt.saved) == (0, 0)
    assert client.calls == 1
    conn.close()


async def test_protected_mixed_batch_survives_reopen(tmp_path):
    from morgan_brain.models import TemporalFact

    path = tmp_path / "sleep.db"
    reply = """{"ops":[
      {"op":"UPDATE","subject":"user","predicate":"pickup","object":"Wednesday",
       "support_event_ids":["a"]},
      {"op":"ADD","subject":"user","predicate":"color","object":"blue",
       "support_event_ids":["b"]}]}"""
    conn, gate, client, runner = stack(path, reply)
    await gate.upsert_fact(
        TemporalFact(
            user_id="owner",
            project="p",
            subject="user",
            predicate="pickup",
            object="Tuesday",
            source=MemorySource.USER_STATED,
        ),
        now=NOW,
    )
    for event, content in (("a", "Correction: Wednesday"), ("b", "Color blue")):
        await gate.store(
            Memory(
                id=event,
                user_id="owner",
                project="p",
                content=content,
                created_at=NOW,
                author_id="person:owner",
                source=MemorySource.USER_STATED,
            )
        )
    assert await runner.enqueue("owner", "p", ["a", "b"]) == 2
    receipt = await runner.run("owner", "p", "mixed")
    assert (receipt.shown, receipt.saved, receipt.pending) == (2, 1, 1)
    assert receipt.source_outcomes == {"protected": 1, "saved": 1}
    conn.close()
    conn, gate, client, runner = stack(path)
    assert await runner.preview("owner", "p", "mixed") == receipt
    assert await runner.run("owner", "p", "mixed") == receipt
    assert client.calls == 0
    assert {f.object for f in await gate.current_facts(user_id="owner", project="p")} == {
        "Tuesday",
        "blue",
    }
    assert await runner.preview("owner", "elsewhere", "mixed") is None
    await gate.forget(user_id="owner", project="p")
    assert conn.execute("SELECT count(*) FROM sleep_queue").fetchone()[0] == 0
    redacted = await runner.preview("owner", "p", "mixed")
    assert redacted is not None and redacted.redacted and redacted.saved == 0
    assert redacted.source_outcomes is None
    assert conn.execute("SELECT count(*) FROM sleep_coverage").fetchone()[0] == 0
    conn.close()


async def test_retry_keeps_frozen_high_water(tmp_path):
    path = tmp_path / "sleep.db"
    conn, gate, client, runner = stack(path)
    for event in ("a", "b"):
        await gate.store(
            Memory(
                id=event,
                user_id="owner",
                project="p",
                content=event,
                created_at=NOW,
                author_id="person:owner",
                source=MemorySource.USER_STATED,
            )
        )
    await runner.enqueue("owner", "p", ["a"])

    async def interrupted(*args, **kwargs):
        raise RuntimeError("simulated stop before commit")

    client.agenerate = interrupted
    import pytest

    with pytest.raises(RuntimeError, match="simulated stop"):
        await runner.run("owner", "p", "interrupted")
    assert await runner.preview("owner", "p", "interrupted") is None
    await runner.enqueue("owner", "p", ["b"])
    conn.close()
    conn, _, _, runner = stack(path)
    assert (await runner.run("owner", "p", "interrupted")).shown == 1
    assert (await runner.run("owner", "p", "next")).shown == 1
    conn.close()


async def test_process_exit_after_commit_preserves_receipt(tmp_path):
    import asyncio
    import subprocess
    import sys

    path = tmp_path / "sleep.db"
    conn, gate, _, runner = stack(path)
    await gate.store(
        Memory(
            id="a",
            user_id="owner",
            project="p",
            content="Color blue",
            created_at=NOW,
            author_id="person:owner",
            source=MemorySource.USER_STATED,
        )
    )
    await runner.enqueue("owner", "p", ["a"])
    conn.close()

    script = """
import asyncio, os, runpy, sys
stack = runpy.run_path("tests/integration/test_sleep_runner.py")["stack"]
_, _, _, runner = stack(sys.argv[1], sys.argv[2])
asyncio.run(runner.run("owner", "p", "exit"))
os._exit(73)
"""
    reply = """{"ops":[{"op":"ADD","subject":"user","predicate":"color","object":"blue",
                "support_event_ids":["a"]}]}"""
    completed = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", script, str(path), reply],
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert completed.returncode == 73, completed.stderr.decode()
    conn, gate, client, runner = stack(path)
    received = await runner.run("owner", "p", "exit")
    assert received.saved == 1 and client.calls == 0
    assert [f.object for f in await gate.current_facts(user_id="owner", project="p")] == ["blue"]
    conn.close()


async def test_preview_read_only_without_chat(tmp_path):
    import pytest

    from morgan_brain.composition import open_evidence_context

    path = tmp_path / "sleep.db"
    conn, _, _, runner = stack(path)
    expected = await runner.run("owner", "p", "empty")
    conn.close()
    context = open_evidence_context(path)
    conn = context.conn
    runner = SleepRunner(conn, context.gate, None)
    assert await runner.preview("owner", "p", "empty") == expected
    assert await runner.preview("owner", "p", "not-found") is None
    with pytest.raises(ValueError, match="chat consolidator"):
        await runner.run("owner", "p", "new")
    conn.close()


async def test_explicit_supported_noop_is_distinct_from_omitted_source(tmp_path):
    path = tmp_path / "sleep.db"
    reply = """{"ops":[{"op":"NOOP","subject":"s","predicate":"p","support_event_ids":["a"]}]}"""
    conn, gate, _, runner = stack(path, reply)
    for event in ("a", "b"):
        await gate.store(
            Memory(
                id=event,
                user_id="owner",
                project="p",
                content=event,
                created_at=NOW,
                author_id="person:owner",
                source=MemorySource.USER_STATED,
            )
        )
    assert await runner.enqueue("owner", "p", ["a", "b"]) == 2
    receipt = await runner.run("owner", "p", "supported")
    assert receipt.shown == 2 and receipt.no_change == 1 and receipt.pending == 1
    assert receipt.source_outcomes == {"no_change": 1, "unrepresented": 1}
    # A pilot receipt without v2 coverage still reports its original operation counts.
    conn.execute("DELETE FROM sleep_coverage WHERE run_id='supported'")
    assert (await runner.preview("owner", "p", "supported")).source_outcomes is None
    conn.close()


async def test_backlog_limits_and_trusted_legacy_recovery(tmp_path):
    import pytest

    from morgan_brain.sleep_runner import SleepBacklogOverLimit, SleepBacklogUnclaimed
    from morgan_brain.sleep_step import SleepStep, SleepStepRequest

    conn, gate, client, runner = stack(
        tmp_path / "backlog.db",
        '{"ops":[{"op":"NOOP","subject":"s","predicate":"p","support_event_ids":["e000"]}]}',
    )
    ids = [f"e{i:03}" for i in range(501)]
    for event in ids:
        await gate.store(
            Memory(
                id=event,
                user_id="owner",
                project="p",
                content=event,
                created_at=NOW,
                author_id="person:owner",
                source=MemorySource.USER_STATED,
            )
        )
    assert await runner.enqueue("owner", "p", ids[:500]) == 500
    # An exact 500-entry manifest is accepted, without requiring any provider call.
    claim = await runner.claim_step("owner", "p", "control", cap=1, event_ids=ids[:500])
    assert (claim.enqueued, claim.rejected, claim.duplicates) == (0, 0, 500)
    assert await runner.abandon_step("owner", "p", "control")
    with pytest.raises(SleepBacklogUnclaimed):
        await runner.claim_step("owner", "p", "missing-before", cap=1, event_ids=ids[:499])
    assert await runner.enqueue("owner", "p", ids[500:]) == 1
    with pytest.raises(SleepBacklogOverLimit):
        await runner.claim_step("owner", "p", "overflow", cap=1, event_ids=ids[:500])
    request = SleepStepRequest(
        schema_version="morgan.sleep-step.v1",
        action="run",
        user_id="owner",
        project="p",
        run_id="overflow",
        cap=1,
        event_ids=ids[:500],
    )
    result = await SleepStep(runner).execute(request)
    assert result.error is not None and result.error.code == "backlog_over_limit"
    assert client.calls == 0
    assert conn.execute("SELECT count(*) FROM sleep_step_claim").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM sleep_plan").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM sleep_queue WHERE status='new'").fetchone()[0] == 501
    # Trusted operator explicitly reviews and drains one already enqueued scope item.
    legacy = await runner.run("owner", "p", "legacy-drain", cap=1)
    assert legacy.source_outcomes == {"no_change": 1, "deferred": 500}
    assert client.calls == 1
    with pytest.raises(SleepBacklogUnclaimed):
        await runner.claim_step("owner", "p", "missing-after", cap=1, event_ids=ids[:500])
    assert (
        conn.execute("SELECT status FROM sleep_queue WHERE event='e500'").fetchone()[0]
        == "deferred"
    )
    claim = await runner.claim_step("owner", "p", "resume", cap=1, event_ids=ids[1:])
    assert (claim.enqueued, claim.rejected, claim.duplicates) == (0, 0, 500)
    assert client.calls == 1
    conn.close()


async def test_abandon_uninitialized_journal_changes_nothing(tmp_path):
    conn, _, client, runner = stack(tmp_path / "not-initialized.db")
    try:
        before = conn.execute("SELECT name FROM sqlite_master ORDER BY name").fetchall()
        prior_changes = conn.total_changes
        assert not await runner.abandon_step("owner", "p", "not-yet")
        assert conn.execute("SELECT name FROM sqlite_master ORDER BY name").fetchall() == before
        assert conn.total_changes == prior_changes
        assert client.calls == 0
    finally:
        conn.close()
