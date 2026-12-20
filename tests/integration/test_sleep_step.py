from morgan_brain.models import Memory, MemorySource
from morgan_brain.sleep_step import SleepStep, SleepStepRequest
from tests.integration.test_sleep_runner import NOW, stack


def request(run_id="r", event_ids=None, cap=30):
    return SleepStepRequest.model_validate(
        {
            "schema_version": "morgan.sleep-step.v1",
            "action": "run",
            "user_id": "owner",
            "project": "p",
            "run_id": run_id,
            "event_ids": event_ids or [],
            "cap": cap,
        }
    )


async def add(gate, event):
    await gate.store(
        Memory(
            id=event,
            user_id="owner",
            project="p",
            content="synthetic",
            created_at=NOW,
            author_id="person:owner",
            source=MemorySource.USER_STATED,
        )
    )


async def test_replay_conflict_and_erase(tmp_path):
    path = tmp_path / "step.db"
    conn, gate, client, runner = stack(path)
    await add(gate, "a")
    req = request(event_ids=["a", "missing"])
    first = await SleepStep(runner).execute(req)
    assert (first.status, first.enqueued, first.rejected, client.calls) == ("ok", 1, 1, 1)
    conn.close()
    conn, gate, client, runner = stack(path)
    step = SleepStep(runner)
    assert await step.execute(request(event_ids=["missing", "a"])) == first
    conflict = await step.execute(request(event_ids=["a"], cap=20))
    assert conflict.error.code == "manifest_conflict"
    assert not await runner.abandon_step("owner", "p", "r")
    assert client.calls == 0
    await gate.forget(user_id="owner", project="p")
    revised = await step.execute(req)
    assert revised.receipt["redacted"] is True and revised.enqueued is None
    assert conn.execute("SELECT salt,manifest FROM sleep_step_claim").fetchone()[:] == ("", "")
    conn.close()


async def test_claim_recovery_busy_and_operator_abandon(tmp_path):
    conn, gate, _, runner = stack(tmp_path / "step.db")
    await add(gate, "a")
    await add(gate, "b")
    await runner.claim_step("owner", "p", "stranded", cap=30, event_ids=["a"])
    step = SleepStep(runner)
    assert (await step.execute(request(event_ids=["b"]))).error.code == "busy"
    assert await runner.abandon_step("owner", "p", "stranded")
    assert (await step.execute(request("stranded", ["a"]))).error.code == "abandoned"
    assert (await step.execute(request(event_ids=["b"]))).error.code == "manifest_conflict"
    final = await step.execute(request(event_ids=["a", "b"]))
    assert (final.status, final.enqueued, final.duplicates) == ("ok", 1, 1)
    conn.close()


async def test_cap_resumes_only_with_own_manifest(tmp_path):
    conn, gate, _, runner = stack(tmp_path / "step.db")
    await add(gate, "a")
    await add(gate, "b")
    step = SleepStep(runner)
    first = await step.execute(request(event_ids=["a", "b"], cap=1))
    assert first.receipt["deferred"] == 1
    resumed = await step.execute(request("next", ["a", "b"], cap=1))
    assert resumed.receipt["shown"] == 1
    assert resumed.duplicates == 2
    conn.close()
