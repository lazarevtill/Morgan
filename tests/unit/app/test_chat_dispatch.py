"""Only dispatch an answer if the turn can still be stored after maintenance."""

from contextlib import closing
from dataclasses import replace

import pytest

from morgan_brain.app.chat import TurnRequest
from morgan_brain.app.strict_context import StrictContextError
from morgan_brain.memory import snapshot
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.erasure import StoreInterruptedByForget
from tests.unit.app import test_chat_atomic as atomic
from tests.unit.app import test_strict_context as strict


@pytest.fixture
def interrupted_turn(tmp_path):
    path = str(tmp_path / "turn.db")
    with closing(open_db(path)) as reader, closing(open_db(path)) as other:
        controller, _, _ = strict.stack(other)

        async def forget():
            assert not reader.in_transaction
            version = controller.data_version()
            snapshot.take(path, into=tmp_path, reason="forget", clock=lambda: atomic.NOW)
            await controller.forget(user_id="owner", project="personal", unchanged_since=version)

        yield reader, forget


async def test_forget_during_recall_skips_default_answer(interrupted_turn):
    conn, forget = interrupted_turn

    async def during_recall(call):
        if call == 1:
            await forget()

    async def unexpected_answer():
        pytest.fail("Dispatched an answer after forget")

    embedder = atomic.ControlledEmbedder(conn, hook=during_recall)
    _, _, _, chat = atomic.stack(conn, embedder, client_hook=unexpected_answer)
    with pytest.raises(StoreInterruptedByForget, match="retry explicitly"):
        await chat.ask(user_id="owner", project="personal", text="Tea?")
    assert embedder.calls == 2  # Recall still retries the query.
    atomic.assert_empty(conn)


@pytest.mark.parametrize("valid", [True, False])
async def test_forget_during_final_count_preserves_prior_errors(interrupted_turn, valid):
    conn, forget = interrupted_turn

    class Counter(strict.FakeExactBackend):
        async def count_request(self, messages, *, request):
            count = await super().count_request(messages, request=request)
            if len(self.counted) == 2:
                await forget()
                return replace(count, exact=valid)
            return count

    backend = Counter()
    gate, _, chat = strict.stack(conn, backend)
    await strict.source(gate)
    with pytest.raises(StrictContextError) as exc:
        await chat.ask_evidence(TurnRequest(user_id="owner", project="personal", text="Tea?"))
    assert exc.value.reason == (
        "store_interrupted_by_forget" if valid else "token_counter_unavailable"
    )
    assert exc.value.evidence_ids == []
    assert len(backend.counted) == 2
    assert not backend.generated
    atomic.assert_empty(conn)
