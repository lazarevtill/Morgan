"""The embedding adapter returns vectors in the order of its inputs, not the server's.

Each item of an OpenAI-compatible ``/embeddings`` response carries the ``index`` of the input
it embeds; the order of the list itself is not promised. The first request a process sends
carries the caller's texts and the five fingerprint strings together and is split by
position, so an adapter that trusted list order would hand the caller a fingerprint vector.
"""

from __future__ import annotations

import json

import pytest

from morgan_brain.providers.embeddings import OpenAICompatEmbedder, RetryBudget
from morgan_brain.providers.wire import ProviderReplyInvalid
from tests.fakes import model_server, raw_model_server


async def test_vectors_come_back_in_input_order_when_the_server_reorders_them() -> None:
    texts = ["first", "second", "third"]
    with model_server(embedding_dim=4) as url:
        in_order = await _embedder(url).embed_batch(texts)
    with model_server(embedding_dim=4, reorder=True) as url:
        reordered = await _embedder(url).embed_batch(texts)

    assert len(set(map(tuple, in_order))) == 3
    assert reordered == in_order


@pytest.mark.parametrize(
    "data",
    [
        [{"index": 1, "embedding": [1.0]}],
        [{"index": 0, "embedding": [1.0]}] * 2,
        [{"index": 0, "embedding": ["1.0"]}],
        [{"index": 0, "embedding": [float("nan")]}],
        [{"index": 0}],
    ],
)
async def test_a_vector_that_does_not_belong_to_the_input_is_refused(
    data: list[dict[str, object]],
) -> None:
    body = json.dumps({"data": data}).encode()
    reply = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
    with (
        raw_model_server(lambda _: reply) as url,
        pytest.raises(ProviderReplyInvalid, match="MORGAN_EMBEDDING_ENDPOINT"),
    ):
        await _embedder(url).embed("secret words")


def _embedder(url: str) -> OpenAICompatEmbedder:
    return OpenAICompatEmbedder(
        url,
        "m",
        budget=RetryBudget(
            seconds=10.0,
            unreachable_seconds=1.0,
            backoff_seconds=0.05,
            backoff_cap_seconds=2.0,
            attempt_seconds=10.0,
        ),
        setting="MORGAN_EMBEDDING_ENDPOINT",
        key_setting="MORGAN_LLM_API_KEY",
    )
