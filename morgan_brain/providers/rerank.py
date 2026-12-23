"""An optional local reranker behind the common ``/rerank`` API (llama-server, TEI, Jina)."""

from __future__ import annotations

import asyncio
import json
import math
from time import monotonic
from typing import Any

import httpx
import structlog

from morgan_brain.providers.embeddings import _read_bounded

log = structlog.get_logger("rerank")

MAX_RESPONSE = 64 * 1024
DEADLINE = 3.0
COOLDOWN = 5.0
#: With less time than this left, a model is not asked at all.
MIN_SECONDS = 0.25


class LocalReranker:
    """Reorders a short list, or says it could not: search never depends on it."""

    def __init__(self, endpoint: str, model: str) -> None:
        self._url = f"{endpoint}/rerank"
        self._model = model
        self._one_at_a_time = asyncio.Lock()
        self._retry_after = 0.0

    async def order(
        self, query: str, documents: list[str], *, seconds: float = math.inf
    ) -> list[int] | None:
        """Positions in *documents*, best first; ``None`` when the model did not answer in time.

        *seconds* is what the caller has left, when that is less than ``DEADLINE``.
        """
        budget = min(DEADLINE, seconds)
        if monotonic() < self._retry_after or seconds < MIN_SECONDS:
            return None
        try:
            async with asyncio.timeout(budget), self._one_at_a_time:
                scores = await self._scores(query, documents)
        except (
            httpx.HTTPError,
            TimeoutError,
            ValueError,
            TypeError,
            RecursionError,
            OverflowError,  # isfinite() of an integer too large for a float
        ) as exc:
            log.warning("rerank.skipped", error_type=type(exc).__name__)
            # Every space shares this model: one hurried caller must not silence it for the rest.
            if budget == DEADLINE or not isinstance(exc, TimeoutError):
                self._retry_after = monotonic() + COOLDOWN
            return None
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))

    async def _scores(self, query: str, documents: list[str]) -> list[float]:
        async with (
            httpx.AsyncClient(trust_env=False, follow_redirects=False) as client,
            client.stream(
                "POST",
                self._url,
                json={"model": self._model, "query": query, "documents": documents},
                headers={"Accept-Encoding": "identity"},
                timeout=DEADLINE,
            ) as response,
        ):
            response.raise_for_status()
            body = await _read_bounded(response, MAX_RESPONSE)
        return _ordered_scores(json.loads(body), len(documents))


def _ordered_scores(payload: Any, count: int) -> list[float]:
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("Rerank response does not match the requested documents")
    scores: dict[int, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Invalid rerank item")
        index, score = row.get("index"), row.get("relevance_score")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < count
            or index in scores
        ):
            raise ValueError("Invalid or duplicate rerank index")
        if (
            isinstance(score, bool)
            or not isinstance(score, int | float)
            or not math.isfinite(score)
        ):
            raise ValueError("Invalid rerank score")
        scores[index] = float(score)
    return [scores[i] for i in range(count)]
