"""The live embedding adapter — an OpenAI-compatible ``/embeddings`` client.

This lives in ``providers/adapters/`` because that is where the invariant puts it: nothing
above the provider layer talks to a model endpoint. It previously sat in
``modules/memory/indexing/embedder.py`` under the name ``OllamaEmbedder``, holding a
module-level ``import httpx`` two layers above the seam, while a correctly-placed
``OpenAICompatEmbedder`` in ``openai_compat.py`` went uncalled from the day it was written.
One of them had to go; the one that shipped is the one that stayed.

``providers/factory.py::build_embedder`` is the only caller — the single decision point
between this and the deterministic hash stub.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass
from typing import Any

import httpx
import structlog

from morgan_brain.providers.redaction import ResponseRedactor
from morgan_brain.providers.wire import (
    EmbedOutcome,
    Outcome,
    ProviderRefused,
    ProviderReplyInvalid,
    ProviderUnreachable,
    is_refusal,
)

log = structlog.get_logger("embed")

#: What a 501 means to an embedding request: the server has no embedding model to answer with.
_NO_EMBEDDINGS = (
    "the server does not serve embeddings, as a llama-server started without --embeddings "
    "does; point MORGAN_EMBEDDING_ENDPOINT at one that does"
)

#: How much longer than its own timeouts an attempt's overall bound waits. httpx's connect
#: and read timeouts fire first when a connect or the answer stalls, so the failure is named
#: for what stalled; the bound catches only an answer that keeps arriving a byte at a time,
#: which restarts httpx's read timeout with every byte.
BOUND_GRACE_SECONDS = 0.25


@dataclass(frozen=True)
class RetryBudget:
    """How long one embedding call may take, by what went wrong. Every value is in seconds.

    ``seconds`` bounds the wall time of the whole call, attempts and backoff included, counted
    from the moment its HTTP client is built: a command's budget or an import's.
    ``unreachable_seconds`` bounds it, counted from the same start, while no connection has been
    made. The first wait between attempts is ``backoff_seconds``, doubling each time up to
    ``backoff_cap_seconds``; a retry is made only while ``backoff_seconds`` of the budget is left
    for it, the wait before it shrinking to leave that. One attempt takes at most
    ``attempt_seconds`` and never longer than what is left of the budget, so the budget bounds
    the call's wall time -- but for an answer that trickles in a byte at a time, which is cut
    off ``BOUND_GRACE_SECONDS`` later.
    """

    seconds: float
    unreachable_seconds: float
    backoff_seconds: float
    backoff_cap_seconds: float
    attempt_seconds: float


class _AttemptCounter:
    """How many attempts ``_retried`` has made so far, visible to ``embed_batch`` once it
    returns or raises -- an exception carries no attempt count of its own, and the count is
    wanted on every path the call can end on, not only the one that names it in a message."""

    def __init__(self) -> None:
        self.value = 0


class OpenAICompatEmbedder:
    """Embeddings over any OpenAI-compatible ``/embeddings`` endpoint.

    Works against llama-server (the default), Ollama's ``/v1`` shim, vLLM, or a hosted
    provider — the wire format is the same and only the endpoint URL differs.

    Implements the memory layer's ``Embedder`` protocol (``embed`` / ``embed_batch``), not the
    batch-only ``aembed`` shape of the deleted duplicate: the memory store embeds one memory at
    a time on the write path and a list at index-rebuild time.

    A failure that may pass is retried within *budget*, and the error raised once it is spent
    says which kind it was (``ProviderUnreachable.outcome``). **Unreachable** -- no connection
    was made (``ConnectError``, ``ConnectTimeout``, a DNS failure) -- is given
    ``budget.unreachable_seconds``: a host that is off does not start answering. **Slow** -- a
    connection was made, and the answer did not come in time, came as a 5xx or a 429, or was
    cut off (``ReadTimeout``, ``ReadError``, ``RemoteProtocolError``) -- is given
    ``budget.seconds``: a cold host loading its model looks exactly like this. Once an attempt
    of a call has connected, a later connect failure is the same host flapping, and counts as
    slow. Any other 4xx, a 501 (no embeddings are served there) or a redirect is
    ``ProviderRefused`` at once: the same request gets the same answer. The error once a budget
    is spent names the last failure that said what went wrong -- a timeout says only that time
    ran out, so it is named only when every failure was one.

    Args:
        endpoint:    Base URL of the OpenAI-compatible endpoint.
        model:       Embedding model name.
        budget:      How long a call may retry, and how long each attempt may take.
        setting:     The variable that addresses ``endpoint``, named when it fails.
        key_setting: The variable whose value is sent as ``api_key``, named on a 401 or 403 --
                     ``MORGAN_LLM_API_KEY`` or ``MORGAN_EMBEDDING_API_KEY``, whichever the
                     factory's ``embedding_key_of`` chose for *endpoint*; never
                     ``MORGAN_API_KEY``, which points the other way.
        api_key:     Outbound bearer token, if the endpoint enforces one (llama-server's
                     ``--api-key``). ``None``/empty sends no ``Authorization`` header.
        headers:     Extra request headers, merged in after ``Authorization``. Empty by
                     default; ``doctor --vectors --clients N`` tags each client's requests
                     with one, so a comparison can be correlated with the host's own logs,
                     and a test double can answer one client differently from another.
        max_response_bytes: When set, require an identity-coded response within this
                            size and a complete batch with distinct input indices.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        budget: RetryBudget,
        setting: str,
        key_setting: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        trust_env: bool = True,
        max_response_bytes: int | None = None,
    ) -> None:
        self._url = endpoint.rstrip("/") + "/embeddings"
        self._model = model
        self._budget = budget
        self._redact = ResponseRedactor(api_key or "")
        # headers first, Authorization last: a caller's extra headers must never be able to
        # replace the key this adapter was built with, whatever name it uses.
        self._headers = dict(headers) if headers else {}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._setting = setting
        self._key_setting = key_setting
        self._trust_env = trust_env
        self._max_response_bytes = max_response_bytes

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # The whole call, client construction included: 1a's availability trigger reads this
        # line, and a slow client build is no less a cost to the caller waiting on an answer.
        call_started = time.monotonic()
        attempts = _AttemptCounter()
        # "error" until proven otherwise: a call that raises must never be logged "ok", and an
        # exception this adapter does not classify (a malformed 200 reply, say) must still log
        # something truthful rather than fall through to the initial value of a happier default.
        outcome: EmbedOutcome = "error"
        try:
            # One client for every attempt of the call. Building it loads a TLS context,
            # 0.2-0.5 s on a loaded Windows machine, which is no part of waiting for an answer:
            # the retry budget's own clock starts once it is built, in `_retried`.
            async with httpx.AsyncClient(trust_env=self._trust_env) as client:
                result = await self._retried(client, texts, attempts)
        except ProviderRefused:
            outcome = "refused"
            raise
        except ProviderUnreachable as exc:
            outcome = exc.outcome
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise ProviderReplyInvalid(self._url, self._setting, error=type(exc).__name__) from exc
        else:
            outcome = "ok"
            return result
        finally:
            # Never the input text or the key: `inputs` is a count, and every other field is
            # a number or one of the five outcome words.
            log.info(
                "embed.done",
                latency_ms=round((time.monotonic() - call_started) * 1000, 1),
                attempts=attempts.value,
                inputs=len(texts),
                outcome=outcome,
            )

    async def _retried(
        self, client: httpx.AsyncClient, texts: list[str], attempts: _AttemptCounter
    ) -> list[list[float]]:
        """Attempt the request until it succeeds, is refused, or the budget for what went
        wrong is spent. The budget counts from here, with *client* already built. *attempts*
        is updated with each try, so ``embed_batch`` can log the count on every path: an
        exception carries no attempt count of its own."""
        started = time.monotonic()
        budget = self._budget
        connected = False
        backoff = budget.backoff_seconds
        named: Exception | None = None
        while True:
            attempts.value += 1
            elapsed = time.monotonic() - started
            timeout = min(budget.attempt_seconds, budget.seconds - elapsed)
            outcome: Outcome
            error: Exception
            try:
                return await self._attempt(
                    client,
                    texts,
                    timeout=timeout,
                    connect_timeout=timeout
                    if connected
                    else min(timeout, budget.unreachable_seconds - elapsed),
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                outcome, error = ("slow" if connected else "unreachable"), exc
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                TimeoutError,
            ) as exc:
                connected = True
                outcome, error = "slow", exc
            except httpx.HTTPStatusError as exc:
                connected = True
                if is_refusal(exc.response.status_code):
                    raise self._refused(exc.response) from exc
                outcome, error = "slow", exc
            except httpx.TransportError as exc:
                # An address httpx cannot send to at all (no scheme, a malformed proxy): no
                # retry changes that, and the setting that holds it is what to check.
                raise ProviderUnreachable(
                    self._url,
                    f"{type(exc).__name__}: {self._redact(str(exc))}",
                    setting=self._setting,
                ) from exc

            if named is None or not _timed_out(error) or _timed_out(named):
                named = error
            elapsed = time.monotonic() - started
            # One more attempt is made while it can still be given the first wait's length of
            # the budget; the wait before it shrinks to leave it that. A backoff that ran past
            # the budget gave up at about half of it, on a host about to answer.
            room = (
                (
                    min(budget.seconds, budget.unreachable_seconds)
                    if outcome == "unreachable"
                    else budget.seconds
                )
                - elapsed
                - budget.backoff_seconds
            )
            if room <= 0:
                raise ProviderUnreachable.retried(
                    self._url,
                    setting=self._setting,
                    outcome=outcome,
                    error=_name(named),
                    said=self._said(named),
                    attempts=attempts.value,
                    seconds=elapsed,
                ) from error
            await asyncio.sleep(min(backoff, room))
            backoff = min(backoff * 2, budget.backoff_cap_seconds)

    async def _attempt(
        self,
        client: httpx.AsyncClient,
        texts: list[str],
        *,
        # ASYNC109 wants a cancel scope instead of a timeout parameter; the value goes to both
        # httpx and asyncio.timeout below, which is that scope.
        timeout: float,  # noqa: ASYNC109
        connect_timeout: float,
    ) -> list[list[float]]:
        """One request. httpx's timeouts end a stalled connect or read; ``asyncio.timeout``
        bounds the whole attempt, a grace later, because httpx's read timeout restarts with
        every chunk."""
        limits = httpx.Timeout(timeout, connect=connect_timeout)
        async with asyncio.timeout(timeout + BOUND_GRACE_SECONDS):
            if self._max_response_bytes is not None:
                return await self._bounded_attempt(client, texts, limits, self._max_response_bytes)
            resp = await client.post(
                self._url,
                json={"model": self._model, "input": texts},
                headers=self._headers,
                timeout=limits,
            )
            resp.raise_for_status()
        # Each item names the input it embeds; the order of the list is not promised. A
        # caller that sends several texts at once -- the first request a process sends
        # carries the fingerprint strings behind the caller's own -- splits them by position.
        return _ordered_vectors(resp.json(), len(texts))

    async def _bounded_attempt(
        self, client: httpx.AsyncClient, texts: list[str], limits: httpx.Timeout, cap: int
    ) -> list[list[float]]:
        async with client.stream(
            "POST",
            self._url,
            json={"model": self._model, "input": texts},
            headers={**self._headers, "Accept-Encoding": "identity"},
            timeout=limits,
        ) as response:
            # Do not read error bodies for this optional model; retry and refusal still
            # depend on the status code. On success, cap data before decoding JSON.
            response.raise_for_status()
            body = await _read_bounded(response, cap)
        return _ordered_vectors(json.loads(body), len(texts))

    def _refused(self, response: httpx.Response) -> ProviderRefused:
        status = response.status_code
        setting = self._key_setting if status in (401, 403) else self._setting
        hint = _NO_EMBEDDINGS if status == 501 else ""
        return ProviderRefused(
            self._url,
            status,
            setting,
            detail=self._redact(response.text) if self._max_response_bytes is None else "",
            hint=hint,
        )

    def _said(self, error: Exception) -> str:
        """What *error* said, to follow its name, redacted and cut like a server's answer: httpx
        quotes a malformed line of the answer in it, whatever that line carried. Nothing for a
        status, whose name is the whole of it; a timeout says nothing."""
        if isinstance(error, httpx.HTTPStatusError):
            return ""
        return self._redact(str(error))


async def _read_bounded(response: httpx.Response, cap: int) -> bytearray:
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise ValueError("Expected an identity-coded embedding response")
    length = response.headers.get("content-length")
    if length is not None and int(length) > cap:
        raise ValueError("Embedding response exceeds byte limit")
    body = bytearray()
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > cap:
            raise ValueError("Embedding response exceeds byte limit")
        body.extend(chunk)
    return body


def _ordered_vectors(payload: Any, count: int) -> list[list[float]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or len(data) != count:
        raise ValueError("Embedding response does not match the requested batch")
    vectors: dict[int, list[float]] = {}
    for item in data:
        if not isinstance(item, dict):
            raise TypeError("Invalid embedding item")
        index = item.get("index")
        vector = item.get("embedding")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < count
            or index in vectors
        ):
            raise ValueError("Invalid or duplicate embedding input index")
        if not isinstance(vector, list):
            raise TypeError("Invalid embedding vector")
        if not all(_is_component(value) for value in vector):
            raise ValueError("Invalid embedding component")
        vectors[index] = vector
    return [vectors[index] for index in range(count)]


def _is_component(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    # An integer too large for a float cannot be stored as one.
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) < 1e38


def _timed_out(error: Exception) -> bool:
    """Whether *error* says only that time ran out: httpx's timeouts and the attempt's bound."""
    return isinstance(error, httpx.TimeoutException | TimeoutError)


def _name(error: Exception) -> str:
    """How a failure is named in its error: ``HTTP 503`` for a status, ``ReadTimeout`` for the
    attempt's bound, else the exception's class, such as ``ConnectError``. The bound fires
    only after httpx's own connect timeout would have, so the connection was made and the
    answer was what did not arrive -- what httpx calls a ``ReadTimeout``."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    if isinstance(error, TimeoutError):
        return "ReadTimeout"
    return type(error).__name__
