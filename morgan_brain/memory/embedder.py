"""Memory-layer Embedder protocol (``embed`` / ``embed_batch``) and the hash stub.

The protocol and the deterministic fake live here; the live HTTP implementation lives in
``providers/adapters/embeddings.py``, because nothing above the provider layer may talk to
a model endpoint. ``providers/factory.py::build_embedder`` is the single seam that picks
between the two.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    async def embed(self, text: str) -> list[float]:
        """Embed one input text."""
        raise NotImplementedError

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed the texts in input order."""
        raise NotImplementedError


def hash_vector(text: str, dim: int) -> list[float]:
    """The hash backend's vector of *text*: the same on every machine and in every process."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [digest[i % len(digest)] / 255.0 for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


class FakeEmbedder:
    """Deterministic hash-based embeddings. Not semantically meaningful, but stable and
    content-sensitive — enough to test storage, retrieval plumbing, and ranking determinism."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    async def embed(self, text: str) -> list[float]:
        return hash_vector(text, self._dim)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]
