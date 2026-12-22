"""Reproduce a synthetic retrieval comparison without accessing any real handbook."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import median
from time import perf_counter

from morgan_brain.logging_setup import configure_logging
from morgan_brain.providers.embeddings import OpenAICompatEmbedder, RetryBudget
from morgan_brain.team_handbook import Chunk, HandbookEmbedding, HandbookIndex

# Frozen, invented corpus and evaluation cases. Do not tune on these examples.
PAGES = {
    "deploy": "Deployment promotion requires sign-off from the duty release captain.",
    "rollback": "Rollback: restore the previous release marker before restarting workers.",
    "rotation": "Rotate access credentials by issuing a second key, then revoke the first.",
    "ingress": "OPS-142: shed ingress traffic and page networking when packet loss exceeds 5%.",
    "ingress-archive": "OPS-1420: packet loss report; obsolete instructions for the old gateway.",
    "backup": "Recover the database from its latest verified snapshot before promoting a replica.",
    "parallel": "Restore drill for a sandbox database. The replica is intentionally disconnected.",
    "calendar": "The employee calendar lists office closures and holidays by country.",
    "expenses": "Expense claims require itemized receipts uploaded before month end.",
    "handover": "Передача дежурства: новый дежурный проверяет открытые инциденты и алерты.",
    "policies": "Политика доступа: доступ к рабочим пространствам выдает администратор.",
    "cafe": "Cafeteria lunch vouchers are available at the reception desk.",
    "branch": "Pull requests against the handbook need two reviewers before merge.",
    "region": "Route EU customer records exclusively to the Frankfurt deployment.",
}


@dataclass(frozen=True)
class Probe:
    name: str
    kind: str
    query: str
    expected: str | None


PROBES = (
    Probe("ticket-case", "exact", "ops-142", "ingress"),
    Probe("ticket-distractor", "exact", "OPS-142 packet loss report obsolete gateway", "ingress"),
    Probe("ticket-longer", "exact", "OPS-1420", "ingress-archive"),
    Probe("restore", "literal", "rollback release marker", "rollback"),
    Probe("expenses", "literal", "itemized receipts", "expenses"),
    Probe("handover", "literal", "передача дежурства инциденты", "handover"),
    Probe("deployment", "paraphrase", "who can authorize a production rollout?", "deploy"),
    Probe("undo", "paraphrase", "undo a bad rollout", "rollback"),
    Probe(
        "replace-key", "paraphrase", "how do I replace an API secret without downtime?", "rotation"
    ),
    Probe("db-failure", "paraphrase", "how to bring back lost rows after a crash?", "backup"),
    Probe("closures", "paraphrase", "when is the company closed for vacation?", "calendar"),
    Probe("review", "paraphrase", "who must approve documentation changes?", "branch"),
    Probe("language-ru-en", "cross_language", "Как вернуть прошлый релиз?", "rollback"),
    Probe(
        "language-en-ru", "cross_language", "What do I check when taking over on-call?", "handover"
    ),
    Probe("missing", "unanswerable", "celestial telescope focal calibration", None),
    Probe("near-miss", "unanswerable", "how do I buy a cafeteria meal subscription?", None),
    Probe("unknown-ticket", "unanswerable", "OPS-8195", None),
    Probe("missing-language", "unanswerable", "Как оформить компенсацию за перелёт?", None),
)


@dataclass(frozen=True)
class Result:
    probe: Probe
    matches: tuple[str, ...]
    duration_ms: float


def score(results: Sequence[Result]) -> dict[str, float | int | None]:
    answered = [row for row in results if row.probe.expected is not None]
    missing = [row for row in results if row.probe.expected is None]
    ranks = [
        next((rank for rank, match in enumerate(row.matches, 1) if match == row.probe.expected), 0)
        for row in answered
    ]
    return {
        "answerable": len(answered),
        "unanswerable": len(missing),
        "hit_at_1": sum(rank == 1 for rank in ranks),
        "hit_at_3": sum(0 < rank <= 3 for rank in ranks),
        "mrr_at_5": sum(1 / rank for rank in ranks if rank) / len(ranks) if ranks else None,
        "false_returns": sum(bool(row.matches) for row in missing),
        "median_ms": median(row.duration_ms for row in results) if results else None,
    }


async def evaluate(config: HandbookEmbedding) -> dict[str, object]:
    chunks = tuple(
        Chunk("synthetic", "", f"{name}.md", "", 1, 1, text) for name, text in PAGES.items()
    )
    embedder = OpenAICompatEmbedder(
        config.local_endpoint(),
        config.model,
        budget=RetryBudget(5, 1, 0.1, 0.2, 3),
        setting="benchmark endpoint",
        key_setting="unused",
        trust_env=False,
    )
    modes = {}
    index = HandbookIndex(chunks, embedder)
    for mode in ("lexical_only", "hybrid"):
        if mode == "hybrid":
            await index.prepare()
        rows = []
        for probe in PROBES:
            started = perf_counter()
            result = await index.search(probe.query, 5)
            elapsed = (perf_counter() - started) * 1_000
            if result["mode"] != mode or not isinstance(result["matches"], list):
                raise RuntimeError(f"Benchmark did not execute in requested mode: {mode}")
            matches = tuple(item["path"].removesuffix(".md") for item in result["matches"])
            rows.append(Result(probe, matches, elapsed))
        modes[mode] = {
            "overall": score(rows),
            "by_kind": {
                kind: score([row for row in rows if row.probe.kind == kind])
                for kind in sorted({probe.kind for probe in PROBES})
            },
            "rows": [asdict(row) for row in rows],
        }
    return {"model": config.model, "pages": len(PAGES), "limit": 5, "modes": modes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Trusted local /v1 (literal loopback)")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    configure_logging()
    config = HandbookEmbedding(endpoint=args.endpoint, model=args.model)
    print(json.dumps(asyncio.run(evaluate(config)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
