"""Offline, research-only evidence-ranking ablation; not Hindsight or serving code."""

from __future__ import annotations

import argparse
import calendar
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, NamedTuple, cast

from morgan_brain.eval.longmemeval_retrieval import SHA256
from morgan_brain.team_handbook import (
    CHUNK_CHARS,
    IDENTIFIER,
    RRF_K,
    Chunk,
    HandbookIndex,
    _LexicalIndex,
    _terms,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_RECEIPT = "docs/measurements/2026-12-team-handbook-full-corpora.json"
SALT = "morgan-hindsight-v1/"
K = 5
CONTEXT_TOKENS = 1024
INPUT_TOKENS = 250_000
CANDIDATE_SLOTS = 20
GRAPH_SEEDS = 3
GRAPH_DEPTH = 2
GRAPH_TERMS = 16
GRAPH_MAX_DF = 8
GRAPH_MAX_VISITS = GRAPH_SEEDS * GRAPH_DEPTH * GRAPH_TERMS * GRAPH_MAX_DF
# Every comparison arm receives at most twenty ranked candidate slots in total.
ARMS: dict[str, tuple[int, int, int, int]] = {
    "lexical": (20, 0, 0, 0),
    "semantic": (0, 20, 0, 0),
    "hybrid": (10, 10, 0, 0),
    "hybrid_graph": (7, 7, 6, 0),
    "hybrid_time": (7, 7, 0, 6),
    "hybrid_graph_time": (5, 5, 5, 5),
}
TokenCount = Callable[[str], int]
Scope = tuple[str, str, str]


@dataclass(frozen=True)
class Evidence:
    session: str
    ordinal: int
    text: str
    published: date
    scope: Scope
    current: bool = True

    def serialized(self) -> str:
        """Measure complete experimental evidence envelope, not text alone."""
        return (
            json.dumps(
                {
                    "source": self.session,
                    "chunk": self.ordinal,
                    "published": self.published.isoformat(),
                    "text": self.text,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )


def eligible(records: list[Evidence], scope: Scope, observed: date) -> list[Evidence]:
    """Filter before any index or embedder. Research fixture, not an ACL API."""
    return [r for r in records if r.scope == scope and r.current and r.published <= observed]


def dataset_date(value: str) -> date:
    return date.fromisoformat(value[:10].replace("/", "-"))


def frozen_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """4 answerable + up to 2 annotated abstentions per released question type."""
    grouped: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["question_type"], row["question_id"].endswith("_abs"))].append(row)
    selected = []
    for (_, abstain), group in sorted(grouped.items()):
        order = sorted(
            group, key=lambda r: hashlib.sha256((SALT + r["question_id"]).encode()).digest()
        )
        selected.extend(order[: 2 if abstain else 4])
    return selected


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the pinned LongMemEval-S release")
    rows = json.loads(path.read_bytes())
    if len(rows) != 500 or len({r["question_id"] for r in rows}) != 500:
        raise ValueError("Expected the complete set of 500 unique questions")
    return cast(list[dict[str, Any]], rows)


def chunks_for(row: dict[str, Any], scope: Scope) -> list[Evidence]:
    records = []
    for identifier, timestamp, turns in zip(
        row["haystack_session_ids"], row["haystack_dates"], row["haystack_sessions"], strict=True
    ):
        ordinal = 0
        for turn in turns:
            content = f"{turn['role']}: {turn['content']}"
            for offset in range(0, len(content), CHUNK_CHARS):
                records.append(
                    Evidence(
                        identifier,
                        ordinal,
                        content[offset : offset + CHUNK_CHARS],
                        dataset_date(timestamp),
                        scope,
                    )
                )
                ordinal += 1
    return records


def multi_fuse(query: str, exact: list[int], rankings: list[list[int]]) -> list[int]:
    """Extend the actual handbook RRF ordering to more arms; same k/tie rules."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (RRF_K + rank)
    if IDENTIFIER.fullmatch(query.strip()):
        scores = {i: score for i, score in scores.items() if exact[i]}
    return sorted(scores, key=lambda i: (-exact[i], -scores[i], i))


def _graph_postings(records: list[Evidence]) -> tuple[list[set[str]], dict[str, list[int]]]:
    terms = [set(_terms(r.text)) for r in records]
    posts: dict[str, list[int]] = defaultdict(list)
    for index, document_terms in enumerate(terms):
        for key in document_terms:
            posts[key].append(index)
    return terms, posts


def _graph_next(
    records: list[Evidence],
    terms: list[set[str]],
    posts: dict[str, list[int]],
    frontier: list[int],
    seen: set[int],
) -> tuple[Counter[int], int]:
    next_scores: Counter[int] = Counter()
    visits = 0
    for seed in frontier:
        keys = sorted(
            (key for key in terms[seed] if 2 <= len(posts[key]) <= GRAPH_MAX_DF),
            key=lambda key: (len(posts[key]), key),
        )[:GRAPH_TERMS]
        for key in keys:
            for index in posts[key]:
                visits += 1
                if index not in seen and records[index].session != records[seed].session:
                    next_scores[index] += 1
    return next_scores, visits


def _ordered_counts(counts: Counter[int]) -> list[int]:
    return sorted(counts, key=lambda i: (-counts[i], i))


def graph_rank(records: list[Evidence], seeds: list[int]) -> tuple[list[int], int]:
    """Bounded two-hop exact rare-term proxy, not an entity extractor/semantic graph."""
    terms, posts = _graph_postings(records)
    scores: Counter[int] = Counter()
    frontier = list(dict.fromkeys(seeds))[:GRAPH_SEEDS]
    seen = set(frontier)
    visits = 0
    for depth in range(GRAPH_DEPTH):
        next_scores, visited = _graph_next(records, terms, posts, frontier, seen)
        visits += visited
        ordered = _ordered_counts(next_scores)
        for index in ordered:
            scores[index] += (GRAPH_DEPTH - depth) * next_scores[index]
        seen.update(ordered)
        frontier = ordered[:GRAPH_SEEDS]
    if visits > GRAPH_MAX_VISITS:
        raise ValueError("Graph work bound exceeded")
    return _ordered_counts(scores), visits


MONTHS = {calendar.month_name[i].lower(): i for i in range(1, 13)}
MONTH_YEAR = re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(20\d{2})\b", re.IGNORECASE)
YEAR = re.compile(r"\b(20\d{2})\b")


def time_window(query: str, observed: date) -> tuple[date, date] | None:
    """Conservative publication-date proxy; not event extraction or bitemporal reasoning."""
    lower = query.casefold()
    match = MONTH_YEAR.search(lower)
    if match:
        month, year = MONTHS[match[1]], int(match[2])
        return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
    years = set(YEAR.findall(lower))
    if len(years) == 1:
        year = int(next(iter(years)))
        return date(year, 1, 1), date(year, 12, 31)
    if years:
        return None
    if re.search(r"\blast month\b", lower):
        end = observed.replace(day=1) - timedelta(days=1)
        return end.replace(day=1), end
    if re.search(r"\blast week\b", lower):
        end = observed - timedelta(days=observed.weekday() + 1)
        return end - timedelta(days=6), end
    if re.search(r"\blast year\b", lower):
        return date(observed.year - 1, 1, 1), date(observed.year - 1, 12, 31)
    if re.search(r"\byesterday\b", lower):
        previous = observed - timedelta(days=1)
        return previous, previous
    return None


def time_rank(
    records: list[Evidence], order: list[int], window: tuple[date, date] | None
) -> list[int]:
    if window is None:
        return []
    return [index for index in order if window[0] <= records[index].published <= window[1]]


def pack(
    records: list[Evidence],
    ranking: list[int],
    count: TokenCount,
    budget: int = CONTEXT_TOKENS,
    k: int = K,
) -> tuple[list[int], int, bool]:
    """Dedup by session. Never exceed serialized evidence budget, even first hit."""
    selected: list[int] = []
    seen: set[str] = set()
    envelope = ""
    spent = count(envelope)
    limited = False
    for index in ranking:
        item = records[index]
        if item.session in seen:
            continue
        if len(selected) == k:
            break
        candidate = envelope + item.serialized()
        tokens = count(candidate)
        if tokens > budget:
            limited = True
            continue
        selected.append(index)
        seen.add(item.session)
        envelope, spent = candidate, tokens
    return selected, spent, limited


def metrics(gold: set[str], ranking: list[str]) -> dict[str, float | bool]:
    hits = [rank for rank, value in enumerate(ranking[:K], 1) if value in gold]
    return {
        "recall": len(set(ranking[:K]) & gold) / len(gold),
        "mrr": 1 / hits[0] if hits else 0.0,
        "complete": gold <= set(ranking[:K]),
    }


def session_order(records: list[Evidence], ranking: list[int]) -> list[str]:
    return list(dict.fromkeys(records[i].session for i in ranking))


def model_assets(directory: Path) -> tuple[Any, Any, TokenCount]:
    """No fetch; verify against canonical existing public model receipt."""
    try:
        importlib.import_module("numpy")
        importlib.import_module("onnxruntime")
        tokenizer_class = importlib.import_module("tokenizers").Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "The offline benchmark needs locally available numpy, onnxruntime and tokenizers"
        ) from exc

    expected = json.loads((ROOT / MODEL_RECEIPT).read_text(encoding="utf-8"))["runs"][0]
    for filename, field in (
        ("model.onnx", "model_sha256"),
        ("tokenizer.json", "vocabulary_file_sha256"),
    ):
        with (directory / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[field]:
                raise ValueError("Local model artifact differs from canonical receipt")
    spec = importlib.util.spec_from_file_location(
        "hindsight_benchmark_embedding_helper",
        ROOT / "examples/team-memory/handbook_full_corpus.py",
    )
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load offline embedding helper")
    helper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)
    session, tokenizer = helper.model(directory, 2)  # CPU only, 128-token embed truncation
    counter = tokenizer_class.from_file(str(directory / "tokenizer.json"))
    counter.no_truncation()
    counter.no_padding()
    return (
        helper,
        (session, tokenizer),
        lambda text: len(counter.encode(text, add_special_tokens=False).ids),
    )


class _ResearchHandbookRank(HandbookIndex):
    """Reuse the inherited rank primitive without constructing a serving index."""

    @classmethod
    def fuse(
        cls, query: str, lexical: list[int], semantic: list[int], exact: list[int]
    ) -> list[int]:
        return super()._rank(query, lexical, semantic, exact)


class RankPanel(NamedTuple):
    ranks: dict[str, list[int]]
    graph_visits: int
    time_window_parsed: bool
    timing_ms: dict[str, float]
    used_slots: dict[str, int]


def _candidate_arms(
    records: list[Evidence], query: str, observed: date, dense: list[int]
) -> tuple[tuple[list[int], ...], list[int], int, bool, dict[str, float]]:
    timing = {}
    start = perf_counter()
    chunks = tuple(Chunk("", "", "", "", 1, 1, item.text) for item in records)
    lexical, exact = _LexicalIndex(chunks).rank(query)
    baseline = _ResearchHandbookRank.fuse(query, lexical, dense, exact)
    timing["lexical_index_and_seed_ms"] = (perf_counter() - start) * 1000
    start = perf_counter()
    graph, visits = graph_rank(records, baseline[:GRAPH_SEEDS])
    timing["graph_index_and_rank_ms"] = (perf_counter() - start) * 1000
    start = perf_counter()
    window = time_window(query, observed)
    temporal = time_rank(records, baseline, window)
    timing["temporal_rank_ms"] = (perf_counter() - start) * 1000
    return (lexical, dense, graph, temporal), exact, visits, window is not None, timing


def _fuse_comparators(
    query: str, exact: list[int], candidates: tuple[list[int], ...]
) -> tuple[dict[str, list[int]], dict[str, int], dict[str, float]]:
    ranks = {}
    used = {}
    timing = {}
    for name, limits in ARMS.items():
        start = perf_counter()
        arms = [arm[:limit] for arm, limit in zip(candidates, limits, strict=True)]
        used[name] = sum(map(len, arms))
        # Actual existing handbook fusion for lexical/dense comparators.
        if name in ("lexical", "semantic", "hybrid"):
            ranks[name] = _ResearchHandbookRank.fuse(query, arms[0], arms[1], exact)
        else:
            ranks[name] = multi_fuse(query, exact, arms)
        timing[f"{name}_fusion_ms"] = (perf_counter() - start) * 1000
    return ranks, used, timing


def _recent_rank(records: list[Evidence]) -> list[int]:
    # One representative chunk from each most recent session, rather than
    # deliberately wasting all 20 candidate slots on one recent session.
    order = sorted(range(len(records)), key=lambda i: (-records[i].published.toordinal(), i))
    recent: dict[str, int] = {}
    for index in order:
        recent.setdefault(records[index].session, index)
    return list(recent.values())[:CANDIDATE_SLOTS]


def rank_arms(records: list[Evidence], query: str, observed: date, dense: list[int]) -> RankPanel:
    candidates, exact, visits, parsed, timing = _candidate_arms(records, query, observed, dense)
    ranks, used, fusion_timing = _fuse_comparators(query, exact, candidates)
    timing.update(fusion_timing)
    start = perf_counter()
    ranks["recent"] = _recent_rank(records)
    timing["recent_rank_ms"] = (perf_counter() - start) * 1000
    used["recent"] = len(ranks["recent"])
    return RankPanel(ranks, visits, parsed, timing, used)


@dataclass(frozen=True)
class PreparedCase:
    records: list[Evidence]
    observed: date
    question: str
    gold: set[str]
    abstain: bool
    retained: int
    query_tokens: int
    excluded: int


def prepare_case(row: dict[str, Any], count: TokenCount) -> PreparedCase:
    scope = ("benchmark", row["question_id"], "fixture-reader")
    observed = dataset_date(row["question_date"])
    all_records = chunks_for(row, scope)
    records = eligible(all_records, scope, observed)
    question = row["question"]
    retained = sum(count(r.serialized()) for r in records)
    query_tokens = count(question)
    if retained + query_tokens > INPUT_TOKENS:
        raise ValueError("Frozen case exceeds shared raw-input budget")
    gold = set(row["answer_session_ids"])
    abstain = row["question_id"].endswith("_abs")
    if not abstain and (not gold or not gold <= {item.session for item in records}):
        raise ValueError("Missing answerable evidence after common filters")
    return PreparedCase(
        records,
        observed,
        question,
        gold,
        abstain,
        retained,
        query_tokens,
        len(all_records) - len(records),
    )


def dense_ranking(case: PreparedCase, helper: Any, model: Any) -> tuple[list[int], float, float]:
    np = importlib.import_module("numpy")

    start = perf_counter()
    vectors = helper.embed([r.text for r in case.records], *model, 48)
    corpus_embed_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    query_vector = helper.embed([case.question], *model, 48)[0]
    similarity = vectors @ query_vector
    # Handbook semantic threshold is 0.2, stable tie order.
    dense = sorted(np.flatnonzero(similarity > 0.2).tolist(), key=lambda i: (-similarity[i], i))
    return dense, corpus_embed_ms, (perf_counter() - start) * 1000


def arm_metrics(
    case: PreparedCase, ranking: list[int], used: int, count: TokenCount
) -> dict[str, Any]:
    start = perf_counter()
    selected, tokens, limited = pack(case.records, ranking, count)
    pack_ms = (perf_counter() - start) * 1000
    raw_ids = session_order(case.records, ranking)
    packed_ids = [case.records[i].session for i in selected]
    return {
        "precap": None if case.abstain else metrics(case.gold, raw_ids),
        "packed": None if case.abstain else metrics(case.gold, packed_ids),
        "precap_session_ids": raw_ids,
        "packed_session_ids": packed_ids,
        "candidate_slots_used": used,
        "fused_chunks": len(ranking),
        "no_match": not ranking,
        "budget_limited": limited,
        "tokens": tokens,
        "pack_ms": pack_ms,
    }


def score_case(row: dict[str, Any], helper: Any, model: Any, count: TokenCount) -> dict[str, Any]:
    start = perf_counter()
    case = prepare_case(row, count)
    preparation_ms = (perf_counter() - start) * 1000
    dense, corpus_ms, query_ms = dense_ranking(case, helper, model)
    panel = rank_arms(case.records, case.question, case.observed, dense)
    result = {
        name: arm_metrics(case, ranking, panel.used_slots[name], count)
        for name, ranking in panel.ranks.items()
    }
    return {
        "question_id": row["question_id"],
        "question_type": row["question_type"],
        "abstention_label": case.abstain,
        "eligible_chunks": len(case.records),
        "excluded_chunks": case.excluded,
        "retained_envelope_tokens": case.retained,
        "query_tokens": case.query_tokens,
        "gold_session_ids": sorted(case.gold),
        "preparation_ms": preparation_ms,
        "corpus_embed_ms": corpus_ms,
        "query_embed_and_score_ms": query_ms,
        "timing_ms": panel.timing_ms,
        "graph_visits": panel.graph_visits,
        "time_window_parsed": panel.time_window_parsed,
        "arms": result,
    }


def summarize(cases: list[dict[str, Any]], group: str | None = None) -> dict[str, Any]:
    selected = [row for row in cases if group is None or row["question_type"] == group]
    out: dict[str, Any] = {
        "answerable": sum(not row["abstention_label"] for row in selected),
        "abstention": sum(row["abstention_label"] for row in selected),
        "arms": {},
    }
    for name in (*ARMS, "recent"):
        rows = [row["arms"][name] for row in selected]
        answerable = [row for row in rows if row["packed"] is not None]
        result = {key: sum(row[key] for row in rows) for key in ("no_match", "budget_limited")}
        result["median_context_tokens"] = median(row["tokens"] for row in rows)
        result["median_candidate_slots_used"] = median(row["candidate_slots_used"] for row in rows)
        result["abstention_no_match"] = sum(
            row["no_match"] for row in rows if row["packed"] is None
        )
        result["abstention_empty_context"] = sum(
            not row["packed_session_ids"] for row in rows if row["packed"] is None
        )
        paired = [
            row["arms"][name]["packed"]["recall"] - row["arms"]["hybrid"]["packed"]["recall"]
            for row in selected
            if not row["abstention_label"]
        ]
        result["paired_packed_recall_vs_hybrid"] = {
            "better": sum(value > 1e-10 for value in paired),
            "worse": sum(value < -1e-10 for value in paired),
            "same": sum(abs(value) <= 1e-10 for value in paired),
        }
        for stage in ("precap", "packed"):
            for measure in ("recall", "mrr", "complete"):
                result[f"{stage}_{measure}"] = (
                    sum(float(r[stage][measure]) for r in answerable) / len(answerable)
                    if answerable
                    else None
                )
        out["arms"][name] = result
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = frozen_rows(load_rows(args.dataset))
    helper, model, count = model_assets(args.model)
    results = []
    for row in cases:
        results.append(score_case(row, helper, model, count))
        print(f"completed {len(results)}/{len(cases)}", flush=True)
    report = {
        "implementation_basis": "cf41106d0de759a4d1b5ca4f3e7f3b8dd0ebe640",
        "dataset_sha256": SHA256,
        "population": 500,
        "selection_ids_sha256": hashlib.sha256(
            json.dumps([r["question_id"] for r in cases], separators=(",", ":")).encode()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime_versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "onnxruntime", "tokenizers")
        },
        "python_version": sys.version.split()[0],
        "selection_salt": SALT,
        "model_receipt": MODEL_RECEIPT + "#runs[0]",
        "evidence_meter": (
            "MiniLM WordPiece, no specials/pad/truncation; not answer-model tokenizer"
        ),
        "candidate_slots": CANDIDATE_SLOTS,
        "context_tokens": CONTEXT_TOKENS,
        "input_tokens": INPUT_TOKENS,
        "total_graph_visit_cap": GRAPH_MAX_VISITS,
        "k_sessions": K,
        "all": summarize(results),
        "groups": {
            key: summarize(results, key) for key in sorted({r["question_type"] for r in results})
        },
        "cases": results,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
