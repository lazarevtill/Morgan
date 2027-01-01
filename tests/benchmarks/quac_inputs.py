"""Pinned QuAC inputs. Splitting uses dialogue metadata and question counts only."""

import json
import re
import unicodedata
from collections import defaultdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

_SHA256 = "09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378"
_SENTINEL = "CANNOTANSWER"
_SUFFIX = " " + _SENTINEL
type Splits = dict[str, list[tuple[str, dict]]]


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _split(articles: list[dict]) -> tuple[dict, Splits]:
    paragraphs: dict[str, dict] = {}
    questions: set[str] = set()
    parents: dict[str, str] = {}
    titles: dict[str, str] = {}
    contexts: dict[str, str] = {}

    def root(key: str) -> str:
        while parents[key] != key:
            key = parents[key]
        return key

    for article in articles:
        for paragraph in article["paragraphs"]:
            key, context = paragraph["id"], paragraph["context"]
            if key in paragraphs or not context.endswith(_SUFFIX):
                raise ValueError("duplicate dialogue or missing terminal marker")
            for qa in paragraph["qas"]:
                if qa["id"] in questions:
                    raise ValueError("duplicate question")
                questions.add(qa["id"])
            text = context.removesuffix(_SUFFIX)
            paragraphs[key] = {**paragraph, "context": text}
            parents[key] = key
            for index, field in ((titles, article["title"]), (contexts, text)):
                other = index.setdefault(_normalize(field), key)
                # The lexicographically smallest dialogue always represents its component.
                a, b = root(key), root(other)
                parents[max(a, b)] = min(a, b)

    weights: dict[str, int] = defaultdict(int)
    for key, paragraph in paragraphs.items():
        weights[root(key)] += len(paragraph["qas"])

    def priority(component: str) -> tuple[int, bytes]:
        return -weights[component], sha256(f"quac-301/{component}".encode()).digest()

    splits: Splits = {"dev": [], "held": []}
    counts = dict.fromkeys(splits, 0)
    assignment = {}
    for component in sorted(weights, key=priority):
        split = "dev" if counts["dev"] <= counts["held"] else "held"
        assignment[component] = split
        counts[split] += weights[component]

    rows = []
    for key in sorted(paragraphs):
        component = root(key)
        split = assignment[component]
        splits[split].append((component, paragraphs[key]))
        rows.append((key, component, split))
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()
    manifest = {
        "dialogues": len(paragraphs),
        "questions": len(questions),
        "components": len(weights),
        "assignment_sha256": sha256(encoded).hexdigest(),
    }
    for split, items in splits.items():
        manifest[split] = {
            "dialogues": len(items),
            "questions": counts[split],
            "components": len({component for component, _ in items}),
        }
    return manifest, splits


def partition(path: Path) -> tuple[dict, Splits]:
    raw = path.read_bytes()
    if len(raw) != 8_929_167 or sha256(raw).hexdigest() != _SHA256:
        raise ValueError("unexpected QuAC validation file")
    manifest, splits = _split(json.loads(raw)["data"])
    if (manifest["dialogues"], manifest["questions"]) != (1000, 7354):
        raise ValueError("unexpected QuAC counts")
    return {"sha256": _SHA256, "bytes": len(raw), **manifest}, splits


def labels(qa: dict, text: str) -> tuple[bool, list[tuple[int, int]], bool, bool, int]:
    """Retain every human vote in the denominator, including unusable offsets."""
    answers = qa["answers"]
    negatives = invalid = 0
    spans = []
    for answer in answers:
        value, start = answer.get("text"), answer.get("answer_start")
        if value == _SENTINEL:
            negatives += 1
        elif (
            isinstance(value, str)
            and value
            and isinstance(start, int)
            and not isinstance(start, bool)
            and start >= 0
            and text.startswith(value, start)
        ):
            spans.append((start, start + len(value)))
        else:
            invalid += 1
    total = len(answers)
    mixed = 0 < negatives < total
    return 2 * negatives > total, spans, mixed, mixed and 2 * negatives == total, invalid


def windows(text: str) -> list[tuple[int, int]]:
    """Leave whitespace following every hundredth run in the preceding window."""
    if not text:
        return []
    starts = [match.start() for match in re.finditer(r"\S+", text)]
    return list(pairwise([0, *starts[100::100], len(text)]))
