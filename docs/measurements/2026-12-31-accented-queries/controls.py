"""U2 synthetic controls. Run with the target checkout on PYTHONPATH."""

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from unicodedata import normalize
from unittest.mock import patch

import structlog
from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store import fts
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemoryQuery, MemorySource

JAN, JUN, SEP, DEC = (datetime(2026, month, 1, tzinfo=UTC) for month in (1, 6, 9, 12))
BLOCK = [chr(cp) for cp in range(0x300, 0x370)]
EXPECTED = bytes.fromhex(
    "00 01 02 03 04 06 07 08 09 0a 0b 0c 0f 11 1b 23 24 25 26 27 28 2d 2e 30 31"
)
NAME = "Mu\u0308nchen"
COMPOSED = "M\u00fcnchen"
FORMS = {
    "latin": COMPOSED,
    "cyrillic": "\u0419\u043e\u0434",
    "greek": "\u03ac\u03bb\u03c6\u03b1",
    "hangul": "\uac00",
}
HINDI = "\u0939\u093f\u0928\u094d\u0926\u0940"
UNCHANGED = {
    "empty": ("", []),
    "leading": ("\u0301\u0306test", ["test"]),
    "unsupported": ("X\u0332Y", ["X", "Y"]),
    "only": ("\u0301\u0302 \u036f", []),
    "operators": ('"OR" NOT:AND -"near"^AND*', ["OR", "NOT", "AND", "near", "AND"]),
    "ordinary": ("foo_bar 12-B x x", ["foo_bar", "12", "B", "x", "x"]),
    "hindi": (HINDI, ["\u0939", "\u0928", "\u0926"]),
    **{name: (word, [word]) for name, word in FORMS.items()},
}
CHANGED = {
    "stacked": ("a\u0308\u0301b", ["a\u0308\u0301b"]),
    "end": ("x\u0306", ["x\u0306"]),
    "operators": ('"' + NAME + '" OR ' + NAME + ":NOT*", [NAME, "OR", NAME, "NOT"]),
    "mixed": ("\u0306a\u0301b\u0332\u0301c", ["a\u0301b", "c"]),
    "uncomposable": ("q\u0301xz", ["q\u0301xz"]),
}


def quote(words):
    return " OR ".join('"' + word.replace('"', '""') + '"' for word in words)


def continuation(text, marks):
    words, word = [], ""
    for char in text:
        if char.isalnum() or char == "_" or (word and char in marks):
            word += char
        elif word:
            words.append(word)
            word = ""
    return quote(words + ([word] if word else []))


def old(text):
    return quote(re.findall(r"\w+", text))


class Signals(FakeEmbedder):
    def __init__(self):
        super().__init__(dim=4)
        self.calls = []

    async def embed(self, text):
        self.calls.append(text)
        # A fragment wins on vectors. The full word is the second vector result.
        if text in (NAME, "Mu"):
            return [1.0, 0.0, 0.0, 0.0]
        if COMPOSED in text:
            return [0.8, 0.6, 0.0, 0.0]
        return [0.0, 1.0, 0.0, 0.0]


def token_oracle(db):
    db.execute("CREATE VIRTUAL TABLE raw USING fts5(t,tokenize='unicode61 remove_diacritics 2')")
    db.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(raw,instance)")

    def terms(text):
        doc = db.execute("INSERT INTO raw VALUES (?)", (text,)).lastrowid
        return [
            r[0] for r in db.execute("SELECT term FROM vocab WHERE doc=? ORDER BY offset", (doc,))
        ]

    return terms


async def seed(gate):
    async def put(key, content, *, at=JAN, parent=None, project="sample", owner="u"):
        await gate.store(
            Memory(
                id=key,
                content=content,
                project=project,
                user_id=owner,
                author_id="person:" + owner,
                source=MemorySource.USER_STATED,
                effective_at=at,
                revises_event_ids=[parent] if parent else [],
            )
        )

    await put("stranger", COMPOSED, owner="v")
    await put("elsewhere", COMPOSED, project="other")
    await put("root", COMPOSED)
    await put("leaf", COMPOSED + " current record", at=JUN, parent="root")
    await put("later", COMPOSED, at=DEC, parent="leaf")
    await put("fragment1", "Mu")
    await put("fragment2", "nchen")
    for name, word in FORMS.items():
        for form in ("NFC", "NFD"):
            await put(name + form, normalize(form, word), project=name)
    for key, word in {
        "hindi": HINDI,
        "low": "X",
        "high": "Y",
        "joined": "XY",
        "literal": "OR",
        "negative": "NOT",
        "otherword": "planet",
        "exact": "qxz",
        "left": "q",
        "right": "xz",
        "unsupported": "a\u0341b",
    }.items():
        await put(key, word, project="controls")


def cases():
    # Expected singleton or sets, checked independently of both keyword and vector code.
    yield "root", NAME, ["root"], {"effective_at": JAN}
    yield "leaf", NAME, ["leaf"], {}
    yield "future", NAME, ["later"], {"effective_at": DEC}
    yield "hybrid", NAME, ["leaf", "fragment1"], {"keyword_only": False, "top_k": 2}
    yield "composed", COMPOSED, ["leaf"], {}
    yield "owner", NAME, ["stranger"], {"user_id": "v"}
    yield "project", NAME, ["elsewhere"], {"project": "other"}
    yield (
        "cross",
        NAME,
        {"elsewhere", "leaf", "latinNFC", "latinNFD"},
        {"all_projects": True, "top_k": 8},
    )
    for name, word in FORMS.items():
        for form in ("NFC", "NFD"):
            want = {"latinNFC", "latinNFD"} if name == "latin" else {name + form}
            yield name + form, normalize(form, word), want, {"project": name, "top_k": 8}
    for key, text, result in [
        ("only", "\u0301\u0306", set()),
        ("leading", "\u0306planet", {"otherword"}),
        ("hindi", HINDI, {"hindi"}),
        ("split", "X\u0332Y", {"low", "high"}),
        ("obsolete", "a\u0341b", {"unsupported"}),
        ("literal", '"OR" -NOT:OR*', {"literal", "negative"}),
        ("rawrepeat", '"q\u0301xz" OR q\u0301xz*', {"exact", "literal"}),
        ("uncomposable", "q\u0301xz", {"exact"}),
    ]:
        yield key, text, result, {"project": "controls", "top_k": 8}


def require(ok, check):
    if not ok:
        raise ValueError(f"Keyword control failed for {check}")


async def exercise(gate, signals, compile_query):
    readings = {}
    failed = []
    with patch.object(fts, "to_match_query", compile_query):
        for label, query, want, overrides in cases():
            defaults = {"project": "sample", "user_id": "u", "keyword_only": True, "top_k": 1}
            request = MemoryQuery(text=query, **(defaults | overrides))
            signals.calls.clear()
            result = await gate.recall(request)
            require(
                signals.calls == ([] if request.keyword_only else [query]), f"{label} embedding"
            )
            rows = result.memories
            require(all(m.user_id == request.user_id for m in rows), f"{label} owner")
            require(
                request.all_projects or all(m.project == request.project for m in rows),
                f"{label} project",
            )
            require(len(rows) <= request.top_k, f"{label} limit")
            ids = [m.id for m in rows]
            require(len(ids) == len(set(ids)), f"{label} unique results")
            if (set(ids) if isinstance(want, set) else ids) != want:
                failed.append(label)
            readings[label] = (ids, result.abstained, result.reason)
    return readings, failed


async def verify(db, path):
    terms = token_oracle(db)
    marks = {c for c in BLOCK if terms("a" + c + "b") == ["ab"]}
    require({ord(c) - 0x300 for c in marks} == set(EXPECTED), "unicode61 continuations")
    require(all(terms("a" + c + "b") == ["a", "b"] for c in BLOCK if c not in marks), "separators")
    strip = dict.fromkeys(map(ord, marks))
    policies = {
        "checkout": fts.to_match_query,
        "global_nfc": lambda q: old(normalize("NFC", q)),
        "preserve": lambda q: continuation(q, marks),
        "strip25": lambda q: old(q.translate(strip)),
        "vocab": lambda q: quote(terms(q)),
    }

    def count(policy, panel):
        return sum(policy(text) == quote(words) for text, words in panel.values())

    raw = {}
    for key, compile_query in policies.items():
        if key == "vocab":
            continue

        raw[key] = {
            "unchanged": count(compile_query, UNCHANGED),
            "changed": count(compile_query, CHANGED),
            "joined": sum(compile_query("a" + c + "b") == quote(["a" + c + "b"]) for c in marks),
            "split": sum(
                compile_query("a" + c + "b") == quote(["a", "b"]) for c in BLOCK if c not in marks
            ),
        }

    history = {}
    errors = {}
    for restart in (False, True):
        with closing(open_db(str(path))) as conn:
            signals = Signals()
            gate = MemoryGate(build_memory_module(conn, embedder=signals, dim=4, clock=lambda: SEP))
            if not restart:
                await seed(gate)
            for key, compile_query in policies.items():
                data, misses = await exercise(gate, signals, compile_query)
                if restart:
                    require(data == history[key], f"{key} restart")
                history[key], errors[key] = data, misses
    require(not errors["vocab"], f"SQLite vocabulary {errors['vocab']}")
    agreement = {
        k: sum(v[label] == answer for label, answer in history["vocab"].items())
        for k, v in history.items()
    }
    require(agreement["preserve"] == len(history["vocab"]), "reference rankings")
    require(list(raw["preserve"].values()) == [len(UNCHANGED), len(CHANGED), 25, 87], "raw terms")
    ids = {k: [v["leaf"][0], v["hybrid"][0]] for k, v in history.items()}
    ordered_digest = hashlib.sha256(
        json.dumps(history["checkout"], sort_keys=True).encode()
    ).hexdigest()
    return {
        "sample_leaf_hybrid": ids,
        "checkout_sha256": ordered_digest,
        "sqlite": sqlite3.sqlite_version,
        "controls": len(history["vocab"]),
        "raw_totals": [len(UNCHANGED), len(CHANGED), len(marks), len(BLOCK) - len(marks)],
        "raw": raw,
        "ordered_agree": agreement,
        "errors": errors,
        "reopen": True,
    }


if __name__ == "__main__":
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    with closing(sqlite3.connect(":memory:")) as db, tempfile.TemporaryDirectory() as temp:
        print(json.dumps(asyncio.run(verify(db, Path(temp) / "synthetic.db")), sort_keys=True))
