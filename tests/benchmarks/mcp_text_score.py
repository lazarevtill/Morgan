"""Measure available text savings and optionally require the exact predicted SDK results."""

import argparse
import base64
import hashlib
import json
import random
import re
import statistics
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from mcp.types import CallToolResult, TextContent
from pydantic_core import to_json

HEAD = "9226100f5596468749b3f58f12690eca59c704ae"
SCHEMA = "78819640db2f9142ead4a681b590526adfe9e39023a741619e1b932b73e2b568"
DISCOVERY = "2868d52c0ee6567a13c39306476003a8d63e931a086ec833b578745083a98d12"
TOOLS = {"facts": 8, "recall": 8, "evidence": 4, "inspect_context": 4}
VOCAB = {
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}
MINIMUM = {**dict.fromkeys(VOCAB, 20), "result_bytes": 10, "text_bytes": 0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def offline(directory, name):
    """Use the installed encoding definition with local, verified ranks only."""
    data = (directory / f"{name}.tiktoken").read_bytes()
    require(digest(data) == VOCAB[name], "unexpected vocabulary")

    import tiktoken
    from tiktoken_ext import openai_public

    require(version("tiktoken") == "0.12.0", "unexpected tiktoken version")
    ranks = {base64.b64decode(k): int(v) for k, v in map(bytes.split, data.splitlines())}
    with patch.object(openai_public, "load_tiktoken_bpe", return_value=ranks):
        definition = getattr(openai_public, name)()
    return tiktoken.Encoding(**definition)


def serialize(result):
    return result.model_dump_json(by_alias=True, exclude_none=True).encode()


def render(wire):
    """Verify an SDK round trip and require exact original indentation of the same object."""
    result = CallToolResult.model_validate(json.loads(wire))
    require(serialize(result) == wire.encode(), "SDK round trip mismatch")
    require(not result.isError and len(result.content) == 1, "unexpected tool outcome")
    block = result.content[0]
    obj = result.structuredContent
    require(isinstance(block, TextContent) and isinstance(obj, dict), "expected both outputs")
    text = block.text
    require(text.encode() == to_json(obj, indent=2), "text differs from structured data")
    compact = to_json(json.loads(text))
    require(compact == to_json(obj), "consumer differs from compact rendering")
    block.text = compact.decode()
    smaller = serialize(result)
    return (text, block.text), {
        "text_bytes": [len(text.encode()), len(compact)],
        "result_bytes": [len(wire.encode()), len(smaller)],
        "structured_bytes": [len(compact), len(compact)],
        "original_sha256": digest(wire.encode()),
        "compact_sha256": digest(smaller),
    }


def verify_baseline(data):
    require(data["head"] == HEAD and data["split"] in ("dev", "holdout"), "wrong source or split")
    require(data["schema"] == SCHEMA and data["discovery"] == DISCOVERY, "changed discovery")
    require(data["controls"] == 8, "missing controls")


def measure(data, split, directory):
    verify_baseline(data)
    require(data["split"] == split, "wrong split")
    require(isinstance(data["rows"], list), "expected results list")
    expected = {(f, t, n) for f in range(16) for t, k in TOOLS.items() for n in (1, k)}
    texts, rows = [], []
    for raw in data["rows"]:
        key = raw["fixture"], raw["tool"], raw["size"]
        require(
            all(isinstance(i, int) and not isinstance(i, bool) for i in (key[0], key[2]))
            and key in expected,
            "repeated or invalid call",
        )
        expected.remove(key)
        pair, sizes = render(raw["result"])
        texts.append(pair)
        rows.append(dict(fixture=key[0], tool=key[1], size=key[2], **sizes))
    require(not expected, "missing calls")
    # Release each encoding before building the next one.
    for name in VOCAB:
        enc = offline(directory, name)
        for row, pair in zip(rows, texts, strict=True):
            row[name] = [len(enc.encode_ordinary(text)) for text in pair]
        del enc
    return rows


def totals(pairs):
    return [sum(column) for column in zip(*pairs, strict=True)]


def saving(pair):
    a, b = pair
    return Fraction(a - b, a)


def interval(fixtures):
    rng = random.Random(301)  # noqa: S311 - paired bootstrap
    draws = []
    n = len(fixtures)
    for _ in range(10000):
        sample = [fixtures[rng.randrange(n)] for _ in range(n)]
        draws.append(saving(totals(sample)))
    draws.sort()
    return [float(draws[249]), float(draws[9749])]


def summarize(rows):
    result = {}
    for metric in (*MINIMUM, "structured_bytes"):
        pairs = [row[metric] for row in rows]
        savings = [saving(pair) for pair in pairs]
        worst = rows[savings.index(min(savings))]
        result[metric] = {
            "totals": totals(pairs),
            "saving": float(saving(totals(pairs))),
            "median": float(statistics.median(savings)),
            "worst": float(min(savings)),
            "worst_call": [worst[k] for k in ("fixture", "tool", "size")],
        }
    result["compact_consumer"] = {key: result[key]["totals"][1] for key in (*VOCAB, "text_bytes")}
    return result


def decide(all_calls, tools):
    failed = []
    for metric, minimum in MINIMUM.items():
        report = all_calls[metric]
        if saving(report["totals"]) < Fraction(minimum, 100):
            failed.append(f"{metric} total")
        if minimum and report["ci95"][0] <= 0:
            failed.append(f"{metric} lower bound")
        for tool, group in tools.items():
            if saving(group[metric]["totals"]) < 0:
                failed.append(f"{tool} {metric}")
    return {"passed": not failed, "failed": failed, "decision": "stop" if failed else "pass"}


def score(rows):
    overall = summarize(rows)
    tools = {t: summarize([r for r in rows if r["tool"] == t]) for t in TOOLS}
    for metric in MINIMUM:
        groups = [totals([r[metric] for r in rows if r["fixture"] == i]) for i in range(16)]
        overall[metric]["ci95"] = interval(groups)
    return {"all": overall, "tools": tools, **decide(overall, tools)}


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate key")
    return obj


def verify_pair(old, new, head):
    verify_baseline(old)
    require(re.fullmatch("[a-f0-9]{40}", head) and new["head"] == head != HEAD, "wrong revision")
    for key in ("discovery", "schema", "split", "controls"):
        require(to_json(old[key]) == to_json(new[key]), "incompatible panel")

    def compare(original, actual):
        require(render(original)[1]["compact_sha256"] == digest(actual.encode()), "changed result")

    require(len(old["probes"]) == 8, "missing controls")
    for (tool, error), a, b in zip(
        ((t, e) for t in TOOLS for e in (False, True)), old["probes"], new["probes"], strict=True
    ):
        require(len(a) == len(b) == 4 and a[0] == tool and a[1] is error, "wrong control")
        require(to_json(a[:3]) == to_json(b[:3]), "changed direct control")
        if error:
            require(a[3] == b[3], "changed refusal")
        else:
            compare(a[3], b[3])
    for a, b in zip(old["rows"], new["rows"], strict=True):
        for key in ("fixture", "tool", "size"):
            require(to_json(a[key]) == to_json(b[key]), "unpaired call")
        compare(a["result"], b["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for split in ("dev", "holdout"):
        mode.add_argument("--" + split, dest="split", action="store_const", const=split)
    parser.add_argument("input", type=Path)
    parser.add_argument("vocab_dir", type=Path)
    parser.add_argument("--candidate", nargs=2, metavar=("RESULTS", "SHA"))
    args = parser.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw, object_pairs_hook=unique)
    candidate = {}
    if args.candidate:
        path, head = args.candidate
        actual = Path(path).read_bytes()
        verify_pair(data, json.loads(actual, object_pairs_hook=unique), head)
        candidate = {
            "candidate": head,
            "candidate_sha256": digest(actual),
            "discovery": data["discovery"],
        }
    rows = measure(data, args.split, args.vocab_dir)
    return {
        **candidate,
        **{k: data[k] for k in ("head", "split", "schema", "controls")},
        "input_sha256": digest(raw),
        "scorer_sha256": digest(Path(__file__).read_bytes()),
        "vocab": VOCAB,
        "versions": {k: version(k) for k in ("tiktoken", "mcp", "pydantic", "pydantic-core")},
        "columns": ["actual", "compact"],
        "consumer_text": "identical to compact",
        "rows": rows,
        **score(rows),
    }


if __name__ == "__main__":
    try:
        print(json.dumps(main(), sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError, ImportError):
        print(json.dumps({"passed": False, "decision": "stop", "failed": ["invalid inputs"]}))
        raise SystemExit(2) from None
