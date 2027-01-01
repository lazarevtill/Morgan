"""Replay conversion and CallToolResult serialization from matched MCP captures."""

import argparse
import asyncio
import ctypes
import json
import os
import random
import re
from contextlib import chdir
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.types import CallToolResult

from morgan_brain.config import Settings
from morgan_brain.surfaces.mcp_server import build_server

if __package__:
    from . import mcp_text as capture
    from . import mcp_text_score as sizes
else:
    import mcp_text as capture
    import mcp_text_score as sizes

PAIRS, PASSES = 12, 16
LIMIT = Fraction(11, 10)


def converters(override):
    """Replace dispatch with normal SDK dict conversion under the actual override."""
    capture.check(
        override.__base__ is FastMCP and "call_tool" in vars(override),
        "Expected local FastMCP override",
    )

    def dictionary() -> dict[str, Any]:
        raise RuntimeError("Only return metadata is needed")

    metadata = Tool.from_function(dictionary).fn_metadata

    class Conversion(FastMCP):
        async def call_tool(self, name, arguments):
            return metadata.convert_result(arguments)

    class Candidate(override, Conversion):
        pass

    capture.check(
        Candidate.__mro__[1:4] == (override, Conversion, FastMCP)
        and Candidate.call_tool is override.call_tool,
        "Unexpected method order",
    )
    return Conversion("baseline"), Candidate("candidate")


async def render(arm, tool, payload):
    blocks, structured = await arm.call_tool(tool, payload)
    result = CallToolResult(content=list(blocks), structuredContent=structured, isError=False)
    return sizes.serialize(result)


async def prepare(arms, reports, split, head):
    for report, revision in zip(reports, (capture.BASE, head), strict=True):
        capture.check(
            report["head"] == revision
            and report["split"] == split
            and report["schema"] == capture.SCHEMA
            and report["controls"] == 8,
            "Check heads, split, discovery and controls",
        )
    groups = {tool: [] for tool in capture.TOOLS}
    keys = ((i, t, n) for i in range(16) for t in groups for n in (1, sizes.TOOLS[t]))
    for key, old, new in zip(keys, reports[0]["rows"], reports[1]["rows"], strict=True):
        for row in (old, new):
            actual = (row["fixture"], row["tool"], row["size"])
            capture.check(capture.compact(actual) == capture.compact(key), "Wrong case or order")
        _, expected = sizes.render(old["result"])
        capture.check(
            sizes.digest(new["result"].encode()) == expected["compact_sha256"],
            "Unexpected candidate rendering",
        )
        obj = json.loads(old["result"])["structuredContent"]
        for arm, row in zip(arms, (old, new), strict=True):
            wire = await render(arm, key[1], obj)
            capture.check(wire == row["result"].encode(), "Replay differed from SDK result")
        groups[key[1]].append(obj)
    return groups


async def block(arm, groups, passes):
    elapsed = {}
    for tool, cases in groups.items():
        start = perf_counter_ns()
        for _ in range(passes):
            for payload in cases:
                await render(arm, tool, payload)
        elapsed[tool] = perf_counter_ns() - start
    elapsed["all"] = sum(elapsed.values())
    return elapsed


async def measure(arms, groups):
    original = capture.compact(groups)
    for arm in arms:
        for _ in range(4):
            await block(arm, groups, 1)
    pairs = []
    for i in range(PAIRS):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        pair = {}
        for index in order:
            pair[("baseline", "candidate")[index]] = await block(arms[index], groups, PASSES)
        pairs.append(pair)
    capture.check(original == capture.compact(groups), "Mutated inputs")
    return pairs


def summarize(pairs, tool, calls):
    old = [p["baseline"][tool] for p in pairs]
    new = [p["candidate"][tool] for p in pairs]
    capture.check(min(old + new) > 0, "Invalid measurement")
    ratios = [Fraction(b, a) for a, b in zip(old, new, strict=True)]
    paired = median(ratios)
    a, b = median(old), median(new)
    relative = Fraction(b) / Fraction(a)
    result = {
        "median_ns_per_call": {"baseline": a / calls, "candidate": b / calls},
        "median_paired": float(paired),
        "ratio_of_medians": float(relative),
    }
    if tool == "all":
        rng = random.Random(301)  # noqa: S311 - paired bootstrap
        draws = sorted(
            median(ratios[rng.randrange(PAIRS)] for _ in range(PAIRS)) for _ in range(10000)
        )
        lo, hi = draws[249], draws[9749]
        decision = "pass"
        if max(paired, relative) > LIMIT:
            decision = "stop"
        elif lo < LIMIT < hi:
            decision = "defer"
        result.update(ci95=[float(lo), float(hi)], decision=decision, passed=decision == "pass")
    return result


def cpu():
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    ok = ctypes.windll.kernel32.GetProcessAffinityMask(
        ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)
    )
    capture.check(ok and mask.value in (1 << 4, 1 << 9), "Pin Windows process to CPU 4 or 9")
    return mask.value.bit_length() - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for split in ("dev", "holdout"):
        modes.add_argument("--" + split, dest="split", action="store_const", const=split)
    parser.add_argument("inputs", nargs=2, type=Path)
    parser.add_argument("head")
    args = parser.parse_args()
    capture.check(re.fullmatch("[0-9a-f]{40}", args.head) and args.head != capture.BASE, "Bad head")
    capture.verify_environment(args.head)
    core = cpu()
    raw = [path.read_bytes() for path in args.inputs]
    reports = [json.loads(data, object_pairs_hook=capture.unique) for data in raw]
    for key in list(os.environ):
        if key.startswith(("MORGAN_", "FASTMCP_")):
            del os.environ[key]
    with TemporaryDirectory() as tmp, chdir(tmp):
        for name in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "MORGAN_DATA_DIR"):
            os.environ[name] = tmp
        settings = Settings(data_dir=tmp, embedding_backend="none", owner_user_id="synthetic")
        arms = converters(type(build_server(settings).mcp))
        groups = asyncio.run(prepare(arms, reports, args.split, args.head))
        pairs = asyncio.run(measure(arms, groups))
    capture.verify_environment(args.head)
    capture.check(cpu() == core, "CPU changed")
    scripts = (Path(__file__), Path(capture.__file__), Path(sizes.__file__))
    return {
        "heads": [capture.BASE, args.head],
        "inputs": [sizes.digest(data) for data in raw],
        "scripts": {p.name: sizes.digest(p.read_bytes()) for p in scripts},
        "split": args.split,
        "cpu": core,
        "passes": PASSES,
        "pairs_ns": pairs,
        "tools": {t: summarize(pairs, t, len(cases) * PASSES) for t, cases in groups.items()},
        **summarize(pairs, "all", 128 * PASSES),
    }


if __name__ == "__main__":
    print(capture.compact(main()))
