"""Replay conversion and CallToolResult serialization from matched MCP captures."""

import argparse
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

from mcp.server.fastmcp.tools import Tool
from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata
from mcp.types import CallToolResult

from morgan_brain.config import Settings
from morgan_brain.surfaces.mcp_server import TOOL_ANNOTATIONS, build_server

if __package__:
    from . import mcp_text as capture
    from . import mcp_text_score as sizes
else:
    import mcp_text as capture
    import mcp_text_score as sizes

PAIRS, PASSES = 12, 16
LIMIT = Fraction(11, 10)


def converters(server):
    """Compare fresh SDK metadata with each read tool's actual registered metadata."""
    baseline, candidate = {}, {}
    for name in capture.TOOLS:
        # Read-only inspection. Public discovery exposes schemas but no converters.
        actual = server.mcp._tool_manager.get_tool(name)
        original = Tool.from_function(
            server._dispatch[name], name=name, annotations=TOOL_ANNOTATIONS[name]
        )
        capture.check(
            actual is not None
            and actual.fn is original.fn
            and actual.name == original.name
            and actual.annotations == original.annotations
            and actual.parameters == original.parameters
            and actual.context_kwarg == original.context_kwarg
            and actual.fn_metadata.output_model is not None
            and actual.fn_metadata.wrap_output == original.fn_metadata.wrap_output
            and actual.fn_metadata.output_schema == original.fn_metadata.output_schema,
            "Mismatched tool registration",
        )
        baseline[name] = original.fn_metadata.convert_result
        candidate[name] = actual.fn_metadata.convert_result
        capture.check(
            baseline[name].__func__ is FuncMetadata.convert_result
            and isinstance(actual.fn_metadata, FuncMetadata)
            and candidate[name].__func__ is not FuncMetadata.convert_result,
            "Expected distinct SDK and candidate converters",
        )
    return baseline, candidate


def render(convert, payload):
    blocks, structured = convert(payload)
    result = CallToolResult(content=list(blocks), structuredContent=structured, isError=False)
    return sizes.serialize(result)


def prepare(arms, reports, split, head):
    sizes.verify_pair(*reports, head)
    capture.check(reports[0]["split"] == split, "Wrong split")
    groups = {tool: [] for tool in capture.TOOLS}
    keys = ((i, t, n) for i in range(16) for t in groups for n in (1, sizes.TOOLS[t]))
    for key, old, new in zip(keys, reports[0]["rows"], reports[1]["rows"], strict=True):
        actual = (old["fixture"], old["tool"], old["size"])
        capture.check(capture.compact(actual) == capture.compact(key), "Wrong case or order")
        obj = json.loads(old["result"])["structuredContent"]
        original = capture.compact(obj)
        for arm, row in zip(arms, (old, new), strict=True):
            wire = render(arm[key[1]], obj)
            capture.check(wire == row["result"].encode(), "Replay differed from SDK result")
            capture.check(capture.compact(obj) == original, "Mutated input")
        groups[key[1]].append(obj)
    return groups


def block(arm, groups, passes):
    elapsed = {}
    for tool, cases in groups.items():
        convert = arm[tool]
        start = perf_counter_ns()
        for _ in range(passes):
            for payload in cases:
                render(convert, payload)
        elapsed[tool] = perf_counter_ns() - start
    elapsed["all"] = sum(elapsed.values())
    return elapsed


def measure(arms, groups):
    original = capture.compact(groups)
    for arm in arms:
        for _ in range(4):
            block(arm, groups, 1)
    pairs = []
    for i in range(PAIRS):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        pair = {}
        for index in order:
            pair[("baseline", "candidate")[index]] = block(arms[index], groups, PASSES)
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
        arms = converters(build_server(settings))
        groups = prepare(arms, reports, args.split, args.head)
        pairs = measure(arms, groups)
    capture.verify_environment(args.head)
    capture.check(cpu() == core, "CPU changed")
    scripts = (Path(__file__), Path(capture.__file__), Path(sizes.__file__))
    return {
        "heads": [capture.BASE, args.head],
        "converters": [
            {name: f"{fn.__module__}.{fn.__qualname__}" for name, fn in arm.items()} for arm in arms
        ],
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
