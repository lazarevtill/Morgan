"""Synthetic SDK results only. The optional tokenizer and its files are not required."""

import json

import pytest
from mcp.types import CallToolResult, TextContent
from pydantic_core import to_json

from tests.benchmarks import mcp_text_score as s


def wire(obj, *, text=None, error=False):
    block = TextContent(type="text", text=text or to_json(obj, indent=2).decode())
    return s.serialize(
        CallToolResult(content=[block], structuredContent=obj, isError=error)
    ).decode()


def test_sdk_escaping_and_nested_nulls():
    payload = {"z": ['  Мы  \n "data"\\   ', None, {"a": False}], "b": 3.0}
    raw = wire(payload)
    (original, compact), sizes = s.render(raw)
    assert json.loads(compact) == payload
    assert compact.encode() == to_json(payload)
    assert sizes["text_bytes"] == [len(t.encode()) for t in (original, compact)]
    assert sizes["result_bytes"] == [len(w.encode()) for w in (raw, wire(payload, text=compact))]
    assert sizes["structured_bytes"] == [len(compact.encode())] * 2
    for changed in ({"b": 3.0, "z": payload["z"]}, {**payload, "b": 3}):
        with pytest.raises(ValueError, match="differs"):
            s.render(wire(changed, text=original))
    with pytest.raises(ValueError, match="outcome"):
        s.render(wire(payload, error=True))


def test_panel_completeness_and_paired_intervals(monkeypatch):
    class Counter:
        encode_ordinary = staticmethod(str.encode)

    monkeypatch.setattr(s, "offline", lambda *_: Counter())
    raw = wire({"facts": [1, 2, 3, 4]})
    data = {
        "head": s.HEAD,
        "schema": s.SCHEMA,
        "discovery": s.DISCOVERY,
        "controls": 8,
        "split": "dev",
        "rows": [
            {"fixture": n, "size": size, "tool": tool, "result": raw}
            for n in range(16)
            for tool, maximum in s.TOOLS.items()
            for size in (1, maximum)
        ],
    }
    rows = s.measure(data, "dev", None)
    receipt = s.score(rows)
    assert receipt["all"]["text_bytes"] == receipt["all"]["o200k_base"]
    for key in s.MINIMUM:
        value = receipt["all"][key]
        assert value["ci95"] == [value["saving"]] * 2
    data["rows"].pop()
    with pytest.raises(ValueError, match="missing calls"):
        s.measure(data, "dev", None)
    data["rows"].append(data["rows"][0])
    with pytest.raises(ValueError, match="repeated"):
        s.measure(data, "dev", None)


def test_joint_thresholds():
    good = {k: {"totals": [100, 100 - v], "ci95": [0.01, 0.2]} for k, v in s.MINIMUM.items()}
    assert s.decide(good, {"facts": good})["passed"]
    for key in (*s.VOCAB, "result_bytes"):
        for bad in ({"ci95": [0, 0.2]}, {"totals": [100, 101 - s.MINIMUM[key]]}):
            changed = {**good, key: {**good[key], **bad}}
            assert not s.decide(changed, {"facts": good})["passed"]
        regression = {**good, key: {"totals": [100, 101]}}
        assert not s.decide(good, {"facts": regression})["passed"]


def test_offline_refuses_changed_vocabulary_before_loading_tokenizer(tmp_path):
    (tmp_path / "cl100k_base.tiktoken").write_bytes(b"YQ== 0\n")
    with pytest.raises(ValueError, match="unexpected vocabulary"):
        s.offline(tmp_path, "cl100k_base")


def test_candidate_preserves_schemas_successes_and_refusals():
    obj = {"event": [None, True, "  a  b\n"]}
    head = "1" * 40

    def panel(revision, text):
        result = wire(obj, text=text)
        probes = []
        for tool in s.TOOLS:
            probes.extend([[tool, False, obj, result], [tool, True, "empty", "error message"]])
        return {
            "head": revision,
            "schema": s.SCHEMA,
            "discovery": s.DISCOVERY,
            "controls": 8,
            "probes": probes,
            "split": "dev",
            "rows": [{"fixture": 0, "tool": "facts", "size": 1, "result": result}],
        }

    a = panel(s.HEAD, None)
    b = panel(head, to_json(obj).decode())
    s.verify_pair(a, b, head)
    for key in ("discovery", "schema"):
        changed = {key: "4" * 64}
        with pytest.raises(ValueError, match="discovery"):
            s.verify_pair(a | changed, b | changed, head)
    for altered in ({"discovery": "4" * 64}, {"rows": []}, {"rows": a["rows"]}):
        with pytest.raises(ValueError):
            s.verify_pair(a, b | altered, head)
    b["probes"][1][3] += "!"
    with pytest.raises(ValueError, match="refusal"):
        s.verify_pair(a, b, head)
