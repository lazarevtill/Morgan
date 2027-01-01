"""Off-panel transcripts and constructed measurements only."""

import json
from hashlib import sha256

import pytest

from tests.benchmarks import shallow_preview as bench


@pytest.mark.parametrize(
    ("widths", "optimized", "portable"),
    [
        ([1], False, [False, True]),
        ([1], True, [False, True]),
        ([1, 4], True, [False, True]),
        ([1, 16], True, [False, True]),
        ([1, 2, 29], True, [False, True, False, True]),
        ([1, 2, 29], False, [False, False, False, True]),
    ],
)
def test_final_snapshot_and_frontiers(widths, optimized, portable):
    ids = iter(range(sum(widths)))
    levels = [[next(ids) for _ in range(n)] for n in widths]
    events = bench.plan(levels, optimized)
    assert [p for _, p in events] == portable
    assert events[0] == ([0], False)
    assert events[-1] == (list(range(sum(widths))), True)
    if optimized and len(levels) > 1:
        assert events[1][0] == list(range(1 + widths[1]))
    if len(widths) == 3:
        assert events[2][0] == levels[2]


def fake(arm):
    mask = [g in ("5", "17", "32") for g in bench.GROUPS]
    mask[bench.GROUPS.index("17")] = False  # a short-graph root over the byte limit
    samples = []
    for i, g in enumerate(bench.GROUPS):
        count = 2 if g == "1" else 4 if g.endswith("32") else 3
        if arm == "B":
            count -= int(mask[i] and g in bench.PRIMARY)
        elapsed = 100 if arm == "A" else 80 if g in bench.PRIMARY else 110
        samples.append([elapsed, count, 42, 50000])
    return {
        "rss_kib": 42,
        "samples": samples,
        "answers": "fixed",
        "fixture": "fixed",
        "eligible": mask,
        "envelope_record_bytes": [[900, 1600] if x else [1000, 3841] for x in mask],
    }


def test_driver_balanced_thresholds_and_bytes():
    visits = []

    def run(arm, pair):
        visits.append((arm, pair))
        result = fake(arm)
        if arm == "B" and pair == 0:
            result["samples"][bench.GROUPS.index("32")][3] += 4096
            result["samples"][bench.GROUPS.index("large32")][3] += 4096
        return result

    receipt = bench.collect(bench.SMOKE + 1, run)
    assert visits == [(a, p) for p in range(12) for a in ("BA" if p % 2 else "AB")]
    assert receipt["score"]["passed"]
    assert receipt["score"]["groups"]["17"]["eligible"] == 15
    assert receipt["score"]["groups"]["5"]["ci95"] == [0.2, 0.2]
    blocks = receipt["blocks"]
    deep = bench.GROUPS.index("32")
    blocks[0]["B"][deep][3] += 1
    assert 10 * blocks[0]["B"][deep][3] < 11 * blocks[0]["A"][deep][3]
    for b in blocks:
        b["B"][bench.GROUPS.index("5")][0] = 111
        for row, g in zip(b["B"], bench.GROUPS, strict=True):
            if g == "large17":
                row[0] = 111
    score = bench.score(bench.SMOKE + 1, blocks, receipt["eligible"])
    assert not score["passed"]
    assert score["response_byte_veto_pair_case"] == [[0, deep]]
    assert not score["groups"]["5"]["p95_ok"]
    assert not score["groups"]["large17"]["total_ok"]
    blocks[0]["B"][deep][1] -= 1
    with pytest.raises(AssertionError):
        bench.score(bench.SMOKE + 1, blocks, receipt["eligible"])


def test_mismatched_projection_stops_worker_pair():
    def changed(arm, pair):
        return {**fake(arm), "answers": arm}

    with pytest.raises(AssertionError):
        bench.collect(bench.SMOKE + 1, changed)


def test_confirmation_requires_both_validated_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "DEV", bench.SMOKE + 1)
    receipt = bench.collect(bench.DEV, lambda arm, pair: fake(arm))
    receipt.update(seed=bench.DEV, groups=bench.GROUPS, fields=bench.FIELDS, source={})
    paths = [tmp_path / "cpu4", tmp_path / "cpu9"]
    for cpu, path in zip((4, 9), paths, strict=True):
        receipt["cpu"] = cpu
        path.write_text(json.dumps(receipt))
    bench.require_pass(paths, {})
    receipt["blocks"][-1]["A"].pop()
    paths[-1].write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        bench.require_pass(paths, {})


def test_first_read_uses_utf8_and_escaped_record():
    record = {"text": '東京"\\\n', "revision_state": "active", "metadata": "é"}
    raw = json.dumps({"records": [record]}, indent=2).encode()
    compact = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
    assert bench.first_sizes(raw) == [9, len(compact)]
    record["revision_state"] = "inactive"
    with pytest.raises(AssertionError):
        bench.first_sizes(json.dumps({"records": [record]}))


def test_both_size_limits_are_inclusive():
    assert bench.qualifies("5", 3072, 3840)
    assert not bench.qualifies("17", 3073, 3840)
    assert not bench.qualifies("32", 3072, 3841)
    assert not bench.qualifies("1", 500, 1000)


def test_off_panel_language_selection_is_local(monkeypatch):
    class Writer:
        def remember(self, space, *, request_id, **kwargs):
            key = f"{space}\0editor\0{request_id}"
            return {"space": space, "memory_id": "team-" + sha256(key.encode()).hexdigest()}

    original = bench.pc.HELD
    monkeypatch.setattr(bench, "HELD", 903)
    for seed in (902, 903):
        rows, cases = bench.build(Writer(), seed)
        assert original == bench.pc.HELD
        assert len(cases) == 72
        assert all(
            rows[space][levels[0][0]]["text"].isascii() == (seed == 902)
            for space, levels, _ in cases
        )
