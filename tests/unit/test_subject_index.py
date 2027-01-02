"""Small synthetic controls for the isolated subject index pilot."""

import json
import tempfile

import pytest

from tests.benchmarks import subject_index as pilot


async def test_disposable_pair_and_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    panel = pilot.Panel(57, 2020, 40, 4)
    result = await pilot.run(panel, pairs=1)
    assert not list(tmp_path.iterdir())
    assert set(result["output_sha256"]) == {"selection", "full", "broad", "written"}
    for arm, data in result["pairs"][0].items():
        profiles = result["plans"][arm]
        assert set(profiles) == {"selective", "hot", "absent", "broad"}
        assert all(p["plan"] and p["vm_steps"] > 0 for p in profiles.values())
        blocks = data["blocks"]
        assert [blocks[k]["n"] for k in ("full", "selection", "broad", "write")] == [
            160,
            160,
            8,
            64,
        ]
        assert [blocks[k]["n"] for k in ("full_selective", "full_hot", "full_absent")] == [
            80,
            64,
            16,
        ]


def synthetic_receipt(seed):
    def arm(indexed):
        blocks = {k: {"total": 100} for k in ("write", "broad")}
        for op in pilot.OPS:
            blocks[op] = {
                "total": 32_000_000 if indexed else 40_000_000,
                "p95": 100,
                "hot90_ns_per_query": 10,
            }
            for kind in ("hot", "absent"):
                blocks[f"{op}_{kind}"] = {"total": 100}
        return {
            "first_open": 100_000 if indexed else 0,
            "reopens": [1] * 5,
            "before": 10,
            "after": 10,
            "blocks": blocks,
        }

    return {
        "seed": seed,
        "keys": 128 if seed == pilot.DEV[0] else 256,
        "versions": 32,
        "pairs": [{"original": arm(False), "indexed": arm(True)} for _ in range(8)],
    }


def test_paired_cutoffs_and_cost_guards():
    receipt = synthetic_receipt(pilot.HOLDOUT[0])
    metrics = pilot.score(receipt)
    assert metrics["passed"]
    assert metrics["primary"]["full"]["break_even_reads"] == 2
    for pair in receipt["pairs"]:
        arm = pair["indexed"]
        arm["blocks"]["full"]["total"] += 1
        arm["blocks"]["selection_hot"]["total"] = 111
        arm["blocks"]["broad"]["total"] = 110
        arm["after"] += 65536 + 64 * 256 * 32 + 1
    assert set(pilot.score(receipt)["failed"]) == {
        "full_20pct",
        "full_50us",
        "selection_hot_total_ratio",
        "added_bytes_after",
    }


def test_six_wins_cannot_pass_on_median_alone():
    receipt = synthetic_receipt(pilot.DEV[0])
    for pair in receipt["pairs"][:2]:
        pair["indexed"]["blocks"]["selection"]["total"] = 80_000_000
    decision = pilot.score(receipt)
    assert decision["primary"]["selection"]["wins"] == 6
    assert set(decision["failed"]) == {"selection_wins", "selection_lower_bound"}


def test_holdout_requires_two_recomputable_passing_receipts(tmp_path):
    receipt = synthetic_receipt(pilot.DEV[0])
    receipt["decision"] = pilot.score(receipt)
    paths = [tmp_path / "a", tmp_path / "b"]
    for cpu, path in zip((4, 9), paths, strict=True):
        receipt["identity"] = {"cpu": cpu}
        receipt.update(input_sha256="fixture", output_sha256="checks", queries_sha256="queries")
        path.write_text(json.dumps(receipt))
    pilot.require_development(paths, receipt["identity"])
    with pytest.raises(AssertionError):
        pilot.require_development([paths[0]] * 2, receipt["identity"])
    receipt["pairs"][1]["indexed"]["after"] += 1_000_000
    paths[1].write_text(json.dumps(receipt))
    with pytest.raises(AssertionError):
        pilot.require_development(paths, receipt["identity"])
