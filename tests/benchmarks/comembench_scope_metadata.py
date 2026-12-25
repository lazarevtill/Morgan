"""Reproduce a metadata-only, source-grounded scope check, not CoMemBench scoring.

Only the three pinned public annotation files are read. No upstream document text,
task prompts, benchmark executable code, environment images or evaluation oracles
are sent to the memory service.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from morgan_brain.team_client import TeamMemoryClient
from tests.integration.test_team_enterprise_config import (
    _baseline,
    _credentials,
    _key,
    _serve,
    _write,
)

FILES = {
    "topology_descriptors.jsonl": (
        281937,
        "9a110bcffa16a3e39a83542d4ffa381f810b3971a0905e0d45ef3f1971daf47d",
    ),
    "node_contexts.jsonl": (
        9851202,
        "33397c47a8cd2b22f9b3dcd4d8592534435b8348eb9665becb2d634ebbd3ec24",
    ),
    "workflow_families.jsonl": (
        21663547,
        "f443b9bef88099b4fac928642a37aa3a5d3befa59cddeb1301c84ea0c6dfdf14",
    ),
}


def _read(directory: Path, name: str) -> list[dict[str, Any]]:
    path, (size, digest) = directory / name, FILES[name]
    assert path.stat().st_size == size
    content = path.read_bytes()
    assert sha256(content).hexdigest() == digest
    return [json.loads(line) for line in content.splitlines()]


def _check_graphs(families: list[dict], contexts: list[dict], descriptors: list[dict]) -> dict:
    context_refs = {(row["family_id"], row["node_id"]): row["context_ref"] for row in contexts}
    family_by_id = {row["family_id"]: row for row in families}
    assert len(family_by_id) == len(families) == len(descriptors) == 800
    assert len(context_refs) == len(contexts) == 8975
    assert len({row["context_ref"] for row in contexts}) == len(contexts)
    assert {row["family_id"] for row in descriptors} == set(family_by_id)
    node_count, edge_count = 0, 0
    for family in families:
        nodes = {node["node_id"] for node in family["nodes"]}
        assert len(nodes) == len(family["nodes"])
        for node in family["nodes"]:
            assert context_refs[(family["family_id"], node["node_id"])] == node["local_context_ref"]
        for edge in family["task_edges"]:
            assert edge["from"] in nodes
            assert edge["to"] in nodes
        node_count += len(nodes)
        edge_count += len(family["task_edges"])
    assert node_count == len(contexts)
    return {
        "families": len(families),
        "graph_nodes_and_context_refs": node_count,
        "graph_edges": edge_count,
        # Counts differ across published schema versions; the cause is unknown.
        # Do not use the descriptor counts as ground truth.
        "descriptor_node_count_differs_from_graph": sum(
            row["node_count"] != len(family_by_id[row["family_id"]]["nodes"]) for row in descriptors
        ),
        "descriptor_edge_count_differs_from_graph": sum(
            row["edge_count"] != len(family_by_id[row["family_id"]]["task_edges"])
            for row in descriptors
        ),
    }


def _partitions(contexts: list[dict]) -> list[list[dict]]:
    families: dict[str, list[dict]] = defaultdict(list)
    for row in contexts:
        if row["domain"] != "offline_information_retrieval":
            continue
        scope = row["local_context"]
        if "partition_id" not in scope or "candidate_docids" not in scope:
            continue
        # Project annotation identifiers, not question, source text or agent instructions.
        families[row["family_id"]].append(
            {
                "family_id": row["family_id"],
                "node_id": row["node_id"],
                "partition_id": scope["partition_id"],
                "candidate_docids": scope["candidate_docids"],
            }
        )
    eligible = [
        sorted(families[key], key=lambda row: row["partition_id"])
        for key in sorted(families)
        if len(families[key]) >= 2
    ]
    assert len(eligible) == 198
    return [group[:2] for group in eligible[::10]]


def _capture(
    config: dict, records: list[list[dict]], url: str, env: dict[str, str]
) -> list[list[tuple[str, str, str]]]:
    writer = TeamMemoryClient(url, env[_key("writer")])
    groups = []
    for index, items in enumerate(records):
        pair = []
        for side, item in enumerate(items):
            space = f"fixture-{index:02}-{side}"
            assert space in config["spaces"]
            text = "Candidate partition metadata\n" + json.dumps(item, sort_keys=True)
            receipt = writer.remember(space, text, request_id="initial-metadata")
            pair.append((space, str(receipt["memory_id"]), text))
        groups.append(pair)
    return groups


def _check(reader: TeamMemoryClient, record: tuple[str, str, str]) -> None:
    space, identity, text = record
    response = reader.recall(space, "candidate partition metadata", limit=3)
    assert response["space"] == space
    assert [(row["memory_id"], row["text"]) for row in response["memories"]] == [(identity, text)]
    evidence = reader.evidence(space, [identity])
    assert evidence["missing_ids"] == []
    assert evidence["records"][0]["text"] == text


def test_public_workflow_metadata_scope_projection(tmp_path: Path) -> None:
    if not (directory := os.environ.get("COMEMBENCH_METADATA_DIR")):
        pytest.skip("Supply the three pinned public CoMemBench annotation files")
    root = Path(directory)
    families = _read(root, "workflow_families.jsonl")
    contexts = _read(root, "node_contexts.jsonl")
    descriptors = _read(root, "topology_descriptors.jsonl")
    receipt = _check_graphs(families, contexts, descriptors)
    groups = _partitions(contexts)
    config, env = _baseline(tmp_path), _credentials()
    spaces = [f"fixture-{index:02}-{side}" for index in range(len(groups)) for side in (0, 1)]
    config["spaces"] = spaces
    config["agents"] = {
        "writer": {"token_env": _key("writer"), "grants": {space: ["write"] for space in spaces}},
        "reader": {"token_env": _key("reader"), "grants": {space: ["read"] for space in spaces}},
    }
    cfg = tmp_path / "metadata-team.json"
    _write(cfg, config)
    with _serve(cfg, env) as (url, _):
        saved = _capture(config, groups, url, env)
    with _serve(cfg, env) as (url, _):
        reader = TeamMemoryClient(url, env[_key("reader")])
        for a, b in saved:
            for item in (a, b, a):
                _check(reader, item)
    print(
        json.dumps(
            receipt
            | {
                "sampled_retrieval_families": len(groups),
                "scope_records": len(spaces),
                "post_restart_scoped_recall_and_exact_reads": 3 * len(groups),
                "official_comembench_score": None,
            },
            sort_keys=True,
        )
    )
