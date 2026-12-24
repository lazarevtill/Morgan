"""A trusted consumer records exact artifact observations outside the memory service."""

from __future__ import annotations

import os
import runpy
from pathlib import Path

import pytest

from morgan_brain.team_artifacts import TeamArtifact, publish_artifact, resolve_artifact
from morgan_brain.team_audit import GENESIS, AuditJournal, AuditObservation
from morgan_brain.team_client import TeamMemoryClient

DEMO = Path(__file__).resolve().parents[2] / "examples" / "team-memory" / "demo.py"


@pytest.mark.skipif(os.name != "posix", reason="operator-private POSIX audit path")
def test_real_http_observation_change_and_independent_audit(tmp_path: Path) -> None:
    demo = runpy.run_path(str(DEMO))
    service, keys = demo["make_demo_service"](tmp_path)
    private = tmp_path / "operator"
    private.mkdir(mode=0o700)
    path = private / "audit.db"
    journal = AuditJournal(path)
    phrase = "Synthetic original not in audit database"
    try:
        with demo["serve_demo"](service) as origin:
            client = TeamMemoryClient(origin, keys["local-demo"])
            original = publish_artifact(
                client,
                "platform",
                TeamArtifact(kind="capture", title="Original", text=phrase, origin="fixture"),
                request_id="source",
            )
            source = str(original["memory_id"])
            derived = publish_artifact(
                client,
                "platform",
                TeamArtifact(
                    kind="distill",
                    title="Summary",
                    text="Review",
                    origin="agent",
                    source_ids=[source],
                ),
                request_id="summary",
            )
            memory_id = str(derived["memory_id"])
            first = resolve_artifact(client, "platform", memory_id)
            assert first["lineage"]["current"] is True
            first_digest = str(first["observation_sha256"])
            anchor = journal.append(
                AuditObservation(
                    receipt_id="before",
                    space="platform",
                    memory_id=memory_id,
                    observer="separate-reviewer",
                    observation_sha256=first_digest,
                    disposition="observed",
                ),
                expected_head=GENESIS,
            ).head_sha256
            publish_artifact(
                client,
                "platform",
                TeamArtifact(kind="capture", title="Correction", text="New", origin="fixture"),
                request_id="correction",
                revises=[source],
            )
            second = resolve_artifact(client, "platform", memory_id)
            assert second["lineage"]["current"] is False
            assert second["observation_sha256"] != first_digest
            final = journal.append(
                AuditObservation(
                    receipt_id="after",
                    space="platform",
                    memory_id=memory_id,
                    observer="separate-reviewer",
                    observation_sha256=str(second["observation_sha256"]),
                    disposition="withheld",
                ),
                expected_head=anchor,
            ).head_sha256
            assert journal.verify(expected_head=final) == 2
    finally:
        journal.close()
    assert phrase.encode() not in path.read_bytes()
