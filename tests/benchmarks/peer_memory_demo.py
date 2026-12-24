"""One-command public-document + explicitly synthetic team/personal memory demo."""

from __future__ import annotations

import copy
import json
import os
import re
import socket
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import pytest

from morgan_brain.team_artifacts import TeamArtifact, publish_artifact
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError
from morgan_brain.team_context import preview_artifact_context, verify_context_preview
from morgan_brain.team_handbook import HandbookSource, load_handbooks
from tests.integration.test_team_enterprise_config import (
    _baseline,
    _credentials,
    _key,
    _reload,
    _serve,
    _write,
)

SOURCE = "f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe"
FILES = ["docs/MEMORY_GUARANTEES.md", "docs/READER_CAPABILITY.md"]
# Frozen manually authored query / evidence substring pairs; no tuning.
QUERIES = (
    ("single record project get", "Single-record"),
    ("exact evidence source IDs", "Exact evidence contract"),
    ("owner project authentication", "Caller identities are attribution"),
    ("distinct facts effective time", "Effective time"),
    ("reader contextual useful continuation", "For useful life/project continuation"),
    ("adapter advertised model identity", "advertised model identity"),
    ("semantic product admission panel", "14/16 strict useful answers"),
    ("can forgotten memory recall exports", "Erasure cannot recall external exports"),
)


def _git_bytes(root: Path, *args: str) -> bytes:
    # Explicit -C alone does not override inherited GIT_DIR/GIT_WORK_TREE or an index.
    # Keep only controlled execution settings for both fixture writes and source reads.
    env = {
        "PATH": os.defpath,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_TERMINAL_PROMPT": "0",
        "LC_ALL": "C",
    }
    return subprocess.check_output(
        ["git", "--literal-pathspecs", "-C", str(root), *args], env=env, timeout=15
    )


def _git(root: Path, *args: str) -> str:
    return _git_bytes(root, *args).decode("utf-8").strip()


def _handbook(root: Path) -> tuple[Path, str]:
    source = Path.cwd()
    root.mkdir()
    _git(root, "init", "-q", "--template=")
    _git(root, "config", "--local", "user.name", "Synthetic fixture")
    _git(root, "config", "--local", "user.email", "fixture@example.test")
    for name in [*FILES, "LICENSE", "NOTICE"]:
        target = root / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(_git_bytes(source, "show", f"{SOURCE}:{name}"))
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "Pinned Apache-2.0 source documents")
    return root, _git(root, "rev-parse", "HEAD")


def test_handbook_fixture_ignores_caller_git_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A separate disposable caller repository deliberately lacks the pinned source commit.
    source = Path.cwd()
    caller = tmp_path / "caller"
    caller.mkdir()
    _git(caller, "init", "-q", "--template=")
    _git(caller, "config", "--local", "user.name", "Caller fixture")
    _git(caller, "config", "--local", "user.email", "caller@example.test")
    (caller / "sentinel").write_text("caller fixture only\n", encoding="utf-8")
    _git(caller, "add", "sentinel")
    _git(caller, "commit", "-qm", "Caller fixture")
    git_dir = caller / ".git"
    before = {name: (git_dir / name).read_bytes() for name in ("HEAD", "index", "config")}
    caller_head = _git(caller, "rev-parse", "HEAD")
    expected = {
        name: _git_bytes(source, "show", f"{SOURCE}:{name}")
        for name in [*FILES, "LICENSE", "NOTICE"]
    }

    for key, value in {
        "GIT_DIR": str(git_dir),
        "GIT_WORK_TREE": str(caller),
        "GIT_INDEX_FILE": str(git_dir / "index"),
        "GIT_CONFIG": str(git_dir / "config"),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "user.name",
        "GIT_CONFIG_VALUE_0": "Conflicting caller name",
    }.items():
        monkeypatch.setenv(key, value)

    fixture, revision = _handbook(tmp_path / "handbook")
    assert _git(fixture, "rev-parse", "--show-toplevel") == str(fixture.resolve())
    assert _git(fixture, "config", "--local", "user.name") == "Synthetic fixture"
    assert _git(fixture, "rev-parse", "HEAD") == revision
    for name, content in expected.items():
        assert (fixture / name).read_bytes() == content
        assert _git_bytes(fixture, "show", f"{revision}:{name}") == content
    assert _git(caller, "rev-parse", "HEAD") == caller_head
    assert {name: (git_dir / name).read_bytes() for name in before} == before
    assert (caller / "sentinel").read_text(encoding="utf-8") == "caller fixture only\n"


def _personal(root: Path, *args: str) -> dict:
    root.mkdir(exist_ok=True)
    env = {
        "PATH": os.defpath,
        "HOME": str(root),
        "PYTHONPATH": str(Path.cwd()),
        "MORGAN_DATA_DIR": str(root / "private-db"),
        "MORGAN_OWNER_USER_ID": "demo-owner",
        "MORGAN_EMBEDDING_BACKEND": "none",
    }
    result = subprocess.run(
        [sys.executable, "-m", "morgan_brain.surfaces.cli", *args, "--json"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return json.loads(result.stdout)


def _personal_check(root: Path) -> None:
    _personal(
        root, "remember", "Private release preference: review on Mondays", "--project", "personal"
    )
    _personal(
        root, "remember", "Private other project: review on Thursdays", "--project", "other-private"
    )
    _personal(root, "remember", "Private work project: release preference", "--project", "demo")
    one = _personal(root, "recall", "private release preference review", "--project", "demo")
    both = _personal(
        root,
        "recall",
        "private release preference review",
        "--project",
        "demo",
        "--include-personal",
    )
    assert {row["project"] for row in one["results"]} == {"demo"}
    assert {row["project"] for row in both["results"]} == {"demo", "personal"}


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def _measure(reader: TeamMemoryClient, handbook: Path, revision: str, mode: str) -> None:
    chunks = load_handbooks(
        [HandbookSource(name="guide", checkout=str(handbook), commit=revision, files=FILES)]
    )
    # Plain unique-term overlap baseline and identical corpus / target labels.
    # A tie is kept in original chunk order; zero-overlap chunks are not retrieved.
    elapsed, matched, baseline = [], [], []
    first, baseline_first = [], []
    for query, expected in QUERIES:
        started = perf_counter()
        found = reader.recall("platform", query, limit=3)["handbook"]
        elapsed.append((perf_counter() - started) * 1000)
        assert found["mode"] == mode
        assert all(hit["commit"] == revision for hit in found["matches"])
        matched.append(any(expected in hit["text"] for hit in found["matches"]))
        first.append(bool(found["matches"]) and expected in found["matches"][0]["text"])
        terms = _words(query)
        ranked = sorted(chunks, key=lambda row: -len(terms & _words(row.searchable)))
        baseline.append(
            any(expected in row.text for row in ranked[:3] if terms & _words(row.searchable))
        )
        baseline_first.append(
            bool(terms & _words(ranked[0].searchable)) and expected in ranked[0].text
        )
    print(
        json.dumps(
            {
                "handbook_mode": mode,
                "handbook_chunks": len(chunks),
                "queries": len(QUERIES),
                "morgan_target_hit_at_3": sum(matched),
                "plain_overlap_hit_at_3": sum(baseline),
                "morgan_cases": matched,
                "plain_overlap_cases": baseline,
                "morgan_target_hit_at_1": sum(first),
                "plain_overlap_hit_at_1": sum(baseline_first),
                "http_recall_median_ms": round(median(elapsed), 2),
                "http_recall_max_ms": round(max(elapsed), 2),
            }
        )
    )


def _team_notes(
    writer: TeamMemoryClient, reader: TeamMemoryClient, other: TeamMemoryClient, mode: str
) -> None:
    def capture(text: str, request_id: str, revises: list[str] | None = None) -> str:
        return str(
            publish_artifact(
                writer,
                "platform",
                TeamArtifact(kind="capture", title="Release note", text=text, origin="synthetic"),
                request_id=request_id,
                revises=revises or [],
            )["memory_id"]
        )

    old = capture("Shared release preference: Tuesday", "old")
    current = capture("Shared release preference: Wednesday", "current", [old])
    withheld = capture("Synthetic restricted-for-preview appendix", "appendix")
    root = str(
        publish_artifact(
            writer,
            "platform",
            TeamArtifact(
                kind="distill",
                title="Release handoff",
                text="Review current release note",
                origin="synthetic",
                source_ids=[current, withheld],
            ),
            request_id="root",
        )["memory_id"]
    )
    evidence = reader.evidence("platform", [old, current])
    assert [row["revision_state"] for row in evidence["records"]] == ["inactive", "active"]
    preview = preview_artifact_context(reader, "platform", root, selected_ids=[current])
    # Capture the original fresh service response separately. This is not an external
    # trust anchor or permission proof; it tests later integrity relative to that response.
    original_digest = preview["preview_sha256"]
    original_namespace = preview["source"]["namespace"]
    verify_context_preview(
        preview, expected_sha256=original_digest, expected_namespace=original_namespace
    )
    changed = copy.deepcopy(preview)
    changed["included"][1]["text"] = "Synthetic amended copy"
    changed["included"][1]["content_sha256"] = sha256(b"Synthetic amended copy").hexdigest()
    changed_body = {key: value for key, value in changed.items() if key != "preview_sha256"}
    changed["preview_sha256"] = sha256(
        json.dumps(
            changed_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    with pytest.raises(ValueError, match="preview digest mismatch"):
        verify_context_preview(
            changed, expected_sha256=original_digest, expected_namespace=original_namespace
        )
    assert [row["memory_id"] for row in preview["included"]] == [root, current]
    assert "restricted-for-preview" not in json.dumps(preview)
    assert preview["transfer_authorized"] is False
    for call, status in (
        (lambda: reader.remember("platform", "forbidden"), 403),
        (lambda: other.recall("platform", "release preference"), 403),
        (lambda: other.evidence("platform", [current]), 403),
    ):
        with pytest.raises(TeamMemoryRequestError) as refused:
            call()
        assert refused.value.status == status
    found = reader.recall("platform", "private release preference")
    assert "Private release preference" not in json.dumps(found)
    assert old not in [row["memory_id"] for row in found["memories"]]
    shared = reader.recall("platform", "shared release preference Wednesday")
    assert current in [row["memory_id"] for row in shared["memories"]]
    if mode == "hybrid":
        assert shared["mode"] == "hybrid"


def _validated_endpoint(endpoint: str | None) -> str | None:
    """Only an explicitly configured literal loopback embedding URL for this demo."""
    if endpoint is None:
        return None
    match = re.fullmatch(r"http://(?:127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})/v1", endpoint)
    if match is None or not 1 <= int(match.group(1)) <= 65535:
        raise ValueError("Peer demo requires literal loopback HTTP with explicit port and /v1")
    return endpoint


@pytest.mark.parametrize("endpoint", [None, "http://127.0.0.1:8000/v1", "http://[::1]:65535/v1"])
def test_peer_demo_accepts_literal_loopback(endpoint: str | None) -> None:
    assert _validated_endpoint(endpoint) == endpoint


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "http://localhost:8000/v1",
        "https://127.0.0.1:8000/v1",
        "http://192.0.2.1:8000/v1",
        "http://127.0.0.1/v1",
        "http://127.0.0.1:0/v1",
        "http://127.0.0.1:08000/v1",
        "http://[::1]:00080/v1",
        "http://127.0.0.1:65536/v1",
        "http://127.0.0.1:8000/v1/",
        "http://127.0.0.1:8000/v1?x=1",
        "http://127.0.0.1:8000/v1#x",
        "http://name@127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/v1\n",
        "http://127.0.0.2:8000/v1",
    ],
)
def test_peer_demo_rejects_noncanonical_endpoint(endpoint: str) -> None:
    with pytest.raises(ValueError, match="literal loopback"):
        _validated_endpoint(endpoint)


def test_public_handbook_team_and_personal_memory(tmp_path: Path) -> None:
    endpoint = _validated_endpoint(os.environ.get("PEER_DEMO_EMBEDDING_ENDPOINT"))
    handbook, revision = _handbook(tmp_path / "handbook")
    _personal_check(tmp_path / "personal")
    cfg, env = tmp_path / "team.json", _credentials()
    config = _baseline(tmp_path)
    config["agents"]["writer"]["grants"]["platform"] = ["read", "write"]
    config["handbooks"] = {
        "platform": [
            {"name": "guide", "checkout": str(handbook), "commit": revision, "files": FILES}
        ]
    }
    # Optional explicitly chosen local embedding server; default binds but does not listen.
    mode = "hybrid" if endpoint else "lexical_only"
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        config["handbook_embedding"] = {
            "endpoint": endpoint or f"http://127.0.0.1:{unavailable.getsockname()[1]}/v1",
            "model": os.environ.get("PEER_DEMO_EMBEDDING_MODEL", "unavailable-fixture"),
        }
        if endpoint:
            config["note_embedding"] = {**config["handbook_embedding"], "dimension": 384}
        _write(cfg, config)
        with _serve(cfg, env) as (url, process):
            writer, reader, other = (
                TeamMemoryClient(url, env[_key(name)]) for name in ("writer", "reader", "other")
            )
            _measure(reader, handbook, revision, mode)
            _team_notes(writer, reader, other, mode)
            guide = handbook / FILES[0]
            guide.write_text(
                guide.read_text() + "\n## Synthetic release marker\nPeerdemoZebra marker.\n"
            )
            assert "PeerdemoZebra" not in json.dumps(
                reader.recall("platform", "PeerdemoZebra")["handbook"]["matches"]
            )
            _git(handbook, "add", FILES[0])
            _git(handbook, "commit", "-qm", "Synthetic amendment")
            changed = _git(handbook, "rev-parse", "HEAD")
            assert "PeerdemoZebra" not in json.dumps(
                reader.recall("platform", "PeerdemoZebra")["handbook"]["matches"]
            )
            config["handbooks"]["platform"][0]["commit"] = changed
            _write(cfg, config)
            _reload(process, cfg.parent / "server.log", "team-memory.reloaded")
            found = reader.recall("platform", "PeerdemoZebra")["handbook"]["matches"]
            assert all(row["commit"] == changed for row in found)
            assert any("PeerdemoZebra" in row["text"] for row in found)
            other_result = other.recall("other", "PeerdemoZebra")
            assert other_result["space"] == "other" and other_result["memories"] == []
            assert "handbook" not in other_result
    private = _personal(
        tmp_path / "personal", "recall", "shared release preference", "--project", "personal"
    )
    assert "Shared release preference" not in json.dumps(private)
