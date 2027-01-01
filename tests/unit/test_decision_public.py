"""Public transfer checks on invented documents only."""

import pytest

from tests.benchmarks import decision_public as pub


def test_pinned_source_inventory():
    assert len(pub.REQUESTED) == len(set(pub.REQUESTED)) == 60
    assert len(pub.IDS) == len(set(pub.IDS)) == 57
    assert set(pub.REQUESTED) - set(pub.IDS) == {184, 185, 190}


@pytest.mark.asyncio
async def test_fixture_and_omissions(tmp_path, monkeypatch):
    monkeypatch.setattr(pub, "IDS", (12, 34))
    for n, body in ((12, "# Plan\r\nRead AIP-34 and AIP-999999."), (34, "Notes for authors.")):
        (tmp_path / f"{n:04}.md").write_bytes(f"---\r\nid: {n}\r\n---\r\n{body}".encode())
    files, m = pub.inventory(tmp_path)
    assert not m["errors"] and m["referenced"] == ["AIP-34"]
    assert m["controls"] == ["AIP-999999"] and m["absent"] == "AIP-999998"
    assert files[0][1].endswith("# Plan\nRead AIP-34 and AIP-999999.")
    assert not pub.substantive(pub.bench.chunks(files)[0])
    assert pub.substantive(pub.bench.chunks(files)[-1])
    rows = await pub.capture(files, m)
    rows[m["absent"]]["rank"] = [0]
    result = pub.judge(rows, rows, m)
    assert not result["passed"] and "absence" in result["issues"][m["absent"]]
    assert result["scores"]["uncited"]["n"] == 1


def test_inventory_accounts_for_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(pub, "IDS", (20, 40))
    (tmp_path / "0020.md").write_bytes(b"---\nid: 40\n---\n# Heading\n")
    _, m = pub.inventory(tmp_path)
    assert m["errors"] == {"0020.md": "id mismatch", "0040.md": "FileNotFoundError"}
