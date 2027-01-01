"""Synthetic controls for QuAC splitting and human evidence offsets."""

from pathlib import Path

import pytest

from tests.benchmarks.quac_inputs import _split, labels, partition, windows


def _article(key: str, title: str, text: str, size: int = 1) -> dict:
    paragraph = {
        "id": key,
        "context": text + " CANNOTANSWER",
        "qas": [{"id": f"{key}-{i}"} for i in range(size)],
    }
    return {"title": title, "paragraphs": [paragraph]}


def test_split_links_transitively_and_balances_questions() -> None:
    data = [
        _article("c", "Straße", "  Section  "),
        _article("a", "Book", "New\tedition"),
        _article("b", " STRASSE ", "Ｎew   EDITION"),
        _article("d", "Section", "Book", 2),  # Title and text are separate namespaces.
        _article("e", "Other", "Sample"),
        _article("f", "Last", "Final"),
    ]
    manifest, splits = _split(data)
    assert _split(data[::-1]) == (manifest, splits)
    assert manifest["components"] == 4
    assert manifest["dev"] == {"questions": 4, "dialogues": 4, "components": 2}
    assert manifest["held"] == {"questions": 3, "dialogues": 2, "components": 2}
    # The hash of f precedes e, restoring a tie after the two-question component.
    assert [(group, p["id"]) for group, p in splits["held"]] == [("d", "d"), ("f", "f")]
    assert [(group, p["id"]) for group, p in splits["dev"]] == [
        ("a", "a"),
        ("a", "b"),
        ("a", "c"),
        ("e", "e"),
    ]
    assert splits["dev"][2][1]["context"] == "  Section  "


def test_reject_bad_file_ids_and_terminator(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="validation file"):
        partition(path)
    a, b = _article("a", "A", "First"), _article("b", "B", "Second")
    with pytest.raises(ValueError, match="duplicate dialogue"):
        _split([a, a])
    b["paragraphs"][0]["qas"] = a["paragraphs"][0]["qas"]
    with pytest.raises(ValueError, match="duplicate question"):
        _split([a, b])
    b["paragraphs"][0]["context"] = "CANNOTANSWER extra"
    with pytest.raises(ValueError, match="terminal marker"):
        _split([b])


def test_human_votes_only_and_no_repair_of_unusable_spans() -> None:
    no = {"text": "CANNOTANSWER", "answer_start": 99}
    yes = {"text": "owl", "answer_start": 2}
    text = "é owl"
    qa = {"orig_answer": no, "answers": [yes, no]}
    assert labels(qa, text) == (False, [(2, 5)], True, True, 0)
    qa["answers"].append(no)
    assert labels(qa, text) == (True, [(2, 5)], True, False, 0)
    qa["answers"] = [no, {"text": "owl", "answer_start": 1}, {"text": "owl", "answer_start": -3}]
    assert labels(qa, text) == (False, [], True, False, 2)
    assert labels({"answers": [yes, yes]}, text) == (False, [(2, 5), (2, 5)], False, False, 0)
    assert labels({"answers": [no]}, text) == (True, [], False, False, 0)


def test_windows_preserve_offsets_across_unicode_whitespace() -> None:
    block = "owl\t" * 99 + "jay\u2003\n"
    first = "  " + block
    text = first + block + "finch  "
    a, b = len(first), len(first + block)
    assert windows(first) == [(0, a)]
    assert windows(text) == [(0, a), (a, b), (b, len(text))]
    assert "".join(text[i:j] for i, j in windows(text)) == text
    assert windows("") == []
