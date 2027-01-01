"""Exercise generated inputs and artificial timing observations only."""

from collections import Counter

import pytest

from morgan_brain.memory.knowledge.extract import content_words, shared_words
from tests.benchmarks import fact_words as fw


def test_generator_off_panel():
    data = fw.synthetic(55)
    assert data == fw.synthetic(55)
    facts = data["facts"]
    assert len({f[1] for f in facts}) == 1024
    texts = [" ".join(row[1:]) for row in facts]
    assert Counter(len(content_words(t)) for t in texts) == {5: 205, 7: 614, 9: 205}
    terms = content_words(" ".join(texts))
    assert any(not w.isascii() for w in terms)
    assert len({text for key, text in data["queries"]}) == 48
    cells = Counter()
    for key, text in data["queries"]:
        kind, n, i = key.split("-")
        words = content_words(text)
        assert len(words) == int(n)
        cells[kind, n] += 1
        if kind == "exact":
            assert words <= terms
        elif kind == "prefix":
            assert words.isdisjoint(terms)
            assert shared_words(words, " ".join(terms)) == len(words)
            for w in words:
                assert any(t.startswith(w) if int(i) % 2 else w.startswith(t) for t in terms)
        else:
            assert shared_words(words, " ".join(terms)) == 0
            assert all(w.startswith("port") for w in words) == (kind == "collision")
    assert len(cells) == 12 and set(cells.values()) == {4}


def test_schedules():
    assert fw.schedule("AB") == [(s, o) for s in (0, 301) for o in ("AB", "BA") * 3]
    assert len(set(fw.schedule("ABC"))) == 12


def sample(value, peak=100, control=100):
    return {
        "primary": {"ns": [value] * 48, "peak": [peak] * 8},
        "control": {"ns": [control] * 24, "peak": [peak] * 8},
    }


@pytest.mark.parametrize(
    ("peak", "control", "winner"), [(110, 110, "C"), (111, 110, "B"), (110, 111, "B")]
)
def test_inclusive_thresholds_and_no_reselection(peak, control, winner):
    blocks = [
        {"A": sample(100), "B": sample(80), "C": sample(72, peak, control)} for _ in range(12)
    ]
    result = fw.score(blocks)
    assert result["selected"] == winner
    assert result["results"]["B"]["passed"]
    assert fw.score(blocks, "C")["selected"] == ("C" if winner == "C" else None)
    assert fw.score(blocks, "B")["selected"] == "B"


def test_development_guard_rejects_inconsistent_choice(tmp_path):
    paths = [tmp_path / "producer", tmp_path / "validator"]
    for p, cpu, n in zip(paths, [4, 9], [73, 72], strict=True):
        blocks = [
            {"A": sample(100), "B": sample(80), "C": sample(n), "hashseed": s, "order": o}
            for s, o in fw.schedule("ABC")
        ]
        p.write_bytes(
            fw.encode(
                {
                    "identity": {},
                    "seed": fw.DEV,
                    "cpu": cpu,
                    "fixture": {"input": fw.PUBLIC, "queries": fw.QUESTIONS},
                    "answers": {},
                    "blocks": blocks,
                    "score": fw.score(blocks),
                }
            )
        )
    with pytest.raises(AssertionError):
        fw.prior(paths, {})
