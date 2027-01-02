"""Synthetic preflight checks independent of both public files."""

import pytest

from tests.benchmarks import title_cohort as tc


def sample():
    return {
        "id": "sample",
        "answerable": True,
        "question": "Where next?",
        "question_decomposition": [
            {"id": i + 1, "question": f"Part {i}", "paragraph_support_idx": i} for i in (0, 1)
        ],
        "paragraphs": [
            {"idx": i, "title": "One_Title", "paragraph_text": f"Body {i}", "is_supporting": i < 2}
            for i in range(17)
        ],
    }


def test_normalization_and_multibyte_json():
    assert tc.tokens("Straße_Ａ/東京-34!") == ("strasse", "a", "東京", "34")
    assert tc.encode(["ß", 3]) == '["ß",3]'.encode()


def test_repeated_titles_and_short_pools_keep_original_indices():
    record = sample()
    record["paragraphs"][2]["title"] = "password"
    meta, split = tc._partition([record], set(), set())
    (row,) = split["dev"] + split["held"]
    assert row["gold"] == {0, 1}
    assert [p[0] for p in row["paragraphs"]] == [0, 1, *range(3, 17)]
    assert meta["removed_hops"] == {"2": 1}
    assert not meta["eligible"]
    assert b"sample" not in tc.encode(meta) and b"Body" not in tc.encode(meta)


def test_exclusions_overlap_but_are_counted_once():
    record = sample()
    record["paragraphs"][0]["paragraph_text"] = "password"
    questions = {tc.tokens("WHERE NEXT"), tc.tokens("part_1")}
    meta, _ = tc._partition([record], questions, {tc.tokens("one title")})
    assert meta["excluded_hops"] == {"2": 1}
    assert meta["exclusions"][0]["reasons"] == [
        "squad_query",
        "squad_component",
        "squad_title",
        "required_screen",
    ]


def test_invalid_support_or_release_refused(tmp_path):
    record = sample()
    record["question_decomposition"][0]["paragraph_support_idx"] = 3
    with pytest.raises(ValueError, match="support"):
        tc._partition([record], set(), set())
    (tmp_path / tc.SQUAD).write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        tc.load(tmp_path)


def test_large_bridge_does_not_register_its_other_keys():
    ids = sorted(map(str, range(19)), key=lambda q: tc.digest([7193, "row", q]))
    keys = {q: {"a"} for q in ids[:8]} | {q: {"b"} for q in ids[8:16]}
    keys[ids[16]] = {"a", "b", "c"}
    keys[ids[17]] = {"c"}
    keys[ids[18]] = {"a"}
    groups = tc._group(keys)
    assert ids[16] not in groups
    assert groups[ids[17]] == {ids[17]}
    assert groups[ids[18]] == {*ids[:8], ids[18]}
    assert groups[ids[8]] == set(ids[8:16])


def test_minimum_counts_and_exact_retention():
    splits = {"dev": {"count": 400, "components": 40}, "held": {"count": 1000, "components": 80}}
    assert tc._eligible(2000, 1400, splits)
    assert not tc._eligible(2001, 1400, splits)
    splits["held"]["components"] = 79
    assert not tc._eligible(2000, 1400, splits)
