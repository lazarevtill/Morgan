"""Small, hand-labelled controls for the offline Han ranking comparison."""

import pytest

from tests.benchmarks.han_ranking import HandbookIndex, eligible, rank


def _rows(*texts):
    return [{"body": text, "id": str(i), "title": "書名"} for i, text in enumerate(texts)]


def test_exact_eligibility():
    assert eligible(" \u3400\u4dbf\u4e00\u9fff\t")
    for suffix in ("\u33ff", "\u4dc0", "\u4dff", "\ua000", "。", "１", "a", "𠀀"):
        assert not eligible("甲乙" + suffix)
    assert not eligible("甲 乙")
    assert not eligible("乙")


async def test_nonoverlap_distinct_pairs_and_bm25_frequency():
    rows = _rows("乙甲甲", "甲甲甲", "甲甲甲甲")
    (hits,) = await rank(rows, ["  甲甲 "])
    assert hits == {
        "empty": [],
        "A": [],
        "F": [],
        "E": [2, 0, 1],
        "U": [2, 0, 1],
        "P": [0, 1, 2],
        "AP": [0, 1, 2],
        "S": [2, 1, 0],
        "AS": [2, 1, 0],
    }


async def test_pairs_overlap_but_never_bridge_non_han_text():
    rows = _rows("甲乙文", "乙丙文", "甲乙 乙丙", "乙丙")
    q, separated, blank = await rank(rows, ["甲乙丙", "甲，乙", "   "])
    assert q["E"] == []
    assert q["P"] == [2, 0, 1, 3]
    assert not separated["P"] and not separated["S"]
    assert not any(blank.values())


async def test_heading_counts_separately_and_never_forms_a_pair_with_the_body():
    rows = _rows("刊物書名", "刊物書名")
    rows[0]["title"] = "作者"
    rows[1]["title"] = "新書名"
    name, bridge = await rank(rows, ["書名", "名刊"], headings=True)
    assert not name["A"] and name["E"] == name["U"] == [1, 0]
    assert not any(bridge.values())


async def test_headings_and_capped_stable_ties():
    rows = _rows(*(["找書名嗎"] * 10))
    query = ["書名"]
    (body,) = await rank(rows, query)
    (heading,) = await rank(rows, query, headings=True)
    assert not body["A"] and not body["F"]
    for arm in ("E", "U", "P", "AP", "S", "AS"):
        assert body[arm] == list(range(8))
    for arm in heading.keys() - {"empty"}:
        assert heading[arm] == list(range(8))


async def test_lexical_hit_blocks_every_fallback_and_plain_fts_folds_accents():
    rows = _rows("刊物甲乙甲乙", "甲乙", "café")
    hit, accent = await rank(rows, ["甲乙", "cafe"])
    for arm in ("A", "E", "U", "AP", "AS", "F"):
        assert hit[arm] == [1]
    assert hit["P"] == [0, 1]
    assert not accent["A"] and accent["F"] == [2]


async def test_absent_names_and_out_of_scope_literals():
    absent = ["甲乙" + chr(0x5200 + i) for i in range(64)]
    excluded = [f"OPS-{100 + i}" for i in range(16)]
    excluded += [f"k{i}甲乙" for i in range(16)]
    excluded += [f"甲。乙{i}" for i in range(16)]
    excluded += [chr(0x5800 + i) for i in range(16)]
    rows = _rows(*(f"詞{term}詞" for term in excluded))
    results = await rank(rows, absent + excluded)
    assert all(not hit["A"] and not hit["E"] for hit in results)
    assert all(hit["P"] and hit["S"] for hit in results[:64])
    assert all(hit["U"] for hit in results[64:])


async def test_citation_checked_against_input(monkeypatch):
    async def wrong(index, query, limit, *, seconds):
        assert (limit, seconds) == (8, 0)
        payload = index.chunks[0].payload() | {"text": "wrong"}
        return {"mode": "lexical_only", "matches": [payload]}

    monkeypatch.setattr(HandbookIndex, "search", wrong)
    with pytest.raises(ValueError, match="citation"):
        await rank(_rows("甲乙"), ["甲乙"])
