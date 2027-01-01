"""Small known-answer controls for title and paragraph evidence scoring."""

import pytest

from tests.benchmarks import han_lookup as lookup
from tests.benchmarks.han_ranking import rank


def test_one_name_can_have_multiple_passages():
    found = lookup.metrics([0, 1, 2], {1, 2, 3})
    assert found["hit8"] == 1 and found["hit1"] == found["all8"] == 0
    assert found["mrr8"] == 0.5 and found["recall8"] == 2 / 3
    assert found["ndcg8"] == pytest.approx(sum(lookup.WEIGHTS[1:3]) / sum(lookup.WEIGHTS[:3]))
    with pytest.raises(ValueError):
        lookup.metrics([1, 1], {1})


def test_cluster_resampling_retains_a_stronger_competitor():
    labels = [("query", {0}, "article"), ("query", {1}, "article")]
    arms = {key: [] for key in lookup.ARMS} | {"E": [0], "U": [0, 1]}
    result = lookup.score(labels, [arms, arms], primary=True)
    assert result["components"] == 1
    assert result["wins"] == 1
    assert result["ci95"]["hit8_A"] == [0.5, 0.5]
    assert result["ci95"]["hit8_best"] == [-0.5, -0.5]
    assert result["ci95"]["mrr8_best"] == [-0.25, -0.25]
    assert not lookup.gates(result, result)["title_parity"]


async def test_source_ids_survive_a_tie_and_repeated_question():
    rows = [
        {
            "id": i,
            "title": t,
            "body": "文中出現甲乙一詞",
            "component": "a",
            "questions": ["同一問題"],
        }
        for i, t in (("dev/z", "甲乙"), ("test/a", "另一名"))
    ]
    for ordered in (rows, rows[::-1]):
        names, questions, union = lookup.tasks(ordered)
        title = next(c for c in names if c[0] == "甲乙")
        (result,) = await rank(ordered, ["甲乙"])
        assert [ordered[j]["id"] for j in result["E"]] == [r["id"] for r in ordered]
        assert {ordered[j]["id"] for j in title[1]} == {"dev/z"}
        assert lookup.metrics(result["E"], title[1])["mrr8"] == (1 if ordered == rows else 0.5)
        assert [q[1] for q in questions] == [{0}, {1}]
        assert [q[1] for q in union] == [{0, 1}, {0, 1}]


async def test_identifier_and_mixed_queries_preserve_keyword_results():
    rows = [
        {"body": "OPS-1420", "title": ""},
        {"body": "OPS-142", "title": ""},
        {"body": "設定甲乙值", "title": ""},
    ]
    (partial,) = await rank(rows[:1], ["OPS-142"])
    assert partial["E"] == partial["A"]
    for result in await rank(rows, ["OPS-142", "OPS-142 甲乙"]):
        assert result["A"][0] == 1 and result["A"] == result["E"]


async def test_explicit_name_as_markdown_heading_keeps_the_original_citation():
    from morgan_brain.team_handbook import HandbookIndex, HandbookSource, _chunks
    from tests.benchmarks.han_ranking import _Offline

    source = HandbookSource(name="guide", checkout=".", commit="a" * 40, files=["Guide.md"])
    body = "軟體發布流程說明"
    for title, expected in (("", False), ("# 發布流程\n", True)):
        chunks = tuple(_chunks(source, "Guide.md", title + body))
        reply = await HandbookIndex(chunks, _Offline()).search("發布流程", 8, seconds=0)
        assert reply["matches"] == ([chunks[0].payload()] if expected else [])
