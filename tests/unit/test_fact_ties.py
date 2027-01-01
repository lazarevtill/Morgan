"""Handwritten edge cases only."""

from tests.benchmarks import fact_ties as t


def question(name, mid, answer, label):
    return {
        "Question-ID": mid + answer,
        "RawQuestion": name + " launch",
        "Parses": [
            {
                "Parse-Id": "one",
                "TopicEntityName": name,
                "TopicEntityMid": mid,
                "InferentialChain": "has_city",
                "Answers": [{"AnswersMid": answer, "AnswersName": [label]}],
            }
        ],
    }


def test_transitive_overlap_before_filter():
    held = question("Team", "a", "x", "red")
    bridge = question("Lab", "a", "y", "green")
    bridge["Parses"] *= 2
    other = question(" LAB ", "b", "z", "blue")
    other["RawQuestion"] = "different question"
    _, rows, c = t.admit([bridge, other], [held])
    assert rows == [] and c["direct_overlap"] == 1 and c["excluded"] == {"overlap": 2}


def test_reject_conflicts_and_deduplicate():
    q = question("Cafe\u0301", "one", "a", "red")
    q["Parses"][0]["Answers"][0]["AnswersName"] += [" ", " blue "]
    facts, rows, c = t.admit(
        [
            q,
            q,
            question("B", "b", "a", "x"),
            question("B", "b", "a", "y"),
            question("C", "c", "x", "z"),
            question("C", "c", "y", "z"),
        ],
        [],
    )
    assert list(facts.values()) == [("Café", "has_city", "blue")]
    assert len(rows) == 2 and c["duplicates"] == 1 and c["groups"] == 1
    assert c["excluded"] == {"overlap": 0, "multiple_identities": 2, "incompatible_renderings": 2}


def test_no_promotion_from_zero_or_over_stable_equal_matches():
    assert t.bounds([2, 0], [2, 0], 1) == (0, 0)
    assert t.bounds([2, 2, 3, 2, 2, 2], [0, 1, 0, 2, 1, 2], 4) == (2, 4)
    assert t.ranking(["a", "b", "c"], [1, 1, 0]) == ["a", "b"]
    assert t.metric(9) == t.metric(0) == (0, 0, 0, 0)


def test_component_bootstrap_reselects_strongest():
    assert t.interval({0: [[1, 0, 0.75]], 1: [[0, 1, 0.75]] * 3}) == [-0.25, 0]


async def test_tiny_gate_and_deferral():
    dev = [question("Atlas", "x", "a", "river"), question("Sky", "y", "b", "cloud")]
    facts, queries, _ = t.admit(dev, [])
    queries[0] = (*queries[0][:2], "unrelated", queries[0][3])
    _, stats = await t.order(facts, queries, 301)
    assert stats["zero_primary"] == 1 and stats["metrics"]["gate"]["hit8"] == 0.5
    assert (await t.screen(dev, []))["decision"] == "defer"
