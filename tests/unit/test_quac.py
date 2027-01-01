"""Synthetic controls for the section-level screen."""

from tests.benchmarks.quac import decision, observation, supports


def test_complete_spans_can_require_two_adjacent_windows():
    bounds = [(0, 8), (8, 16), (16, 22)]

    def score(ids, a, b):
        return observation((ids, 1, 1, 1), False, supports([(a, b)], bounds), [1, 1, 1], 1)

    assert score([0], 0, 8).hit1
    assert not score([0], 0, 9).hit1
    assert score([1, 0], 7, 9).hit2
    assert not score([2, 0], 7, 18).hit2
    assert not observation(([], 0, 0, 0), False, [], [], 1).hit2


def test_compare_to_the_strongest_control_without_rounding():
    def cell(hits, abstentions):
        return {
            "positives": 100,
            "negatives": 100,
            "hits2": hits,
            "correct_abstentions": abstentions,
        }

    m = {"none": cell(80, 0), "idf": cell(78, 14)}
    s = {"none": cell(80, 0), "turn": cell(79, 3), "idf": cell(79, 15)}
    inputs = {"context/morgan": m, "context/sqlite": s}
    result = decision(inputs)
    assert result["proceed"] and result["simple_rival"] == "sqlite/turn"
    assert result["utility_gain"] == 0.05 and result["versus_sqlite_idf"] == -0.01
    s["turn"] = cell(80, 3)
    assert not decision(inputs)["proceed"]
    s["none"] = cell(81, 0)
    assert not decision(inputs)["gates"]["positive_retention"]
