"""Offline, synthetic checks for the DRCD split only."""

import json
from hashlib import sha256

import pytest

from tests.benchmarks import han_panels as hp


def article(name, title, body, *prompts):
    return [{"id": name, "title": title, "body": body, "questions": list(prompts)}]


def test_normalized_transitive_links_keep_raw_inputs_and_repeated_prompts():
    span = "甲" * 63 + "乙"
    articles = {
        "d": article("p1", "Ａ １", "body", "1"),
        "c": article("p2", "a1", "body", "Straße?"),
        "b": article("p3", "b", "!" + span, "STRASSE", "STRASSE"),
        "a": article("p4", "a", "prefix " + "甲," * 63 + "乙", "4"),
        "e": article("p5", "e", "甲" * 63 + "丙", "5"),
    }
    panels, manifest = hp._partition(articles)
    assert manifest["shared_keys_across_articles"] == {"titles": 1, "questions": 1, "spans64": 1}
    assert not any(manifest["shared_keys_across_panels"].values())
    assert {r["component"] for r in panels["dev"]} == {"a"}
    assert panels["held"] == [dict(articles["e"][0], component="e")]
    assert manifest["dev"]["titles"] == 4
    assert manifest["dev"]["questions"] == 5
    assert {r["id"]: r for r in panels["dev"]}["p3"] == dict(articles["b"][0], component="a")
    assert json.loads(json.dumps(manifest)) == manifest
    assert "Straße" not in json.dumps(manifest, ensure_ascii=False)


def test_sha_order_and_exact_ties_favor_development():
    articles = {k: article(k, k, k, k) for k in "abcd"}
    panels, manifest = hp._partition(articles)
    assert (panels, manifest) == hp._partition(dict(reversed(articles.items())))
    order = sorted(articles, key=lambda k: sha256(("morgan-drcd-301/" + k).encode()).digest())
    for i, stage in enumerate(("dev", "held")):
        expected = sorted(
            order[i::2], key=lambda k: sha256(("morgan-drcd-order/" + k).encode()).digest()
        )
        assert [r["id"] for r in panels[stage]] == expected


def test_balance_uses_squared_corpus_totals():
    articles = {
        "a": [article(str(i), "a", "body", "1")[0] for i in range(3)],
        "b": [article(str(i), "b", "body", *(["2"] * 20))[0] for i in (3, 4)],
        "c": article("5", "c", "body", "3"),
    }
    panels, _ = hp._partition(articles)
    # Gap after a and b is (0, 1, -37). 1/36 outweighs 37/1936.
    assert {r["component"] for r in panels["held"]} == {"b", "c"}


def test_wrong_stage_and_wrong_hash_stop_before_json(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Choose dev"):
        hp.load(tmp_path, "bad")
    monkeypatch.setattr(hp, "SOURCES", {"stub": (1, "0" * 64, 1)})
    (tmp_path / "stub.json").write_bytes(b"!")
    with pytest.raises(ValueError, match="Wrong DRCD input"):
        hp.load(tmp_path, "dev")
