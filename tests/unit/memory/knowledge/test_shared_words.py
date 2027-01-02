"""Compare fact ranking against the original sorted-pair rule."""

from itertools import product

from morgan_brain.memory.knowledge.extract import content_words, shared_words, word_scorer


def _matches(term, word):
    shorter, longer = sorted((term, word), key=len)
    return term == word or (len(shorter) >= 4 and longer.startswith(shorter))


def test_shared_words_counts_each_query_term_once():
    phrases = (
        "",
        "the and is",
        "cat 猫熊虎",
        "cats 猫熊虎豹",
        "work work worker",
        "workers worked working",
        "workshop workplace",
        "Берлин Straße café 𐐨abc",
        "БЕРЛИНЕ Straßen cafés 𐐨abcde",
    )
    for query, text in product(phrases, repeat=2):
        terms = content_words(query)
        mentioned = content_words(text)
        expected = sum(any(_matches(term, word) for word in mentioned) for term in terms)
        assert shared_words(terms, text) == expected, (query, text)


def test_scorer_keeps_query_terms_but_starts_each_fact_unmatched():
    terms = {"user", "username", "cat"}
    score = word_scorer(terms)
    terms.intersection_update({"user"})
    assert score("users usergroup userland cats") == 1
    assert score("username") == 2
    assert score("cat usernames") == 3
    assert score("cats") == 0
    assert score("cat") == 1
