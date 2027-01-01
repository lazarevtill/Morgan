from contextlib import closing

import pytest

from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import FtsIndex, to_match_query


def _idx(tmp_path):
    return FtsIndex(open_db(str(tmp_path / "m.db")))


def test_finds_english_term(tmp_path):
    idx = _idx(tmp_path)
    idx.add("a", "the harbor mirror was misconfigured", user_id="u")
    assert idx.search("harbor", user_id="u", top_k=5) == ["a"]


def test_finds_cyrillic_term(tmp_path):
    """The old [a-z0-9]+ tokenizer dropped Cyrillic entirely."""
    idx = _idx(tmp_path)
    idx.add("a", "Ромашка положила образец на полку", user_id="u")
    assert idx.search("образец", user_id="u", top_k=5) == ["a"]


def test_is_user_scoped(tmp_path):
    idx = _idx(tmp_path)
    idx.add("a", "harbor", user_id="u1")
    idx.add("b", "harbor", user_id="u2")
    assert idx.search("harbor", user_id="u1", top_k=5) == ["a"]


def test_rank_ties_at_limit_follow_rowid_within_scope():
    with closing(open_db(":memory:")) as conn:
        idx = FtsIndex(conn)
        idx.add("z", "harbor", user_id="u")
        idx.add("foreign", "harbor", user_id="other")
        idx.add("elsewhere", "harbor", user_id="u", project="other")
        idx.add("b", "harbor", user_id="u")
        idx.add("a", "harbor harbor", user_id="u")
        assert idx.search("harbor", user_id="u", top_k=2) == ["a", "z"]

        # A zero weight on content makes every match tie.
        conn.execute("INSERT INTO fts_memories(fts_memories, rank) VALUES('rank', 'bm25(0,0,0,0)')")
        assert idx.search("harbor", user_id="u", top_k=2) == ["z", "b"]


def test_survives_reopen(tmp_path):
    path = str(tmp_path / "m.db")
    FtsIndex(open_db(path)).add("a", "harbor mirror", user_id="u")
    assert FtsIndex(open_db(path)).search("harbor", user_id="u", top_k=5) == ["a"]


def test_delete_removes_the_row(tmp_path):
    idx = _idx(tmp_path)
    idx.add("a", "harbor", user_id="u")
    idx.delete(["a"])
    assert idx.search("harbor", user_id="u", top_k=5) == []


def test_raw_punctuation_does_not_raise():
    """Raw user text is not a valid MATCH expression; it must be tokenised and quoted."""
    assert to_match_query('what about ACME-14802 "quoted" AND?') != ""


def test_query_with_no_indexable_tokens_is_empty(tmp_path):
    idx = _idx(tmp_path)
    idx.add("a", "harbor", user_id="u")
    assert idx.search("!!! ???", user_id="u", top_k=5) == []


def test_long_natural_query_preserves_terms_and_project_scope(tmp_path):
    idx = _idx(tmp_path)
    idx.add(
        "a", "The release handbook names the violet lantern procedure.", user_id="u", project="a"
    )
    idx.add(
        "b",
        "Please refer to the relevant material in the release handbook.",
        user_id="u",
        project="a",
    )
    idx.add("other", "violet lantern procedure", user_id="u", project="b")
    query = (
        "Please review the relevant material in the release handbook and provide a clear summary "
        "of the evidence, the relevant details, and what is known. "
        'What is the "violet lantern" procedure?'
    )
    hits = idx.search(query, user_id="u", project="a", top_k=5)
    assert "a" in hits
    assert "other" not in hits


def test_decomposed_accent_finds_the_whole_word_without_matching_fragments(tmp_path):
    idx = _idx(tmp_path)
    idx.add("city", "München", user_id="u")
    idx.add("prefix", "Mu", user_id="u")
    idx.add("suffix", "nchen", user_id="u")
    idx.add("other", "Mu\u0308nchen", user_id="u", project="other")
    assert idx.search("Mu\u0308nchen", user_id="u", top_k=5) == ["city"]


@pytest.mark.parametrize("query", ["Cafe\u0301_Paris", "Cafe_\u0301Paris"])
def test_accent_beside_underscore_keeps_both_alternatives(tmp_path, query):
    idx = _idx(tmp_path)
    idx.add("cafe", "Cafe near station", user_id="u")
    idx.add("both", "Cafe in Paris", user_id="u")
    idx.add("paris", "Paris", user_id="u")
    assert set(idx.search(query, user_id="u", top_k=5)) == {"cafe", "both", "paris"}


def test_underscore_compatibility_applies_only_to_its_own_term():
    assert to_match_query("Cafe_Paris") == '"Cafe_Paris"'
    assert to_match_query("Cafe\u0301_Paris Mu\u0308nchen run_id") == (
        '"Cafe" OR "_Paris" OR "Mu\u0308nchen" OR "run_id"'
    )


def test_only_supported_marks_continue_words_and_never_start_them():
    assert to_match_query("\u0308 \u0323") == ""
    assert to_match_query("\u0308a\u0323\u0302b\u0305c") == '"a\u0323\u0302b" OR "c"'


def test_compiler_keeps_hangul_spelling_quoted_operators_and_repetition():
    assert to_match_query('가, "OR" \u1100\u1161 가') == '"가" OR "OR" OR "\u1100\u1161" OR "가"'


def test_unicode61_recalls_accented_and_non_latin_terms(tmp_path):
    idx = _idx(tmp_path)
    idx.add("accent", "Le café est ouvert.", user_id="u")
    idx.add("greek", "Το βιβλίο βρίσκεται στο ράφι.", user_id="u")
    idx.add("cyrillic", "Папка содержит документ.", user_id="u")
    assert idx.search("cafe", user_id="u", top_k=5) == ["accent"]
    assert idx.search("βιβλίο", user_id="u", top_k=5) == ["greek"]
    assert idx.search("документ", user_id="u", top_k=5) == ["cyrillic"]
