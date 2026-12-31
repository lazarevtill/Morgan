"""Check the underscore boundary. Use --observe only for the negative controls."""

import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing

from morgan_brain.memory.revisions import EventCandidates
from morgan_brain.memory.store.fts import FtsIndex, to_match_query

MARKS = bytes.fromhex("00 01 02 03 04 06 07 08 09 0a 0b 0c 0f 11 1b 23 24 25 26 27 28 2d 2e 30 31")
EDGES = "x_MY xM_Y x_MMY xMM_Y x__MY xM__Y x__MMY xMM__Y _xMY xMY_ _xMY_ x_M_Y"
SPLIT = {"x", "Y", "x Y", "x near Y"}
CAFE = {"Cafe near station", "Cafe in Paris", "Paris"}


def probes():
    yield "plain", "x_Y", ["x_Y"], {"x Y"}
    yield "example", "Cafe\u0301_Paris", ["Cafe", "_Paris"], CAFE
    for n in range(112):
        mark = chr(0x300 + n)
        if n not in MARKS:
            yield "unsupported", f"x{mark}Y", ["x", "Y"], SPLIT
            continue
        for template in [*EDGES.split(), "x_M\u0332Y", "x\u0332M_Y", "xM_\u0332Y"]:
            query = template.replace("M", mark)
            yield "edge", query, re.findall(r"\w+", query), SPLIT
        word = f"x{mark}Y"
        yield "joined", word, [word], {"xY"}
        yield "both", f"x{mark}_Y {word}", ["x", "_Y", word], SPLIT | {"xY"}
        terms = ["id_name", word, "OR", word]
        yield "mixed", f'id_name "{word}" OR {word}*', terms, {"id name", "OR", "xY"}


def run(conn):
    conn.row_factory = sqlite3.Row
    index = FtsIndex(conn)
    for text in sorted(SPLIT | CAFE | {"id name", "id", "name", "xY", "OR"}):
        index.add(text, text, user_id="u", project="p")
    for key, owner, project in [("old", "u", "p"), ("other", "v", "p"), ("away", "u", "q")]:
        index.add(key, "x Y xY id name OR", user_id=owner, project=project)
    eligible = EventCandidates("SELECT memory_id FROM fts_memories WHERE memory_id<>?", ("old",))
    counts, bad_quotes, bad_hits = Counter(), Counter(), Counter()
    for kind, query, words, expected in probes():
        counts[kind] += 1
        if to_match_query(query) != " OR ".join(f'"{w}"' for w in words):
            bad_quotes[kind] += 1
        hits = index.search(query, user_id="u", project="p", top_k=8, candidates=eligible)
        if {"old", "other", "away"}.intersection(hits):
            raise ValueError(f"Ineligible result in {kind} control")
        if set(hits) != expected:
            bad_hits[kind] += 1
    print(json.dumps({"counts": counts, "quote_errors": bad_quotes, "hit_errors": bad_hits}))
    if sys.argv[1:] != ["--observe"] and (bad_quotes or bad_hits):
        raise SystemExit("Keyword boundary checks failed")


if __name__ == "__main__":
    with closing(sqlite3.connect(":memory:")) as db:
        run(db)
