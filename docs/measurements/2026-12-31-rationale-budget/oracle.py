"""Recheck the development receipt. Pass the JSON path and the pinned data.tar.gz."""

import hashlib
import json
import re
import sqlite3
import sys
import tarfile
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

from examples.scifact_recall import SAFE_EXCLUSION, STOP


def require(ok, check):
    if not ok:
        raise AssertionError(check)


trial = json.loads(Path(sys.argv[1]).read_bytes())
archive = Path(sys.argv[2])
require(
    hashlib.sha256(archive.read_bytes()).hexdigest()
    == "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be",
    "archive hash",
)
with tarfile.open(archive, "r:gz") as tf:
    for member in ("corpus", "claims_dev"):
        with tf.extractfile("data/" + member + ".jsonl") as inp:
            require(
                hashlib.sha256(inp.read()).hexdigest() == trial["jsonl_sha256"][member],
                "input file hash",
            )
    with tf.extractfile("data/claims_dev.jsonl") as inp:
        dev = [json.loads(s) for s in inp]
    corpus = {}
    excluded = []
    with tf.extractfile("data/corpus.jsonl") as inp:
        for line in inp:
            doc = json.loads(line)
            d = str(doc["doc_id"])
            body = doc["abstract"]
            text = doc["title"] + "\n" + "\n".join(body)
            if SAFE_EXCLUSION.search(text):
                excluded.append(d)
            else:
                corpus[d] = (text, body)
require(
    len(corpus) == 4401 and len(dev) == 300 and (excluded == trial["excluded_documents"]),
    "screened corpus",
)
profiles = []
for claim in dev:
    t = " ".join(unicodedata.normalize("NFKC", claim["claim"]).casefold().split())
    profiles.append(
        {("t", t)} | {("d", str(d)) for d in [*claim["cited_doc_ids"], *claim["evidence"]]}
    )
components = {}
for i in range(len(dev)):
    if i not in components:
        active = [i]
        while active:
            v = active.pop()
            if v not in components:
                components[v] = i
                active.extend(
                    k
                    for k, p in enumerate(profiles)
                    if k not in components and not p.isdisjoint(profiles[v])
                )
cohort = []
for i, c in enumerate(dev):
    why = []
    if SAFE_EXCLUSION.search(c["claim"]):
        why.append("screened_text")
    if any(d not in corpus for d in c["evidence"]):
        why.append("screened_document")
    if why:
        require(trial["excluded_claims"][str(c["id"])] == why, "claim exclusion reason")
    else:
        cohort.append((c, components[i]))
ids = [c["id"] for c, _ in cohort if c["evidence"]]
require(
    hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    == "9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde",
    "development selection",
)


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode("utf8")


db = sqlite3.connect(":memory:")
db.execute("PRAGMA temp_store=MEMORY")
db.execute("CREATE VIRTUAL TABLE parent USING fts5(t,tokenize='unicode61 remove_diacritics 2')")
db.execute("CREATE VIRTUAL TABLE fragment USING fts5(t,tokenize='unicode61 remove_diacritics 2')")
ds = list(corpus)
keys = [(d, s) for d, (_, body) in corpus.items() for s in range(len(body))]
db.executemany("INSERT INTO parent VALUES(?)", ((text,) for text, _ in corpus.values()))
db.executemany("INSERT INTO fragment VALUES(?)", ((corpus[d][1][s],) for d, s in keys))
db.commit()
widths = {(d, s): len(compact([d, s, corpus[d][1][s]])) for d, s in keys}


def rank(words, *, fragments=False):
    if not words:
        return []
    match = " OR ".join('"' + w + '"' for w in words)
    if fragments:
        hits = db.execute(
            "SELECT rowid,bm25(fragment) FROM fragment WHERE fragment MATCH ?", (match,)
        )
        lookup = keys
    else:
        hits = db.execute("SELECT rowid,bm25(parent) FROM parent WHERE parent MATCH ?", (match,))
        lookup = ds
    return [key for _, key in sorted((score, lookup[r - 1]) for r, score in hits)]


arms = trial["arm_order"]
manifest = {name: hashlib.sha256() for name in arms}


def check(name, candidates, atom=False):
    chosen = []
    counts = Counter()
    skips = cap = 0
    left = 2047
    for key in candidates:
        if atom:
            d = key
            group = [(d, s) for s in range(len(corpus[d][1]))]
            if not group:
                continue
            cost = sum(widths[x] + 1 for x in group)
        else:
            d = key[0]
            if counts[d] >= 3:
                cap += 1
                continue
            cost = widths[key] + 1
            group = [key]
        if cost > left:
            skips += 1
        else:
            left -= cost
            chosen += group
            counts[d] += len(group)
    result = compact([[d, s, corpus[d][1][s]] for d, s in chosen])
    require(len(result) <= 2048 and len(chosen) == len(set(chosen)), "package limits")
    manifest[name].update(result)
    citations = set(chosen)
    covered = sum(
        any(all((d, i) in citations for i in rationale["sentences"]) for rationale in alts)
        for d, alts in gold.items()
    )
    item = next((k for k, (d, s) in enumerate(chosen, 1) if d in gold), 0)
    doc = next((k for k, d in enumerate(dict.fromkeys(d for d, s in chosen), 1) if d in gold), 0)
    vector = [
        int(bool(gold) and covered == len(gold)),
        covered,
        len({d for d, s in chosen}.intersection(gold)),
        doc,
        item,
        len(chosen),
        len(result),
        skips,
        cap,
    ]
    require(vector == r["arms"][arms.index(name)], "per-claim measurements")


# Descriptive only. Check the cheapest complete set after ranking, without feeding labels back.
def fits(gold, *, cap=False, allowed=None):
    total = 1  # Two brackets, minus the extra comma charged for the first citation.
    for d, options in gold.items():
        groups = [{(d, s) for s in option["sentences"]} for option in options]
        costs = [
            sum(widths[k] + 1 for k in group)
            for group in groups
            if (not cap or len(group) <= 3) and (allowed is None or group <= allowed)
        ]
        if not costs:
            return False
        total += min(costs)
    return total <= 2048


def reason(gold, ranks, ordinals, success):
    if not fits(gold):
        return "bytes"
    if not fits(gold, cap=True):
        return "sentence_cap"
    if not gold.keys() <= ranks.keys():
        return "parent"
    if not fits(gold, cap=True, allowed=ordinals.keys()):
        return "match"
    return "complete" if success else "selection"


diagnosis = {}

for (c, component), r in zip(cohort, trial["rows"], strict=True):
    gold = c["evidence"]
    annotations = [a for options in gold.values() for a in options]
    require(sorted({a["label"] for a in annotations}) == r["labels"], "annotation labels")
    require(
        any(len(a["sentences"]) > 1 for a in annotations) == r["multi_sentence"],
        "multi-sentence flag",
    )
    require(
        all(
            a["sentences"] and all(0 <= i < len(corpus[d][1]) for i in a["sentences"])
            for d, options in gold.items()
            for a in options
        ),
        "sentence identity",
    )
    require(
        (c["id"], component, len(gold)) == (r["id"], r["component"], r["documents"]),
        "claim and cluster",
    )
    distinct = sorted(set(re.findall(r"\w+", c["claim"].lower())) - STOP)
    native = re.findall(r"\w+", c["claim"])
    matches = rank(distinct, fragments=True)
    check("empty", [])
    check("global", matches)
    for parent, words in [("distinct_fts", distinct), ("native_fts", native)]:
        shortlist = rank(words)[:20]
        ranks = {d: k for k, d in enumerate(shortlist, 1)}
        ordinals = {x: k for k, x in enumerate(matches, 1) if x[0] in ranks}

        def score(x):
            a, b = 60 + ranks[x[0]], 60 + ordinals[x]
            return Fraction(a + b, a * b)

        fused = sorted(ordinals, key=score, reverse=True)
        for prefix in ["native_fts", "morgan"] if parent == "native_fts" else ["distinct_fts"]:
            if prefix + "_parent_first" in arms:
                check(
                    prefix + "_parent_first",
                    [key for d in shortlist for key in ordinals if key[0] == d],
                )
            check(prefix + "_matching", ordinals)
            check(prefix + "_fusion", fused)
            check(prefix + "_whole", shortlist, True)
            check(prefix + "_lead", [(d, s) for d in shortlist for s in range(len(corpus[d][1]))])
        if gold:
            arm = "native_fts_fusion" if parent == "native_fts" else "distinct_fts_matching"
            complete = r["arms"][arms.index(arm)][0]
            outcome = reason(gold, ranks, ordinals, complete)
            require(complete == (outcome == "complete"), "diagnosis contradicts returned package")
            diagnosis.setdefault(arm, {})[r["id"]] = outcome
db.close()
require([manifest[a].hexdigest() for a in arms] == trial["package_sha256"], "package manifest")
print(
    "All package manifests and all nine fields match.",
    len(cohort),
    len(arms),
    len(cohort) * len(arms),
    file=sys.stderr,
)
print("Native SQL control also reproduces Morgan outputs on this corpus.", file=sys.stderr)
print(json.dumps(diagnosis, separators=(",", ":")))
