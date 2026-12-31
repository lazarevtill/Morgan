"""Freeze the MuSiQue title experiment before ranking. Only metadata may be published."""

import hashlib
import io
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from examples.scifact_recall import SAFE_EXCLUSION
from morgan_brain.memory.credentials import CredentialRefused, refuse_credentials

MUSIQUE = "musique_ans_v1.0_dev.jsonl"
SQUAD = "squad-dev.json"
FILES = {
    MUSIQUE: "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
    SQUAD: "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
}
SEED = 7193


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def tokens(text):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def _pinned(root, name):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError("Unexpected input digest")
    return data


def _squad(data):
    articles = json.loads(data)["data"]
    questions = {
        tokens(q["question"])
        for article in articles
        for p in article["paragraphs"]
        for q in p["qas"]
    }
    return questions - {()}, {tokens(a["title"]) for a in articles} - {()}


def _admitted(value):
    if not value or SAFE_EXCLUSION.search(value):
        return False
    try:
        refuse_credentials(value)
    except CredentialRefused:
        return False
    return True


def _screen(record, questions, articles):
    qid, text = record["id"], record["question"]
    parts, pool = record["question_decomposition"], record["paragraphs"]
    hops = len(parts)
    gold = frozenset(p["idx"] for p in pool if p["is_supporting"])
    if (
        not record["answerable"]
        or hops not in (2, 3, 4)
        or not 17 <= len(pool) <= 20
        or {p["idx"] for p in pool} != set(range(len(pool)))
        or len(gold) != hops
        or gold != {d["paragraph_support_idx"] for d in parts}
    ):
        raise ValueError("Unexpected paragraph pool or support labels")

    reasons = []
    question = tokens(text)
    if question in questions:
        reasons.append("squad_query")
    if any(tokens(d["question"]) in questions for d in parts):
        reasons.append("squad_component")
    if any(p["idx"] in gold and tokens(p["title"]) in articles for p in pool):
        reasons.append("squad_title")
    if not _admitted(text):
        reasons.append("query_screen")

    paragraphs, removed = [], []
    for p in pool:
        index, title, body = p["idx"], p["title"], p["paragraph_text"]
        if _admitted(title + "\n" + body):
            paragraphs.append((index, title, body))
        else:
            removed.append(index)
    if gold.intersection(removed):
        reasons.append("required_screen")

    # Do not retain answer or decomposition text. Keep linkage keys outside scoring rows.
    keys = {("part", d["id"]) for d in parts if d["id"] is not None}
    if question:
        keys.add(("question", question))
    distractors = set()
    for index, title, body in paragraphs:
        target = keys if index in gold else distractors
        for kind, value in (("title", title), ("body", body)):
            if normalized := tokens(value):
                target.add((kind, digest(normalized)))
    row = {"id": qid, "question": text, "hops": hops, "gold": gold, "paragraphs": paragraphs}
    return row, keys, distractors, reasons, removed


def _group(keys):
    """Bounded union. A rejected bridge cannot connect later rows via any of its keys."""
    owner, group = {}, {}
    for qid in sorted(keys, key=lambda q: digest([SEED, "row", q])):
        members = {qid}
        for key in keys[qid]:
            if key in owner:
                members.update(group[owner[key]])
                if len(members) > 16:
                    break
        else:
            for member in members:
                group[member] = members
            for key in keys[qid]:
                owner[key] = qid
    return group


def _overlap(required, other):
    if required["dev"] & required["held"]:
        raise ValueError("Overlapping component keys")
    result = {}
    for name, common in (
        ("shared_distractors", other["dev"] & other["held"]),
        ("dev_distractor_held_support", other["dev"] & required["held"]),
        ("held_distractor_dev_support", other["held"] & required["dev"]),
    ):
        counts = Counter(kind for kind, _ in common)
        result[name] = {kind: counts[kind] for kind in ("title", "body")}
    return result


def _hops(rows):
    return dict(Counter(str(r["hops"]) for r in rows))


def _eligible(total, retained, splits):
    return 10 * retained >= 7 * total and all(
        splits[s]["count"] >= minimum and splits[s]["components"] >= minimum // 10
        for s, minimum in (("dev", 400), ("held", 800))
    )


def _partition(records, questions, articles):
    rows, keys, distractors, exclusions, removed = {}, {}, {}, [], []
    sizes = Counter()
    for record in records:
        row, links, other, reasons, dropped = _screen(record, questions, articles)
        qid = row["id"]
        if qid in rows:
            raise ValueError("Repeated question identity")
        rows[qid] = row
        sizes[str(len(record["paragraphs"]))] += 1
        removed.extend({"id": digest([qid, i]), "hops": row["hops"]} for i in dropped)
        if reasons:
            exclusions.append({"id": digest(qid), "hops": row["hops"], "reasons": reasons})
        else:
            keys[qid], distractors[qid] = links, other

    groups = _group(keys)
    cohorts = {"dev": [], "held": []}
    required = {s: set() for s in cohorts}
    other = {s: set() for s in cohorts}
    quarantined = []
    for qid in sorted(keys, key=lambda q: digest([SEED, "row", q])):
        row = rows[qid]
        if qid not in groups:
            quarantined.append({"id": digest(qid), "hops": row["hops"]})
            continue
        members = sorted(groups[qid])
        stage = "held" if int(digest([SEED, "split", members]), 16) % 3 else "dev"
        required[stage].update(keys[qid])
        other[stage].update(distractors[qid])
        cohorts[stage].append(dict(row, component=digest(members)))

    splits = {}
    for stage, cohort in cohorts.items():
        ids = [digest(r["id"]) for r in cohort]
        components = [r["component"] for r in cohort]
        splits[stage] = {
            "count": len(cohort),
            "components": len(set(components)),
            "hops": _hops(cohort),
            "ids": ids,
            "ids_sha256": digest(ids),
            "components_sha256": digest(components),
        }
    retained = len(groups)
    meta = {
        "seed": SEED,
        "total": len(rows),
        "pool_sizes": dict(sizes),
        "hops": _hops(rows.values()),
        "removed": removed,
        "removed_hops": _hops(removed),
        "exclusions": exclusions,
        "excluded_hops": _hops(exclusions),
        "quarantined": quarantined,
        "quarantined_hops": _hops(quarantined),
        "overlap": _overlap(required, other),
        "retained": retained,
        "eligible": _eligible(len(rows), retained, splits),
        "splits": splits,
    }
    return meta, cohorts


def load(path_to_directory):
    """Return public metadata and private scoring rows. Defer unless metadata is eligible."""
    root = Path(path_to_directory)
    questions, articles = _squad(_pinned(root, SQUAD))
    records = map(json.loads, io.BytesIO(_pinned(root, MUSIQUE)))
    meta, cohorts = _partition(records, questions, articles)
    if meta["total"] != 2417 or meta["pool_sizes"].get("20") != 2401:
        raise ValueError("Unexpected question count")
    return dict(meta, sha256=FILES.copy()), cohorts


if __name__ == "__main__":
    metadata, _ = load(sys.argv[1])
    print(encode(metadata).decode())
