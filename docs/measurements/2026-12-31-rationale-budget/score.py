"""Recheck the development receipt. Pass the JSON path as the only argument."""

import hashlib
import json
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path


def require(ok, check):
    if not ok:
        raise AssertionError(check)


run = json.loads(Path(sys.argv[1]).read_bytes())
require(run["stage"] == "dev", "expected dev receipt")
arms = run["arm_order"]
parent_first = "morgan_parent_first" in arms
candidate = arms.index("morgan_parent_first" if parent_first else "morgan_fusion")
rows = [r for r in run["rows"] if r["documents"]]
bag = {}
for j, r in enumerate(rows):
    bag.setdefault(r["component"], []).append(j)
print(
    "components",
    len(bag),
    "sizes",
    dict(Counter(map(len, bag.values()))),
    "multi-doc",
    sum(r["documents"] > 1 for r in rows),
    "multi-sent",
    sum(r["multi_sentence"] for r in rows),
)
print(
    "unannotated",
    len(run["rows"]) - len(rows),
    "annotated",
    len(rows),
    "excluded",
    len(run["excluded_claims"]),
)
require(len(rows) == 158, "claim count")
print("scores", [(a, sum(r["arms"][i][0] for r in rows)) for i, a in enumerate(arms)])
rec = [
    sum(Fraction(r["arms"][i][2], r["documents"]) for r in rows) / len(rows)
    for i in range(len(arms))
]
if parent_first:
    controls = range(14)
    rivals = [14, 15]
    require(
        arms[14:]
        == ["native_fts_parent_first", "distinct_fts_parent_first", "morgan_parent_first"],
        "arm order",
    )
    original = [{**row, "arms": row["arms"][:14]} for row in run["rows"]]
    baseline = [arms[:14], run["outcome_columns"], original, run["package_sha256"][:14]]
    fingerprint = hashlib.sha256(
        json.dumps(baseline, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require(
        fingerprint
        == run["m_dev_sha256"]
        == "2387bf94c83d8c2be6805855fc1b767603313c618fca62918a0b7acee557483f",
        "changed control",
    )
else:
    controls = [i for i, a in enumerate(arms) if not a.endswith("_fusion")]
    rivals = [i for i, a in enumerate(arms) if a in ("native_fts_fusion", "distinct_fts_fusion")]
byid = [[s[0] for s in r["arms"]] for r in rows]
groups = list(bag.values())


def margins(idx):
    totals = [sum(v) for v in zip(*(byid[i] for i in idx))]
    return [
        Fraction(totals[candidate] - max(totals[k] for k in rival), len(idx))
        for rival in (controls, rivals)
    ]


whole = margins(range(len(rows)))
rng = random.Random(301)  # noqa: S311 - reproduce the published bootstrap draws exactly
sims = [
    margins([i for _ in groups for i in groups[int(len(groups) * rng.random())]])
    for __ in range(10000)
]
for criterion, set_, delta, dist in zip(
    ["policy", "specific"], [controls, rivals], whole, zip(*sims)
):
    diff = rec[candidate] - max(rec[k] for k in set_)
    x = sorted(dist)
    passed = delta >= Fraction(1, 20) and diff >= Fraction(-1, 50) and x[249] > 0
    print(
        criterion,
        "gain",
        delta,
        "bounds",
        x[249],
        x[9749],
        "recall",
        diff,
        "best recall",
        arms[max(set_, key=rec.__getitem__)],
        passed,
    )
    require(
        run[criterion]
        == dict(
            passed=passed,
            complete_delta=float(delta),
            source_recall_delta=float(diff),
            ci95=[float(x[249]), float(x[9749])],
        ),
        "acceptance decision",
    )
for group, panel in [
    ("annotated", rows),
    ("multi_document", [r for r in rows if r["documents"] > 1]),
    ("multi_sentence", [r for r in rows if r["multi_sentence"]]),
    ("contradict", [r for r in rows if "CONTRADICT" in r["labels"]]),
    ("support", [r for r in rows if "SUPPORT" in r["labels"]]),
]:
    require(run[group]["count"] == len(panel), "panel size")
    for i, arm in enumerate(arms):
        c = Counter(r["arms"][candidate][0] - r["arms"][i][0] for r in panel)
        result = run[group]["arms"][arm]
        require(
            result["complete"] == sum(r["arms"][i][0] for r in panel) / len(panel),
            "complete claims",
        )
        if parent_first:
            require(
                [c[1], c[0], c[-1]] == result["morgan_parent_first_wins_ties_losses"],
                "paired transitions",
            )
        elif group == "annotated":
            require(
                [c[1], c[0], c[-1]] == run["morgan_fusion_wins_ties_losses"][arm],
                "paired transitions",
            )
print(
    "row hash",
    hashlib.sha256(
        json.dumps(run["rows"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest(),
)
print("morgan recall", rec[candidate], run["policy"], run["specific"])
