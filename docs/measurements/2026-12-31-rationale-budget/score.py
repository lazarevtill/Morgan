"""Recheck the development receipt. Pass the JSON path as the only argument."""

import hashlib
import json
import random
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

if not __debug__:
    raise SystemExit("Run with assertions enabled")
run = json.loads(Path(sys.argv[1]).read_bytes())
assert run["stage"] == "dev"
arms = run["arm_order"]
candidate = arms.index("morgan_fusion")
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
assert len(rows) == 158
print("scores", [(a, sum(r["arms"][i][0] for r in rows)) for i, a in enumerate(arms)])
rec = [sum(F(r["arms"][i][2], r["documents"]) for r in rows) / len(rows) for i in range(len(arms))]
controls = [i for i, a in enumerate(arms) if not a.endswith("_fusion")]
fusion = [i for i, a in enumerate(arms) if a in ("native_fts_fusion", "distinct_fts_fusion")]
byid = [[s[0] for s in r["arms"]] for r in rows]
groups = list(bag.values())


def margins(idx):
    totals = [sum(v) for v in zip(*(byid[i] for i in idx))]
    return [
        F(totals[candidate] - max(totals[k] for k in rival), len(idx))
        for rival in (controls, fusion)
    ]


whole = margins(range(len(rows)))
rng = random.Random(301)
sims = [
    margins([i for _ in groups for i in groups[int(len(groups) * rng.random())]])
    for __ in range(10000)
]
for criterion, set_, delta, dist in zip(
    ["policy", "specific"], [controls, fusion], whole, zip(*sims)
):
    diff = rec[candidate] - max(rec[k] for k in set_)
    x = sorted(dist)
    passed = delta >= F(1, 20) and diff >= F(-1, 50) and x[249] > 0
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
    assert run[criterion] == dict(
        passed=passed,
        complete_delta=float(delta),
        source_recall_delta=float(diff),
        ci95=[float(x[249]), float(x[9749])],
    )
for i, arm in enumerate(arms):
    c = Counter(s[candidate] - s[i] for s in byid)
    assert [c[1], c[0], c[-1]] == run["morgan_fusion_wins_ties_losses"][arm]
print(
    "row hash",
    hashlib.sha256(
        json.dumps(run["rows"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest(),
)
print("morgan recall", rec[candidate], run["policy"], run["specific"])
