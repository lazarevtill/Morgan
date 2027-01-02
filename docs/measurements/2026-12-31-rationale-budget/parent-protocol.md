# Parent order before sentence rank

This one follow-up lets maintainers test a simpler packing rule. The
[previous result](README.md) showed that 43 misses by the native SQLite fusion
control had a fitting set among matching sentences. That diagnosis motivated this
experiment. The same development data are exploratory. The prior decision stands.

## Ordering and comparisons

Retrieval engineers should reuse the [frozen inputs, limits and scoring](protocol.md)
from runner `622dd81e66d12e81a66302d4515244572359e007`. Both the
[SciFact paper](https://aclanthology.org/2020.emnlp-main.609/) and
[VerT5erini](https://aclanthology.org/2021.louhi-1.11/) separate document retrieval
and sentence selection. Their trained methods do not establish this rule.

For each of the three top-20 parent rankings, sort matching sentences by ascending
parent rank, then original global sentence ordinal and citation. Attempt each item in
this order. Keep the same three fitting sentences per document limit, skip oversize
items and keep scanning. Every serialized package including citation IDs must fit
2,048 UTF-8 bytes. This may recover related sentences in one document and crowd other
sources out. No model, learned weights, extra retrieval or runtime change.

Freeze the original 14 methods as rivals. Require exact reproduction of the development
outcomes and package hashes for all 14 before interpreting the three additions. Keep every
admitted claim. Separate unannotated outputs from labelled results.

## Decision and stopping rule

Reviewers should compare Morgan with parent ordering to the best of **all 14** prior
methods, including both standalone fusion controls. Recompute the strongest rival in
each of 10,000 claim-weighted source-component bootstrap draws with seed 301. Require
at least five percentage points improvement on complete claims, a positive lower 95%
bound and at most two points loss against the best mean source recall. Use exact ratios
at inclusive boundaries. With 95 of 158 on the best prior arm, require at least 103.
Report paired wins and losses, including multi-source and contradictory claims.
Reject any citation, isolation or budget error.

Use the same gates separately against the better of both standalone parent-order arms.
A tie here credits only the rule, subject to confirmation. Stop after a failed policy gate.
Only a pass permits one confirmation on previously untouched training claims, excluding
every connected component that touches any development claim as specified in the original
protocol. Require independent reproduction. No tuning or further use of confirmation for
selection. Retain the same machine and 45-minute, 768 MiB RAM, 250 MiB disk limits.
