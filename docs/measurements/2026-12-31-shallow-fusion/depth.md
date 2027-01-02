# Does fusing 64 results per source justify the extra work?

Retrieval maintainers can use this test to decide whether to prototype deeper
native recall. In the [constant study](README.md), an exploratory change from
depth 16 to 64 at k=60 raised nDCG@8 by .02374. That comparison used Russian.
Exclude it from both decisions here and keep the rejection of k=10. An ID
seen in only one short list can gain a second vote, or a newly discovered ID
can displace a previously returned result.

## Fresh test

Benchmark engineers should reuse the [original protocol](protocol.md) for
file parsing, admission, eight slots, binary relevance, grouping, scoring,
bootstrapping, tie checks and hardware. Keep k=60 throughout.
Use only Indonesian dev for development. The topic files were inspected for
character counts. No fusion results from these rankings informed this plan.
After **two** successful independent development runs, test Finnish and
Japanese once as a single, equally weighted confirmation panel. The previous
candidate failed before these panels opened. No further language or depth
substitution. Use no additional development runs to tune the controls.

Use the same two Apache-2.0 releases. For Indonesian replace ru with id in
the [source paths](README.md), with the unmodified hashes below. Finnish and
Japanese use [the earlier pins](inputs.json). Do not invoke remote loaders.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| topics.tsv | 42043 | `c5d9d5de2913beeb003ee0ef63e4537c2f632940ed077bfb2e9e8a3b5943096d` |
| bm25.gz | 9642081 | `c7604b9f24f2d01dc576a6705482d9001cd4dee2a27944099f8054f3ad0600f5` |
| mdpr.gz | 10865465 | `bd8d35dbcc4c07974b654fa62e22f5aee7d1ce556765313b2964a3cd6c4313aa` |
| hybrid.gz | 11320626 | `95236af34f6601d5a6f26d51100569074af94e81dc08ada9c7c2a602b53ba452` |
| labels.tsv | 176946 | `6270863499b1be946be0883e8815b52ffb21e56181e9dc67596eaeb61494a61c` |

## Comparisons

Reviewers should keep Morgan's dense-first RRF with 16 inputs per channel
as the incumbent. Test 64 per channel against all the following controls.

- BM25, mDPR, dense-first alternating, RRF at depths 16 and 32, and the
  same equal-weight min–max score sum at depths 16, 32 and 64, normalized
  separately within each prefix. These are the matched competitors.
- Empty context and the published hybrid as references. The
  [Pyserini recipe][recipe] uses interpolation to depth 1,000.
- Restrict the full depth-64 fused order to IDs in the depth-16 union
  **after** fusion but before taking eight. Preserve all original ranks.
  This separates second votes from new candidates. Report promoted
  positives, displaced positives, unjudged promotions, entrants outside
  the short union and short-union IDs gaining a second vote. Count ID and
  topic pairs, comparing top-eight membership at depths 16 and 64. Report
  second votes across the short union as well as among the new top eight.
- Report positive coverage ceilings, actual input lengths and unique union
  sizes at all three depths. Check reversed channel order and condensed
  nDCG at depths 16 and 64, and the subset with both eights fully judged.

## Decision

The benchmark owner should require +.020 mean nDCG@8 against the strongest
matched comparator on both development and confirmation, recomputing the
strongest in each component bootstrap draw. The paired 95% lower bound must
be positive. Require positive margins by language and losses of at most
.010 in Hit@8 and Recall@8 against the incumbent, with no reversal under
keyword-first or condensed scoring compared to that same control at 16.

The fourfold increase in input positions should earn at least the same margin
as the earlier proposal. Report all failures. Passing justifies testing
native costs, relevance, abstentions and revision checks before a product
decision. Pooling bias remains and no labels are added. Keep 300 seconds
and 512 MiB per process per language. Allow 33 MB for new development files
and 72 MB only if confirmation opens. No inference, private data or changes
to memory access.

[recipe]: https://castorini.github.io/pyserini/2cr/miracl.html
