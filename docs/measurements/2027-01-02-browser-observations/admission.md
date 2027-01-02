# Can public API observations test stale evidence?

Benchmark engineers can use this screen to decide whether MDN snapshots contain
enough independent changes to test two dated lookups per key. The observations
come from released data. Questions built from their identifiers would be synthetic.
The screen measures neither retrieval quality nor browser implementation dates.

## Sources and budget

Reproducers should pin the following [MDN browser compatibility data][bcd] releases
to measure documented states. The [older terms][license5] and [newer terms][license6]
are CC0 1.0. Preserve the commits and terms when retrieving these public files.

| Release | Published UTC | Commit |
| --- | --- | --- |
| [v5.0.0][rel5] | 2022-05-31 13:21:11 | `8d93d14c547c275e74132925ff7889f6e32e6d73` |
| [v6.0.0][rel6] | 2025-03-25 14:04:52 | `ebfbddeb6b7afb4c0d958dddb61ac5473917c3c7` |

Use only direct JSON files of the [older][tree5] and [newer][tree6] API trees.
Intersect filenames up to 20,000 bytes in both snapshots. Take the first 160 sorted
by SHA-256 of the UTF-8 filename. This selects small files by design. Larger interfaces
and entirely new files are outside the sample. The fetch reads at most 6,400,000 data
bytes plus two licenses and two directory listings capped at 814,000 bytes together.
It retrieves no executable code and checks tree and blob IDs. Each manifest digest
covers the selected filenames in sample order, each followed by a tab, the lowercase
SHA-256 of its raw bytes and LF.

## Case definitions

Reviewers should classify each newer compatibility record for desktop Chrome, Firefox
and Safari exactly once. The [older schema][s5] and [newer schema][s6] allow many
forms of support. Use only a single object whose only field is `version_added`, with a
decimal dotted or integer string, or literal false. Exclude all other values including
unknowns, arrays, mirrors, notes, flags and partial implementations. A version string
changing to another numeric string is a documented change even if both imply support.

- Require a nonempty MDN URL unique within the newer sample. For prior evidence,
  require identical file, full key path and URL unique within the older sample too.
  Exclude ambiguous identities before testing the newer statement, then the prior one.
  Compare accepted values literally for changed and unchanged cases.
- Count an older absence only if the key path is missing from the same nonempty old
  file, the URL occurs nowhere in the older sample and every old key in that file
  still exists with the same nonempty URL. This guards against apparent renames such
  as [abort][abort5] becoming [abort_static][abort6]. An absence calls for abstention
  only on that exact earlier record. It says nothing about browser support.
- Connect files across either snapshot by shared top-level interface names or exact
  nonempty MDN URLs before any case exclusions. Drop components without eligible cases.
  Sort the others by SHA-256 of the sorted UTF-8 filenames joined by LF. Alternate
  components between development and confirmation starting with development.

## Gate before retrieval

Research leads should defer unless **both** panels contain at least 30 components,
ten with prior evidence, ten with changed observations and at least one each with
unchanged observations and earlier absence. These overlapping counts limit any one
family to 3.34% under equal component weighting and require several distinct changes.
They provide no statistical power guarantee. Keep this sample and split fixed.

If admitted, freeze a separate comparison against exact keyed lookup, unrestricted
and date-filtered keyword retrieval and Morgan. Supply only the interface, member and
browser as query keys and each observation date as a separate cutoff. Compare paired
source citations, stale returns, abstention and cost with equal two-row budgets.
A future comparison would test structured observations only.

## Replay

Independent engineers can run [the reader](screen.py.txt) with Python 3.12 in this
directory. The first command downloads public data to fresh local scratch space.
The second runs offline and prints only aggregate counts, identifiers and hashes.

```bash
set -euo pipefail
umask 077
corpus=$(mktemp -d)
python -I -B screen.py.txt fetch "$corpus"
python -I -B screen.py.txt screen "$corpus" > "$corpus/receipt.json"
```

[bcd]: https://github.com/mdn/browser-compat-data
[rel5]: https://github.com/mdn/browser-compat-data/releases/tag/v5.0.0
[rel6]: https://github.com/mdn/browser-compat-data/releases/tag/v6.0.0
[license5]: https://github.com/mdn/browser-compat-data/blob/8d93d14c547c275e74132925ff7889f6e32e6d73/LICENSE
[license6]: https://github.com/mdn/browser-compat-data/blob/ebfbddeb6b7afb4c0d958dddb61ac5473917c3c7/LICENSE
[tree5]: https://api.github.com/repos/mdn/browser-compat-data/git/trees/c621c4ac8a21d5afe69a0d539472b6e006a277e8
[tree6]: https://api.github.com/repos/mdn/browser-compat-data/git/trees/e5fd5beca9bdb1e824a87638775c0be877720dda
[s5]: https://github.com/mdn/browser-compat-data/blob/8d93d14c547c275e74132925ff7889f6e32e6d73/schemas/compat-data-schema.md
[s6]: https://github.com/mdn/browser-compat-data/blob/ebfbddeb6b7afb4c0d958dddb61ac5473917c3c7/schemas/compat-data-schema.md
[abort5]: https://github.com/mdn/browser-compat-data/blob/8d93d14c547c275e74132925ff7889f6e32e6d73/api/AbortSignal.json
[abort6]: https://github.com/mdn/browser-compat-data/blob/ebfbddeb6b7afb4c0d958dddb61ac5473917c3c7/api/AbortSignal.json

## Admission result

Benchmark maintainers can **admit** this structured sample for a separate protocol.
The [frozen rules and reader][rules] preceded this [aggregate receipt](admission.json).
No Morgan query ran. Counts below give observations and, in parentheses, components.
A component can appear in multiple categories. Seven of 160 had no eligible case.

| Panel | Components with prior | Changed | Unchanged | Absent earlier |
| --- | ---: | ---: | ---: | ---: |
| Development | 77 of 77 | 50 (17) | 688 (76) | 15 (4) |
| Confirmation | 76 of 76 | 90 (25) | 658 (76) | 51 (9) |

Of 2,535 newer record-browser pairs, 1,552 survived. Exclusions covered 312 ambiguous
or missing URLs, 333 unmatched identities, 129 uncertain absences, 163 ineligible newer
statements and 46 ineligible older ones. The unchanged majority and sparse absence
groups limit generalization. Exact identifiers could make a simple lookup sufficient.

Both offline runs matched byte for byte on WSL2, Python 3.12.3, logical CPU 9 of a
Ryzen AI Max+ 395. The first took 0.10 seconds and 25,600 KiB peak RSS after fetching
2,185,821 data bytes. Compare the replay using `cmp "$corpus/receipt.json" admission.json`.

The published reader labels the two public Git tree IDs `directory_oid`. This
replaces the original `api_tree` field name that triggered the repository scanner.
Both values match the source trees above. The sample, admission rules, counts and
all other receipt fields are unchanged.

[rules]: https://github.com/lazarevtill/Morgan/commit/554fabbd9df79112ddae7c66c99402d259b2ae34
