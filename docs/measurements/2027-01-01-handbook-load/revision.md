# Preserve Git diagnostics for nested handbook names

Reviewers should use this amendment with the [original protocol](protocol.md)
at `7e50d5548a3431d68490037e8e6a0a7f314f02d5`. It records the reason
to stop the first candidate and defines a separate run before timing its revision.

## Stop the first candidate

Operators can reproduce the failing order using a pinned repository with
`bad.md` containing 1,201 ASCII letters on one line and `archive.md/index.md`
containing ordinary text. Request `bad.md`, `archive.md` and
`archive.md/missing.md` in that order. The original identifies the overlong line.
The first candidate (`813d3fdecda735d7b221d1baf117015a09863c0e`)
reports an unexpected tree entry. Git can expand a tree when the listing also
asks for a child, even with literal path matching. Both versions refuse the source.

Discard this candidate under the original correctness rule despite its favorable
first development timing. Preserve the receipt. Stop before replication or
confirmation. Its controls cannot substitute for measurements of the revision.

## Test the revision

Implementation and validation engineers should keep parent and child requests
apart. Use single-path listings for a source if a configured directory could
itself name a Markdown file. Keep accepting a valid nested file. Check the
directory-first and overlong-first errors independently and ensure that no
unlisted content is read. The conservative fallback should cost as many Git
calls as the baseline on the affected source.

Repeat both development panels from scratch against the original baseline with
the same [driver][driver] at `8bc7bf730e9ea313efb180fc7566b45e76128aa4`.
In the new receipts arm B denotes the revision. Use the identical cases, seeds,
warmup policy, host, controls, timing budgets and rejection rules. The synthetic
timing paths have no such directory. For these inputs the original call counts
still apply. Open the unused confirmation workload only after both development
runs and integrity checks pass. No performance claim for the fallback.

[driver]: ../../../tests/benchmarks/handbook_load.py
