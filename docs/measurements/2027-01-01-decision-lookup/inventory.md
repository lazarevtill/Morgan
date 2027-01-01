# Inventory before public scoring

Reviewers can use this record to check which [requested files](public.md)
exist in the pinned source. No public ranking has been run at this point.
[The initial inventory](requested.json) reports three missing files.
The exact 60-file test is incomplete.

GitHub returned 404 for `0184.md`, `0185.md` and `0190.md`. The
[complete Git tree][tree] has 70 four-digit Markdown filenames in
`aip/general/`. Those three are absent. The other 57 requested files
matched their Git blob IDs and SHA-256 digests. They contain 362,228 raw
bytes and yield 657 sections. All declared IDs match. None exceeded the
handbook limits. There are 46 targets mentioned in another file.

## Additional test on the available files

Benchmark authors should preserve all 57 available inputs in numeric order.
Use no replacement files. Keep the missing IDs in the request list and
report count and reason. If any other input is absent or invalid, stop.
Keep the same revision, transformation, two file orders, comparator,
controls, thresholds and resource limits from [the public plan](public.md).
Score ownership only where a declaration exists. Report this as a
57-document transfer check, including the 11 unreferenced targets.
The incomplete 60-file exercise cannot count as a pass.

[tree]: https://api.github.com/repos/aip-dev/google.aip.dev/git/trees/dd07c58c295a41c22ac63acef9545298f8d56768?recursive=1
