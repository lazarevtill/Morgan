# Does reading file metadata in groups make a pinned handbook cheaper to load?

Team operators can use this protocol to evaluate startup and reload separately.
It measures neither steady-state recall nor model inference. The earlier
[postings study](../2026-12-31-handbook-postings/README.md) recorded startup cost
and rejected a larger retained index. Here the index must remain identical.

## Candidate and simpler control

Reviewers should compare A, Morgan at `9226100f5596468749b3f58f12690eca59c704ae`, with
B, the same service using one [Git tree listing][tree] per group of up to 32
configured paths in the same source and commit. Main issues one listing per path.
Retain the same identity checks and one [blob read][blob] for each file.
Avoid whole-tree traversal, caches, parallel jobs or another blob protocol.

Tree order can differ from configuration order. The candidate must map by exact
filename and recover the original sequence. Keep [literal path matching][literal],
long format, NUL termination and the existing environment. Check each path before
passing it to Git. Keep the five-second timeout per command. A slow metadata command
will now spend that budget on up to 32 paths, at most 7,712 path argument bytes.

For N files across S sources, count actual Git invocations outside timing.
Expect 2S + 2N on A and 2S + N + the sum over sources of ceil(files / 32)
on B. The maximum service configuration uses 256 files. With one such source,
32-path groups remove 248 calls, while a single group would remove 255.
The last seven calls do not justify a larger argument list or shared timeout.
The 16-source control below removes no processes.

## Synthetic workload

Benchmark engineers should build private, local Git repositories using deterministic
fixture identities and dates, nested paths, shuffled lists, multilingual text,
unlisted decoys, a regular executable and identical blobs at different paths.
Every listed file has 16 sections. Pin two commits with different section text
and leave the working checkout at a different revision. Record the corpus and
ordered output hashes. Use synthetic grants and an offline provider stub.
Exercise permissions in separate tests. Start no network listener or model.

| Stage | Seed | Primary load | Guards at each stage |
| --- | ---: | --- | --- |
| Development | 17247 | 64 files in one source | One file and 16 one-file sources |
| Confirmation | 31469 | 256 files in three sources of 128, 65 and 63, across two spaces | Same shapes, fresh content |

One fresh worker per arm and paired round loads the primary and both guards
separately. Each uses a previously initialized deployment. Time
`TeamMemory.from_file` plus `build_team_app`, then separately time
`await app.state.reload(path, env)` for an unchanged and a changed pin.
When the changed reload comes first, the second reload retains that new pin.
Alternate AB/BA over 24 paired rounds, reversing reload order every two rounds.
Use a monotonic nanosecond clock. Exclude data preparation, checks and interpreter
startup. Record every timing, peak resident memory and exact source versions.
Run on CPU 4 then independently on CPU 9 on the same Linux host, one timing
process at a time, with warm filesystem caches. Each CPU gets up to ten minutes
per stage, 512 MiB RAM, 100 MiB scratch, zero downloads and zero inference cost.

## Release and rejection rules

Maintainers should proceed to confirmation only if both development runs pass.
For each primary operation and CPU independently require ≥20% median paired
time saving, ≥19 wins in 24 and a strictly positive paired 95% lower bound.
This requires a substantial fraction of the savings suggested by launch counts
to survive full application construction and the costs of indexing.
Bootstrap whole round pairs 10,000 times with Python random seed 301, resampling
the median of one minus each B/A duration ratio. Use sorted ranks 250 and 9,750.

For all nine cells, reject over 10% growth in median or nearest-rank p95 time.
For the two controls, allow an absolute noise floor of 1 ms for medians and
3 ms for p95 if larger than the percentage, to account for scheduling of small
numbers of subprocesses. Report both absolute and relative differences.
Reject increases over either 10% or 8 MiB in maximum worker RSS.

Any changed ordered chunks, citation, decision, authorized results, blob read
sequence, persistence or isolation fails the experiment. Exercise reload failure,
revocation, nested names, shuffled paths, duplicate content, limits, missing
entries around group boundaries, invalid paths, invalid content and incomplete
or unexpected tree output. Multiple invalid files must never produce a partial
snapshot. Verify refusal precedence for competing failures. No grants, model
policy, storage, application deployment or configuration may change.

[tree]: https://git-scm.com/docs/git-ls-tree
[blob]: https://git-scm.com/docs/git-cat-file
[literal]: https://git-scm.com/docs/git#Documentation/git.txt---literal-pathspecs
