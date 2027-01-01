# Carry the roster reader across to handbook reloads

Service reviewers can check whether the configuration read also matters on the
[earlier handbook workload][prior]. This diagnostic reuses exposed development
inputs. It cannot change the [preregistered roster decision](protocol.md) or
reopen the rejected handbook candidate. Keep both confirmation splits separate.

## Reproduction

Benchmark operators can repeat the primary run from clean worktrees. Take the
[earlier driver][driver], verify its SHA-256 and make exactly the substitution
below. Both revisions still build all lexical indexes, so both must satisfy
the original baseline counts. Leave Git, digest and access checks in place.

```bash
set -eu
# Set original to the original LF file. Use a fresh directory outside both trees.
expected=7f2053fac640fbc649bdd5805b1900b49e28a7b0aa217e53d3d97ab278cc0606
printf '%s  %s\n' "$expected" "$original" | sha256sum -c -
sed 's/run(Path(tmp), panel, revision == BASE)/run(Path(tmp), panel, True)/' "$original" > "$out/paired.py"
```

Follow the [original environment][env] on CPU 10 using the modified driver,
three fresh processes on main then three on the roster change, development only.
Compare all work, including tokenization and build counts. Report the peak of each
operation and retain the full output. Any change in access, catalog, provenance,
ranking, source validation or index work stops the comparison.

## Results with both index builds retained

Reviewers can inspect the [three A runs](handbook-dev-a.jsonl), [three B
runs](handbook-dev-b.jsonl) and [diagnostic scores](handbook-dev-score.json).
The modified file has SHA-256
`e54da1c0e2ca29bb4ba491739d3dad31cbc042f6dffe00939353cede3a014d16`.
All six `work` objects matched, including both rebuilds and 2,048 tokenizations
during a grant change. Compare these objects directly, since the original scorer
drops the two counters when comparing different implementations.

| Operation | A median bytes | B median bytes | Median paired saving |
| --- | ---: | ---: | ---: |
| Startup | 16,782,478 | 7,445,004 | 55.64% |
| Grants only | 16,820,189 | 7,451,721 | 55.70% |
| One changed space | 16,787,250 | 7,418,712 | 55.81% |
| New pins, same text | 16,787,226 | 7,418,776 | 55.81% |
| Changed model | 16,787,202 | 7,418,638 | 55.81% |

These are incremental traced allocations for the whole operation on the earlier
development panel. This supplementary comparison used one operator. It supplies
no estimate for deployed workloads or latency.

[prior]: https://github.com/lazarevtill/Morgan/blob/6b47c858b63dee784c13b626f96b57cf099d7bc5/docs/measurements/2027-01-02-handbook-reload/README.md
[driver]: https://github.com/lazarevtill/Morgan/blob/6b47c858b63dee784c13b626f96b57cf099d7bc5/docs/measurements/2027-01-02-handbook-reload/bench.py.txt
[env]: https://github.com/lazarevtill/Morgan/blob/6b47c858b63dee784c13b626f96b57cf099d7bc5/docs/measurements/2027-01-02-handbook-reload/protocol.md
