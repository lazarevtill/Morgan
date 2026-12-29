# Team corrections preserve history; withdrawal is a separate contract

**Status:** tested current behavior, not item-level withdrawal. The tests use
disposable SQLite databases and the existing team HTTP and offline operator
entry points. No model, production data, deployment or policy change is needed.

## What the current service guarantees

An authorized correction names an existing event and adds a new immutable
revision. Ordinary current recall prefers the correction. A historical cutoff
can still select the earlier version; an authorized exact evidence request
can return both, with their respective revision states and original text.
A correction is not a decision to stop disclosing the earlier item.

A verified offline restore of an older, matching space database restores the
content of that snapshot. A revision created after the snapshot is absent from
it. This is intentional recovery behavior, not a promise of independently
retained item visibility policy across restore.

Published structured artifacts are records in their own right. A direct
source's correction does not retroactively delete its already published
derivations or their exact historical references. An exact delivery replay
of the previously published artifact reconciles the same receipt,
rather than publishing new bytes. This does not authorize new publication
against stale evidence. The current portable context revalidation and
structured publication checks are separate contracts: stale or incomplete
lineage can refuse new use without erasing a historical record.

## Regression boundary

The tests
`test_correction_and_restore_preserve_historical_evidence` and
`test_structured_derivations_remain_records_after_source_correction` in
`tests/integration/test_team_operator.py` exercise these distinctions
through a synthetic deployed team, actual ASGI requests, and the existing
offline operator backup/restore path. The restore is quiescent; each
request's service is closed before the operator command. They complement,
rather than replace, the current revision, portability and context
revalidation tests.

The two regression scenarios are extracted from the first stage of
[PR #150](https://github.com/lazarevtill/Morgan/pull/150), commit
`de2008a`, and checked against the current service rather than merging the
unfinished withdrawal experiment.

Run the related tests in an installed development environment:

```sh
python -m pytest -q tests/integration/test_team_operator.py \
  tests/integration/test_team_colleague_handoff.py \
  tests/integration/test_team_context_revalidation.py
```

## What this does not implement

There is no item-level stop-disclosure operation in these tests. They do not
prove withdrawal, erasure, cached/exported-copy revocation, online restore
interlocks, or independent monotonic authority. A future item withdrawal
contract must explicitly address the original and its declared dependent
records, current policy before retrieval/publication, and restore and replay
without relying on the current correction state as authority. Existing
space-wide grants and operator maintenance remain unchanged. Do not use these
tests as a claim of enforced withdrawal.
