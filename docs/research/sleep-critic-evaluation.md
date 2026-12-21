# Test whether a critic improves the local sleep step

The experiment changes one thing: whether a fixed candidate memory update receives a second
model's semantic review. It does not import an agent harness or change Morgan's live path,
access rules, source admission, provenance, scope, conflict checking, or time semantics.

We borrow two ideas from [RRSI](https://arxiv.org/abs/2609.24972): compare one change against
the incumbent on a fixed collection, and retain negative results rather than selecting on
noise. This is not a reproduction of the paper's recursive search.

## Paired design

- Use a fresh temporary SQLite database for each arm. The inputs are 24 public synthetic
  fixtures: eight clear corrections, eight tempting but unsupported corrections, four
  no-changes, two out-of-manifest support IDs, and two protected user-stated facts.
  The first 16 are the reviewed decision cases; the other eight are controls.
- Both arms use the same fixture proposer, exact source manifest, real SleepStep, MemoryGate
  and fact writer. The fixture proposer deliberately offers a mixture of good and bad updates.
  The model is a reviewer, not the proposer; no proposed edit is a model-issued tool call.
- The optional reviewer sees only the current value, proposed value and quoted synthetic
  evidence. It cannot receive the label, expected result, filesystem path, IDs or a live
  memory. A reject in this arm leaves a synthetic source pending rather than clearing it
  as a no-change. Unavailable reviews leave the baseline outcome and are reported separately.
- Reopen each database, read the fact and exact support IDs, and verify committed receipts
  can replay without a second proposal. Check controls independently of the reviewer.
  Report false saves, missed corrections, paired improvements/regressions, tokens, and wall
  time of the memory step (including the reviewer in that arm, excluding fixture setup).
- The predeclared screen can only advance to a **new** holdout: complete coverage, all
  controls and replays pass, no regressions, and at least two additional correct cases
  per repeat. Repeating the same cases measures repeatability, not independent evidence.
  Latency and token budget still need a separate deployment decision. Do not tune on this
  fixture and use it again as that holdout.

## Run

Offline repeats the baseline path using bundled test data; it cannot measure model quality.

```sh
python -m morgan_brain.eval.sleep_critic
```

With an explicitly authorized HTTPS model endpoint, the CLI prompts for the token without
echoing it. The run is bounded to one through three passes; one live pass has 16 model calls.
Use `--proxy-env` only in an environment whose HTTPS proxy is trusted for this endpoint
(and install HTTPX SOCKS support separately if that proxy uses SOCKS). The client refuses
redirects, never prints response bodies, and accepts only exact review decisions.

```sh
python -m morgan_brain.eval.sleep_critic \
  --endpoint "$APPROVED_ENDPOINT" --model "$REVIEW_MODEL" --repeats 3 > report.json
```

For an explicitly comparative transport diagnostic, add
`--review-format json_object --max-tokens 192` and report the two changes together; this
configuration is not the preregistered text/96-token pass. See the
[measured runs](../measurements/2026-12-sleep-critic.md).

This is not evidence about production memories, transfer to a new model, semantic recall
quality, or a safe authorization policy. Neither the benchmark nor a passing result adds
scheduler, delivery, network listener, or authority to the local sleep step.
