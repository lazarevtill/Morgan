# Strict completions and typed handoffs

Reviewers can use these [two independent tests](protocol.md) to decide when Morgan can trust
a structured response. Advance the [strict adapter proposal][pr] for review. Reject all three
artifact readers on preview CPU, leaving the second artifact panel unopened. The measurements
cover synthetic contracts. The frequency of these inputs in real traffic is unknown.

## Which strict answers were stored?

Provider maintainers can compare the [Chat API fields][chat] with the strict reader's behavior.
Every message had a stop finish and valid answer text. Main stored eight messages with a
refusal and eight with a legacy function call in **each** panel. It rejected all eight modern
tool calls. A legacy-only check would score 40/48, calculated from main's failures.

| Panel | Main A | Adapter F | Invalid turns stored, A → F | Valid turns stored, both |
| --- | ---: | ---: | ---: | ---: |
| Development | [32/48](completion-main-dev.json) | [48/48](completion-fix-dev.json) | 16 → 0 | 24 |
| Confirmation | [32/48](completion-main-confirmation.json) | [48/48](completion-fix-confirmation.json) | 16 → 0 | 24 |

F raised `StrictBackendUnavailable` for all 24 unsupported messages per panel. Each rejection
left SQLite bytes and the change count intact. The [driver](completion.py.txt) checked evidence,
history, citations, usage and abstention for supported turns. Per revision and panel, HTTPX
handled 288 mock requests including 48 generations. Ordered request hashes and supported
completion hashes matched across revisions. No model ran. Usage counts came from the fixture.

An independent Windows run reproduced the Linux response receipts. Local checks passed 272
tests on F and 276 with the additional proposals [#192][p192], [#208][p208] and [#226][p226].
The last covers duplicate fields inside the answer text. F checks the enclosing message.
To repeat the selection in a clean checkout with `PYTHONPATH=$PWD`, run
`pytest -q tests/unit/providers tests/unit/app tests/unit/surfaces/test_strict_surface.py`
with `tests/integration -k 'strict or counted or native_context or template or chat'`
appended. The combined tree was `a80c5f999c07c52b92e018d4623269e53f6130ee`.

## Can a handoff prove its sources?

Team SDK maintainers can use [RFC 8259 section 4][rfc] to interpret the
[development data](artifact-inputs.json). Two object names can decode to the same string,
even when their spellings differ. A digest preserves that ambiguity. Requiring exactly the
canonical encoder's bytes would also discard all eight valid alternate representations.

| Reader | Development | Compatibility | Ambiguous publication and replay |
| --- | ---: | ---: | --- |
| A, main | [9/41](A-dev.json) | [69/73](A-compatibility.json) | [201](A-service.json) |
| B, second parse | [41/41](B-dev.json) | [73/73](B-compatibility.json) | [400](B-service.json) |
| C, [single parse](single-pass.md) | [41/41](C-dev.json) | [73/73](C-compatibility.json) | [400](C-service.json) |
| D, [reuse within a read](reuse.md) | [41/41](D-dev.json) | [73/73](D-compatibility.json) | [400](D-service.json) |

B through D refused 16 ambiguous roots. The other 16 cases named active parents with unreadable
lineage. Direct IDs stayed current, inspection marked the lineage incomplete and noncurrent,
and no edges were inferred past the invalid parent. Full exports, full bundle verification and
derived previews failed for ambiguous cases. All 41 standalone previews still verified their
own bytes. Revoking access cannot recall delivered copies. The compatibility controls preserved
19 valid models. C and D reported invalid inputs as `ValueError`, including cases that previously
raised its Pydantic subclass `ValidationError`.

The [service test](service.py.txt) seeded a historical entry on A. B through D refused new
ambiguous publications with or without the explicit flag. They also refused exact replay of
the historical entry before and after source correction and restart. An authorized reader
could still retrieve its original text, digest and attribution. Valid replay returned 201.
A new entry citing the inactive source returned 409. Write-only and other-space actors got
403, as did replay and evidence after read access was removed. Checks covered the requested
IDs, including five absent IDs on each candidate. They cannot establish whole-file equality.

## Why reject all three readers?

Performance reviewers can recompute the [cost gate](protocol.md#cost-limits-and-controls)
from each paired receipt. The table shows median paired CPU changes at 32 records. The
driver compared each candidate against A in its own run. The second operator used CPU 9
on the same Ryzen AI MAX+ 395 host.

| Reader and workload | CPU 4 mean | CPU 4 p95 | CPU 9 mean | CPU 9 p95 |
| --- | ---: | ---: | ---: | ---: |
| B | [+32.50%](B-4.json) | +24.39% | [+25.99%](B-9.json) | +23.17% |
| C | [+13.52%](C-4.json) | +12.51% | [+12.60%](C-9.json) | +10.84% |
| D | [+3.52%](D-4.json) | +13.66% | [+0.31%](D-9.json) | −8.14% |
| D, equal strings allocated separately | [+6.74%](D-distinct-4.json) | +7.89% | [+0.58%](D-distinct-9.json) | −8.65% |

After eight warmups, each process measured 64 calls per size (1, 5, 17 or 32 records).
Eight alternating process pairs yielded 512 samples per side and size on each CPU. Any
median paired mean or p95 increase above both 10% and 100 µs vetoed a candidate. B and C
exceeded both limits on both CPUs. D failed one of 32 checks, the original 32-record p95
on CPU 4 (+340 µs). Its 95% interval from 10,000 paired resamples spanned −4.30% to +25.14%.
The gate used the point estimate. The data leave the direction of that effect uncertain.
The driver measures local SDK work and excludes network and service latency.

## What changed after restart?

Lifecycle reviewers can trace one unresolved C failure in the
[restart comparison][restart]. The writer's evidence differed from the original rows once.
Fresh A/C/C/A reruns passed. An independent [observer](observed.json) saw unchanged fields
on 40 three-row reads in eight processes and detected no backward clock step during sampling.

The [documentation replay](observer-replay.json) ran the same eight processes again.
In the sixth process (C), the clock moved backward by 2.481 seconds after four reads.
The fifth read failed the same comparison at line 135. The latest effective time was
then in the future. The number of active rows fell from three to zero. Only
`revision_state`, `eligible_leaf_ids` and `eligible_leaf_count` differed. All seven other
processes passed. The observer records failures in JSON, so inspect the `failure` fields
even if the process exits successfully.

On A, C and D, [nine observations at fixed cutoffs](at-time.json) matched across each restart.
Moving the cutoff changed only revision state, eligible leaf IDs and their count. The revoked
reader got 401. These controls establish how observation time affects the result. The cause
of the initial mismatch remains unknown because that run had no clock trace. The fresh
replay also matched the five manifests, all 16 functional receipts, the fixed-cutoff
outputs and all eight saved scores.

## Reproduce the checks on Linux

Independent operators can run the following Bash blocks in order to compare the archived
proposals with main. Use LF checkouts, a [development environment](../../../CONTRIBUTING.md)
and an absolute `CHECKOUTS` directory containing five clean Git checkouts named below.
Run from the repository root with this study present. The runs used Ubuntu under WSL,
CPython 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9 and Pydantic 2.14.4 with core 2.50.5.
The independent strict run used Windows, CPython 3.12.10 and SQLite 3.49.1.

```bash
set -euo pipefail
d="$PWD/docs/measurements/2027-01-01-structured-records"
roots=${CHECKOUTS:?Set CHECKOUTS to the directory containing A F B C D}
work=$(mktemp -d)
declare -A rev=(
  [A]=d046439ec52519357627ae08ec51989b933b0056
  [F]=93ed8b232620095979882173711e900c4c1c019e
  [B]=564e998991720df5c0630394913472600c1cc8fd
  [C]=f8b210cd5ca44340ebca2d423a1f2296946f5664
  [D]=742706bb6e3a1a85724e97a72d83dee8f9a9de18
)
for k in A F B C D; do
  test "$(git -C "$roots/$k" rev-parse HEAD)" = "${rev[$k]}"
  test -z "$(git -C "$roots/$k" status --porcelain)"
done
study() (
  cd -P "$roots/$1"
  shift
  env -i PATH="$PATH" HOME="$work" TMPDIR="$work" XDG_CONFIG_HOME="$work" \
    MORGAN_DATA_DIR="$work/data" PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -P "$@"
)
```

Fetch the exact revisions from the project if needed. B, C and D are archived under
`lab/artifact-two-pass-564e9989`, `lab/artifact-one-pass-f8b210cd` and
`lab/artifact-resolution-742706bb`. Compare each manifest with its `*-inputs.json` before
scoring. The service fixture runs in process. Restart checks use disposable loopback servers.

```bash
for driver in completion artifact compatibility preview_cost; do
  study A "$d/$driver.py.txt" --manifest
done
for split in dev confirmation; do
  for k in A F; do study "$k" "$d/completion.py.txt" "$split"; done
done
for k in A B C D; do
  study "$k" "$d/artifact.py.txt" dev
  study "$k" "$d/compatibility.py.txt"
  study "$k" "$d/service.py.txt" "$roots/A"
done
for k in A C D; do study "$k" "$d/at-time.py.txt" "${rev[$k]}"; done
for k in A C C A A C C A; do study "$k" "$d/observer.py.txt" "${rev[$k]}"; done
```

Generate the second timing driver once in scratch. Rescore all eight saved receipts from A.
Inside each receipt `B` means the compared revision, identified by `raw.heads.B`.

```bash
(cd "$work" && python -B -P "$d/distinct.py.txt")
study A "$work/distinct.py" --manifest
for variant in B C D D-distinct; do
  driver="$d/preview_cost.py.txt"
  if [[ $variant == D-distinct ]]; then driver="$work/distinct.py"; fi
  for cpu in 4 9; do
    study A "$driver" score "$d/$variant-$cpu.json"
  done
done
```

For fresh timings on Linux with CPUs 4 and 9 available, run sequentially. Keep new outputs
in scratch. Changing the operator or environment can move these estimates.

```bash
for variant in B C D D-distinct; do
  k=${variant%%-*}
  driver="$d/preview_cost.py.txt"
  if [[ $variant == D-distinct ]]; then driver="$work/distinct.py"; fi
  for cpu in 4 9; do
    study A "$driver" run "$roots/A" "$roots/$k" "${rev[$k]}" "$cpu" > "$work/$variant-$cpu.json"
  done
done
```

[pr]: https://github.com/lazarevtill/Morgan/pull/234
[p192]: https://github.com/lazarevtill/Morgan/pull/192
[p208]: https://github.com/lazarevtill/Morgan/pull/208
[p226]: https://github.com/lazarevtill/Morgan/pull/226
[chat]: https://developers.openai.com/api/reference/resources/chat/
[rfc]: https://datatracker.ietf.org/doc/html/rfc8259#section-4
[restart]: ../../../tests/integration/test_team_portability_revocation.py
