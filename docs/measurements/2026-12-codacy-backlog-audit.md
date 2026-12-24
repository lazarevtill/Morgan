# Historical Codacy backlog audit — 2026-12-24

Baseline: `f80e96321026933ad29696d715edd7d97434b6fd` (main after #134).
The audit used read-only GitHub PR discussion and Codacy's public repository and
PR-issue endpoints. No gate, code pattern, ignore rule, access, or remote
analysis configuration was changed.

## Historical coverage

- 132 closed PRs scanned, including 107 merged and 25 closed without merge;
  102 had visible Codacy comments. Eight merged PRs retained a failing last
  Codacy summary: #34, #35, #36, #37, #39, #40, #41, #134.
- #33 was not merged; #59 was not merged and its later summaries were passing.
  These closed heads were not reintroduced.
- The PR-issue endpoint returned 130 responses and two not-found responses.
  Only nine of the 130 were marked analyzed; 121 historical reports did not
  expose detailed findings, even when a historical count was present. This is
  not evidence that those old branch issues disappeared. PR #134 still showed
  an added static-analysis import-cycle finding. #130's 83 issue records were
  fixes, not new issues.
- To reconcile surviving code, the official current-repository issue endpoint
  returned 242 distinct issue IDs, three pages (100 + 100 + 42). All 242 paths
  were present in the baseline tree. Findings may be stale, intentional API
  design or false positives; an issue count is not a demonstrated vulnerability.

| Closed PR with failed summary | Changed paths | Paths in current main | Current issues touching those paths |
| --- | ---: | ---: | ---: |
| [#34](https://github.com/lazarevtill/Morgan/pull/34) | 26 | 15 | 99 |
| [#35](https://github.com/lazarevtill/Morgan/pull/35) | 83 | 6 | 0 |
| [#36](https://github.com/lazarevtill/Morgan/pull/36) | 77 | 0 | 0 |
| [#37](https://github.com/lazarevtill/Morgan/pull/37) | 92 | 8 | 0 |
| [#39](https://github.com/lazarevtill/Morgan/pull/39) | 47 | 3 | 0 |
| [#40](https://github.com/lazarevtill/Morgan/pull/40) | 21 | 19 | 28 |
| [#41](https://github.com/lazarevtill/Morgan/pull/41) | 128 | 127 | 123 |
| [#134](https://github.com/lazarevtill/Morgan/pull/134) | 107 | 107 | 95 |

Path overlap is not issue identity or authorship. Counts overlap across rows;
they must not be added. Old removed components are not restored just to clear
an historical dashboard. The current issue records, code and local scanner
are the evidence for changes. In particular, historical code audit results
are not claims about deployed services.

Current-repository issue categories at baseline: 95 BestPractice, 93 CodeStyle,
49 Security (46 Error and 3 Warning), one additional Security High, three
Complexity and one Compatibility. Total 242. Priorities are correctness,
defensive hardening, compatibility and maintainability, not cosmetically getting
a passing score by changing rules.

Source: [Codacy current-issue API documentation][codacy-api].

[codacy-api]: https://docs.codacy.com/codacy-api/examples/obtaining-current-issues-in-repositories/

## Remediation in this pull request

- Reflowed 89 overlong prose lines in the legacy Claude prompt files, without
  changing whitespace-normalized prompt content. Verified the frontmatter and
  embedded protocol tags retained their meaning.
- Replaced avoidable dynamic SQL with bound values or fixed statements;
  validated the internal embedding-table identifier at the registry boundary.
  Preserved transaction, erasure, snapshot and migration contracts. Added
  tests for identifier admission, snapshot paths and source ownership. No
  vulnerability or exploit against an external deployment was reproduced.
- Split oversized retrieval, import, model-probe, CLI, owner workflow and
  benchmark functions along established boundaries. Preserved public CLI flags
  and payloads, MCP tool schema, exact-replay admission, provider retry and
  optional dependency behavior.
- Removed ambiguous package-level import at the team operator boundary.
  The specific #134 reported cycle did not reproduce with the configured
  local scanner or a direct static import-closure check of current source.
  Thus the change is conservative dependency cleanup, not proof of a
  previously executing cycle; the fresh external analysis must confirm it.
- Ran the container image as an unprivileged account, with explicitly
  prepared home/data directory. Existing bind mounts must be checked by
  the operator before upgrading, as documented in WIRING. No automatic
  recursive permission change and no deployment performed. Docker runtime
  was unavailable in the audit environment. A later
  [GitHub run](https://github.com/lazarevtill/Morgan/actions/runs/51477116921)
  built the image and, as UID 10001, stored and recalled a note in its own data
  directory and in a prepared bind mount. No existing deployment was upgraded.

## Verification and intentionally retained findings

The same configured Prospector 1.21.0 full-tree scan changed **99 → 55**
messages, with zero additions when compared by path, rule and message.
Nine optional benchmark dependency import errors and one analyzer membership
warning on a Pydantic class appeared identically in both runs. Excluding these
ten unchanged environment/analysis messages, the count changed **89 → 45**.
This is a local equivalent scan, not a Codacy Cloud result. The original
Codacy count also includes other engines and does not map 1:1 to this delta.

The 45 remaining local source findings are 33 signature-count flags,
four unused shared-handler project arguments, three necessary delayed
imports, three local-count flags, one branch-count and one protected access.
The signatures preserve call compatibility and visible scope, deadlines and
provenance parameters; generic variadic arguments would obscure them. The
uniform handler signature keeps whole-database operations distinct from
project operations. Delayed imports retain optional platform/transport
initialization. The remaining locals/branches concern atomic memory writes,
interval semantics and vector sampling. Do not restructure those correctness
boundaries solely for a count; #141 separately addresses historical intervals.
The protected access enforces same-connection atomicity; widening the exposed
database interface simply to avoid the warning is not preferable.

Other residual external-engine checks:

- Eight heading and two inline HTML warnings refer to intentional frontmatter
  or XML-like prompt structure. Preserved rather than modifying prompt
  protocol, ignoring files, or disabling rules. Real prose length flags were
  addressed.
- Some SQL flags remain on parameterized data, finite fixed DDL fragments,
  or required table identifiers validated at a shared internal boundary.
  Each requires rule-aware review; the presence of a string construction is
  not proof of untrusted data reaching it. No new suppressions were added.
- One compatibility warning relates to an obsolete Python 3.7 target; the
  declared supported runtime is 3.12 and later. Existing optional import
  behavior is retained.

Ruff check and format, strict mypy for all 121 package modules, Bandit
on production package, and git diff --check pass in the aggregate tree.
Focused tests were also run per component: memory 635 and final focused 38;
team 155 with 10 subtests and final 47; provider/canary 271; import 103;
config 2; CLI/UI 183 and final 55; scripts 3. Counts overlap and should not
be summed as distinct tests. No private archive, external model or data writes,
or user deployment were used.

The first published tree's full local test run reported 2,502 passed, 5 skipped,
16 failed, 8 errors and 10 passing subtests. Exact rerun of all 24 failed/error
test IDs against unmodified main in the same execution environment reproduced
all 16 failures and 8 errors; none was unique to the candidate. GitHub Actions
Tests, Linting and Security Scanning subsequently passed for published commit
`b73553cfb034b14f6690a236ef237d7728287eb7`. Fresh checks are still required
on the follow-up addressing four new Codacy style findings.
