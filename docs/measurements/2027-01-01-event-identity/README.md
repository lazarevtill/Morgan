# Event identity when clocks turn back

SDK users can use this result to check whether retrying an event preserves its identity.
During a repeated hour Morgan could reject the very same event and accept two conflicting
timestamps on a new event. Comparing the instants resolved both failures on both panels.
**Accept for review** subject to CI and review of the exact revision.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Compare aware instants to preserve event identity | Memory SDK | A, native equality | C, selected offsets | 12 New York and 12 Lord Howe instants | 624 to 924 correct per 924 checks on each panel, ties B | Zero retry writes or embeddings throughout | Scope and lineage preserved in fixtures | 8 outputs matched across checkouts | ACCEPT for review | [Protocol](protocol.md) and [replay](replay.md) | Run CI on the proposed revision |

## Why the timestamp matters

Maintainers can trace both failures to how the SDK compares `created_at` and its alias
`effective_at`, then compares a retry with the time stored as ISO text. [Python][python]
ignores `fold` when two datetimes share a time zone object. During the repeated hour,
[PEP 495][pep] also allows an instant in a named zone to compare unequal to its stored
fixed-offset representation. In New York, 01:30 on 3 November 2024 occurred twice,
at 05:30 and 06:30 UTC.

A used native equality at `9226100f5596468749b3f58f12690eca59c704ae`. B used A with callers
converting aware datetimes to ISO strings before validation. C at
`3b959e5f791b245ffd71f9791d1098af71c5eae9` compares temporary copies using the selected
offsets. Only equality changes. Callers can keep passing named zones and stored text stays intact.

## Paired results

Reviewers can check each outcome against the [test driver](panel.py.txt) and linked receipts.
Development covered New York's one-hour rollback and confirmation covered Lord Howe's half-hour
rollback. Each used two dates, both occurrences and microseconds 0, 1 and 999999.
Counts below apply separately to each panel. The 924 checks reuse 12 instants.

| Correct outcomes | A [dev](a-dev.json) / [held](a-held.json) | B [dev](b-dev.json) / [held](b-held.json) | C [dev](c-dev.json) / [held](c-held.json) |
| --- | --- | --- | --- |
| Accept equivalent aliases | 0/96 | 96/96 | 96/96 |
| Reject conflicting aliases | 48/60 | 60/60 | 60/60 |
| Return original ID on exact retry | 288/480 | 480/480 | 480/480 |
| Reject changed instant on retry | 288/288 | 288/288 | 288/288 |
| Total per panel | 624/924 | 924/924 | 924/924 |

A rejected 192 valid retries and 96 equivalent alias pairs per panel. It accepted all 12
opposite-fold alias pairs. Every arm rejected retries shifted by one microsecond in either
direction or to the other occurrence. B tied C but required conversion by each caller.

## Integrity and limits

Operators can use the [lineage fixture](lineage.py.txt) and [receipt](lineage.json) to check
correction visibility, fact support, attribution and isolation across users and projects.
Four cutoffs gave identical evidence before and after reopening. The main panels retried roots
and corrections immediately and seven simulated days later, with and without reopening.
Retries left database bytes, change counts and embedding counts unchanged.

Independent Linux checkouts on CPUs 4 and 9 of one host matched all eight outputs byte for byte.
The six panel receipts and the single shared lineage receipt for A and C preserve those results.
Separately, 146 related Windows tests passed. A supplementary spring-gap check preserved insertion
and retry at 02:30 on 10 March 2024 in New York with either explicit offset, −05:00 or −04:00.
This leaves civil-time and scheduling policy unchanged. These synthetic checks establish no
production frequency, timing benefit or guarantee across timezone database versions.

[python]: https://docs.python.org/3.12/library/datetime.html#datetime-objects
[pep]: https://peps.python.org/pep-0495/#aware-datetime-equality-comparison
