# Abstention on conversational evidence

Maintainers can use these decisions to rule out two ways of withholding evidence before
investing in a service change. This continues the [validation wave][prior]. These
development results authorize no change to ranking, prompts, access or refusals.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The peak above the tail can identify unanswered turns | Retrieval | Raw Morgan hybrid | Existing margin on uncut similarities | 3,679 QuAC turns | 23 extra correct abstentions, 47 lost positives | 24,751 fewer returned tokens | Scores kept inside offline test | 22 matched arms on CPU 9 | REJECT | [Primary](run-4.json) | Keep the handbook response unchanged |
| Weight peak cosine by its gap over the third passage | Retrieval | Same | Peak plus gap | Same | 10 extra abstentions, 47 lost positives | 17,662 fewer tokens | Same | Same | REJECT | [Replay](run-9.json) | Turn position alone withheld more negatives |
| Missing new terms indicate unsupported follow-ups | Client | Same | Prior terms present and new ones absent | Same | 206 extra abstentions, 513 lost positives | 214,969 fewer tokens | Visible text only | Same | REJECT | [Results](README.md) | Keep citations and text intact |

## What follows

Researchers should separate what requires additional information from what can be tested
without it. The [protocol][design] and [driver][frozen] predate this run. A third execution
of the [published commands](replay.md) on CPU 7 reproduced the same stable digest with
the pinned dependencies supplied through `PYTHONPATH`. The confirmation questions remain
unscored. No ranking signal here establishes that an agent would answer incorrectly.

1. Revisit import preview allocation while preserving the failed latency comparison.
   A shorter raw-buffer lifetime is measurable without a model or an external source.
2. Defer another abstention rule on these questions. A new evaluation should distinguish
   useful background from an actual unsupported answer. It needs a separately justified
   reader and a matched inference budget.
3. Do not transfer thresholds to team services. Keep all permission, correction and
   provenance checks independent of retrieval confidence.

[prior]: https://github.com/lazarevtill/Morgan/blob/54becf81ea40a4595b647b5b833f8466e6be5390/docs/measurements/2027-01-01-validation/README.md
[design]: https://github.com/lazarevtill/Morgan/commit/9ec6f45cf65132fe8e3f931117e446c67d53552b
[frozen]: https://github.com/lazarevtill/Morgan/commit/0dda3a7c4c3af855aef9f1e4bd0bb5969be756d8
