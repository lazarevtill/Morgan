# Strict answers with repeated JSON fields

This protocol tells maintainers how to check that one generated answer has one interpretation
before Morgan saves a turn. It tests the application boundary on synthetic evidence.

## Decision rule

Reviewers can use this contract to veto a change that silently picks a field or changes a valid
answer. Compare Morgan `d046439ec52519357627ae08ec51989b933b0056`, a caller that enforces unique
decoded member names on raw text, and a candidate in the shared strict validator. The caller
has to run inside a backend adapter, before the chat call returns. Also check whether it changes
the precedence of generation errors. Keep the original Pydantic JSON validation, request,
counter, schema, evidence rules, persistence and ordinary chat path.

[RFC 8259 §4] recommends unique names. This study adopts the stricter [I-JSON §2.3] rule for
names after escape processing. It makes no broader I-JSON compliance claim. [Python] exposes
the ordered pairs. [Pydantic] documents both last-value handling and strict JSON conversion.

For each panel require 72/72 exact outcomes across both public calls, a strict improvement over
unchanged Morgan in ambiguous turns refused before persistence and no loss on any control.
Any invalid write, provenance change, new dependency, altered request or lost audit reason
rejects the change. Require independent reproduction of the same frozen revision. The adapter
may tie. A tie only justifies placing this check once for all backends, with no quality advantage
over an equally strict adapter. No latency claim or semantic answer grading.

## Frozen cases

Benchmark and validation engineers should freeze the generated raw UTF-8 inputs and their
digests before the first scored run. Build objects from ordered pairs. Each panel has 36
fixtures per API, repeated on fresh databases for each arm.

- 18 duplicates cross the three members with both orders and three value pairs. Use equal
  values, different legal field values and a valid/invalid pair. Include two supplied IDs and
  one absent ID. A changed boolean can contradict the surrounding answer.
- Six successes cover a positive answer, ordered multiple citations, exact abstention,
  multilingual text, an escaped key and JSON-like text inside an answer.
- Nine refusals cover malformed JSON, an extra field, a missing field, a wrong type, repeated
  citation IDs, no positive citations, an unsupplied ID, false abstention and a blank answer.
- Three repeats with generation faults must retain `generation_incomplete`,
  `output_budget_exceeded` and `token_counter_unavailable` respectively.

Development uses adjacent literal repeats. Confirmation separates the repeats, escapes one
occurrence, reorders members and changes IDs and language. Keep it out of tuning. Stop before
confirmation if the candidate misses any development case. Check the 8,192-character and
32-citation limits directly. Pilot observations motivated this study and do not count as trials.

## Measurement

Reproducers should use the existing synthetic `FakeExactBackend`, fixed clock, fake embeddings,
two supplied records, in-memory SQLite and default strict budgets. Replace only generated text
and the specified fault. Call `ask_evidence` and `ask(strict_context=True)`. Refuse duplicates
and invalid controls with `citation_invalid` after generation checks. Compare serialized database,
total changes, history and calls to persistence on refusal. Check two added memories and two
history rows on success, and compare the returned text and available answer and budget metadata.
Record counter and generation calls for all inputs.

Run offline on one CPU per worker, 384 MiB RAM and 30 MiB fixture space each, eight minutes
per run, no provider or model downloads. Use the same Python 3.12 environment for all arms.
Report exact paired counts for this finite matrix. The cases share templates, so confidence
intervals for production errors would be misleading. Do not infer field error prevalence,
semantic grounding or a new retrieval capability.

[RFC 8259 §4]: https://www.rfc-editor.org/rfc/rfc8259#section-4
[I-JSON §2.3]: https://www.rfc-editor.org/rfc/rfc7493#section-2.3
[Python]: https://docs.python.org/3.12/library/json.html#json.JSONDecoder
[Pydantic]: https://pydantic.dev/docs/validation/latest/concepts/json/
