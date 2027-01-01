# Can strict decoding use a single JSON pass?

Team SDK reviewers can use this follow-up to evaluate a second decoder.
The [original design](protocol.md) stays binding. Candidate B at
[564e9989][b] rejected all ambiguous development artifacts and preserved
the eight controls and the plain note. Main passed nine cases. Keep B
rejected on CPU cost. The 32-record mean rose by 32.50% and 647 µs on
[CPU 4](B-4.json) and by 25.99% and 533 µs on [CPU 9](B-9.json).
The independent run reproduced the decision. Do not score B on confirmation.

## Candidate and control

Engineers can compare B's second full parse with C. Decode once using the
standard library with an object-pairs hook, reject repeated decoded names,
then pass the resulting Python object to the existing strict model. Keep
input errors as safe value errors even on malformed or deeply nested JSON.
Do not normalize, rewrite or retain note content. Keep field validation,
both full bundle verifications, public entrypoints, digests, the number
and order of reads, space permissions and the original snapshot boundary.

The [earlier attribution study][verify] put the second bundle verifier at
2.26% and 2.22% of authenticated in-process preview time. Its smoke test checks
that both calls verify the same object. Do not remove that verifier. This
experiment concerns local SDK CPU with an in-memory response fixture.
It cannot justify a claim about service response time.

## Binding gates

Reproducers should freeze a compatibility corpus before testing C. Compare
every supported nonduplicate record with the original Pydantic JSON reader.
Require the same accepted models and rejection of every invalid control.
Include Unicode, all three kinds, nested values, escaped keys, literal version
types, size boundaries, malformed syntax, numeric constants and plain notes.
A change in the validation library's accepted domain or exposure of supplied
text is a veto. A duplicate name must fail even if both values are identical.

Require the complete [development and service controls](protocol.md) and the
two original cost comparisons against main. Use eight alternating pairs on
CPU 4 and an independent eight on CPU 9 with the unchanged driver, inputs,
limits and block statistics. Run timing sequentially. Reject any veto on
either CPU. Open the second artifact panel for A and C only if all gates
pass. Do not change any deadline, regression threshold, budget or split.
Keep the preview proposal in a separate functional combination.

[b]: https://github.com/lazarevtill/Morgan/commit/564e998991720df5c0630394913472600c1cc8fd
[verify]: https://github.com/lazarevtill/Morgan/blob/8d782dd2e679ebc0b42da8c38c516456c38e1053/docs/measurements/2027-01-01-preview-cost/attribution.md
