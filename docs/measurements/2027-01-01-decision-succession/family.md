# Keep unrelated names out of the decision family

Reviewers should **revise** `6345b05fee8535385c067001484f22a56a80be04`.
It passed the [named tests](named.md) and reproduced the earlier matrix and
service outputs byte for byte. An independent reviewer then combined two
previously separate controls. In the three-file example from that plan,
append an unrelated accepted decision A with no parents, title A and text
"Other notes". For `a timeout retry in Beech` the original revision puts
BEECH first. The revision instead promotes CEDAR. Removing the unrelated
file restores BEECH. A global uniqueness check still changes a different
family's answer.

## New requirement

Maintainers should recognize the one explicitly named match among an
ancestor's reachable replacements. Do not treat other families' names as
ambiguities. Keep the case-alias safeguard, preserve ambiguous choices
within the family and avoid injecting unmatched documents. Leave tag
parsing, literal incident priority and historical behavior unchanged.

## Additional gate

Reproducers should use the previous named driver unchanged. Add the
article to the mixed-case query. Use the prior three-node example for
development and two new four-node families for confirmation. One has a
chain and two shortcuts from the root. The other has a fork with both
children superseded by a terminal decision. Cross all file orders of
the family with both layouts, both date schedules and limits 1 and 8.
Include the fixed separate A as before. The two panels add 48 and 384
requests. Run the literal three-file counterexample plus e.md separately.

Require the highest-ranked matching passage of the named intermediate,
intact citations and no duplicate section in every case. Compare main,
the second candidate and the revision. Require a strict improvement
over the second candidate on both panels. Reject any lost success on the
prior panels, tests or service check. Keep the resource limits and
isolation from [the protocol](protocol.md). The previous confirmations
are now regression controls. Stop on any new failure.
