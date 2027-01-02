# Can the existing retrieval scores justify withholding both passages?

Handbook and client maintainers can use this development screen to rule out weak rules before
fitting a threshold. On [QuAC][quac], the [earlier hybrid run][previous] returned something
on 751 of 752 unanswerable turns. Here a refusal means the reader received no evidence.
A relevant passage can still give useful background on such a turn. As in [selective QA][sel],
confidence about a reader and the presence of an answer are separate questions.

## Frozen inputs and boundary

Reproducers should reuse [the split][split] and [the entire ranking setup][prior] unchanged.
The [public v0.2 validation file][data] is available under [CC BY-SA 4.0][license]. Its
8,929,167 bytes have SHA-256
`09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378`.
Work only on the same 361 development components, 498 dialogues and 3,679 turns. Discard the
confirmation assignment after verifying the partition. Do not embed, rank, inspect labels
or score the other 3,675 questions. Never publish text, questions, vectors or per-person data.

Use the [input helpers][inputs] and [ranking scripts][rank] at their pinned commits. The
input revision and Morgan `d046439ec52519357627ae08ec51989b933b0056` have identical product
trees. Use local MiniLM weights `4ca70771034acceecb2e72475f72050fcdde4ddc` and tokenizer
checked by the earlier runner, with no network service. Preserve the 128-token cutoff,
no-prefix encoding, batching and single-threaded CPU settings. Rank all 100-word windows
in the known section using the previous question and current one. Keep the first two
unaltered or return neither. Keep turn one, later turns and two-window spans separate.
Do not use earlier answers, future questions, answer labels or titles in any decision.

Require the complete ordering digest
`661395111cb330f7229263d0c76eec129ab89712fb1b00085a4f80abf9bd3447`,
2,345 hybrid and 2,356 conventional fusion hits among 2,927 positives, one correct hybrid
abstention among 752 negatives, and the previous lexical and dense scores before comparing.
Cache vectors only within each dialogue. No additional embedding calls for any rule.

## Two hypotheses

Product reviewers should keep these access levels separate. The first reader has the
uncut vector scores internally. The second has only returned text and its own questions.
These are offline comparisons. A caller is never given private scores or extra sources.

1. **Score margin.** Use Morgan's existing [answer margin][floor] on all pre-cutoff
   cosine similarities in descending order. Keep the result when fewer than five
   scores leave the margin undefined. Otherwise withhold below a single threshold.
   This tests the margin alone, without entity overrides. As a distinct diagnostic,
   test `c1 + (c1 - c3)`, using the first excluded rank as background. Preserve results
   when rank three is missing. Use peak cosine, the first-to-second gap, the first-to-third
   gap, the best SQLite BM25 score with sign reversed and negative one-based turn number
   as simple controls. Retain missing gaps and treat no keyword match as the lowest
   lexical score. Also test peak cosine on conventional fusion.
2. **New terms.** On a follow-up, withhold the whole response only when a prior term
   occurs in the returned text, the current question adds terms and none of those new
   terms occurs. Tokenize with `team_handbook.WORDS.findall(text.casefold())`. Remove
   tokens shorter than three characters and exactly these English function words.

```text
and are but can did does for had has have her him his how its she the their them then
there they this that was were what when where which who why will with would you
```

Compare the new-term rule with withholding when a nonempty set of current terms misses
entirely, and likewise for the union with the preceding question. Apply all three text
rules to conventional fusion too. Never drop an empty-term question solely for its length.
Include the previous ungated empty, first, lexical, SQLite, cosine with and without cutoff,
hybrid and equal-weight SQLite plus uncut cosine readers. Preserve every paired result,
including worse controls.

## Optimistic stopping rule

Benchmark engineers can reject a rule even before calibration. Sweep all strict lower
thresholds on development, including no suppression and suppressing every eligible row.
Move equal scores together. Require at least 2,298 complete positive hits, within two
percentage points of the strongest raw reader. Require at least 1,923 later hits,
within two points of the stronger contextual hybrid or conventional fusion result on
2,464 positives. Among feasible thresholds, maximize correct abstentions, then positive
hits, then prefer the fewest suppressed responses. Record any infeasible fixed rule.
These are label-informed upper bounds for the two hit constraints. They are unavailable
to a live caller. No threshold can be promoted using these scores.

Require at least 77 correct abstentions (ten points above raw hybrid) and 38 more than
the strongest feasible simpler control at the same access level (five points).
Ten points would prevent about one in ten unsupported returns. Five more points must
justify extra logic. Keep both positive constraints. For paired uncertainty use the prior
whole-component resampling with NumPy seed 301, 10,000 draws and linear 95% percentiles.
Report differences in positive recovery and abstention versus ungated hybrid for each
selected rule. Treat selected thresholds as fixed in these descriptive comparisons.
Report Hit@1, complete Hit@2, MRR@2, abstentions, subgroups, tokens, words and runtime.

Stop any failed rule. Even a pass warrants only new preregistration for calibration on
separate development components and an independent holdout. No deployment, general
question-answering, authorization or answer-quality claim. Require another operator to
reproduce both order and stable scores from the exact revision. Each run uses one CPU,
512 MiB RAM, ten minutes and 32 MiB extra disk with the existing local inputs. No paid
inference, downloads or live memory.

[quac]: https://aclanthology.org/D18-1241/
[sel]: https://aclanthology.org/2020.acl-main.503/
[data]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[license]: https://quac.ai/
[previous]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/README.md
[split]: https://github.com/lazarevtill/Morgan/blob/7bbd8baeba981bba29a6e83131974484177e0fb1/docs/measurements/2027-01-01-quac/protocol.md
[prior]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/protocol.md
[inputs]: https://github.com/lazarevtill/Morgan/tree/7bbd8baeba981bba29a6e83131974484177e0fb1/tests/benchmarks
[rank]: https://github.com/lazarevtill/Morgan/tree/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid
[floor]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/recall/floor.py
