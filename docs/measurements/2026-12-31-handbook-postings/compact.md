# Retain section counts and compress singleton postings

Service maintainers can use this follow-up to test whether a smaller posting representation
removes C's allocation penalty. The original [service protocol](protocol.md) and
[allocation gates](vocabulary.md) remain fixed. C retained 31,222,875 bytes for one index
of unique body terms against 15,319,994 for A on CPU 4. Its faster service time alone
cannot justify adopting that layout.

## Predeclared change

Reviewers should compare D to main A and the lexical guard B from the original study.
D keeps the counter for each section. Store one position directly for a term seen in only
one section and promote it to a position list on a second distinct section. Calculate IDF
from the number of positions and use the original counter for each matched frequency. This
removes one dictionary per unique word. Keep exact identifier counts and summation order.
No change to eligibility, Git, models, configuration, persistence or authorization.

## Selection and confirmation

Benchmark engineers should apply the following rules to D before making a new service claim.

1. Check all three vocabulary panels with the same CPU, process and tracing rules as for C.
   Add adjacent pairs of sections that share all 48 terms. Use `item{i//2:04}{j:02}` for each
   term and require positions 0 and 1 for `item000000`. Apply the same joint veto at 24, 48
   and paired terms. Stop on a confirmed veto. Verify parity on the existing guard fixtures.
2. Keep the original A and B. Test D as the third arm. Use the original development seed
   3709 and identical development inputs. Require D to clear all original gates. Do not
   open confirmation on a pass by B alone. Do not claim a direct D versus C timing effect.
3. Keep both prior panels as exposed data. For new confirmation use seed 15427, vocabulary
   distinct from both prior panels, prefix LOG and suffixes from 30000 with missing keys
   from 70000. Keep 3,072 large and 128 small sections with identical shape, count, query
   classes, warmups, permutations, timing and guards. No substitutions or arm changes.
4. Repeat on CPU 9 independently, enforcing the same development gate. Any failed timing,
   memory, provenance or integrity requirement prevents adoption. Archive each result.
   Retain the original runner revision for C, and record both script hashes.
