# Can a user follow an ID through public cross-references?

Engineering teams can use this additional holdout to check whether the
[lookup contract](protocol.md) transfers to naturally occurring mentions.
The synthetic development baseline exposed errors in all three ranking
modes. Freeze this separate task before product implementation. Open it
only if the synthetic development and confirmation comparisons pass.

## Public inputs and adaptation

Auditors can retrieve these 60 preselected general [API Improvement Proposals][list]
from [Google's repository][src] at
`dd07c58c295a41c22ac63acef9545298f8d56768`. Use the numeric ID
padded to four digits in `aip/general/NNNN.md`. The fixed sample covers
resources, operations, fields, design patterns, compatibility and naming.

```text
121 122 123 124 126 127 128 129 130 131 132 133 134 135 136
140 141 142 143 144 145 146 148 149 151 152 153 154 155 156
157 158 159 160 161 162 163 164 165 180 181 184 185 190 191
192 193 194 202 203 210 213 214 215 216 217 231 233 234 235
```

The [source license][terms] covers documentation under [CC BY 4.0][cc]
and code samples under [Apache 2.0][apache] absent separate notices.
Keep raw content outside the report. Publish source and corpus hashes,
transformations and scores only. Read Markdown as data. Never run examples.
Record missing or unusable documents before scoring. Verify the actual
front matter ID against the filename. Do not drop hard cases silently.

Keep the body and filename intact. Replace the leading metadata with a
synthetic declaration for `AIP-N` and uniform `proposed` status. This avoids
inventing adoption dates. It does not describe Google's actual review status.
Do not add IDs to the body or headings. Stop on a violation of the handbook
limits. Use the same transformation for all methods.

## Scope and gate

Benchmark engineers should use one offline space. Search for each declared ID
once in ascending order, then repeat with the files reversed. Separately report
the subset with at least one literal reference from another file's original
body. Report uncited IDs too. Include all other well-formed AIP IDs from those
bodies as controls for references without declarations. Add a guaranteed absent
key and require an empty result. Do not count a citation as a declaration.

Use lexical retrieval at 20 slots to isolate identity from model quality.
Compare A, client promotion inside those 20, C and a direct ID dictionary.
Report Hit@1, MRR@20 and omissions by stratum. Record how often a returned
first section has substantive text from the declaring document beyond
the metadata. Record the same measure within three. Keep non-owner
order, calls, controls and citation bytes unchanged except for displacement.
Require an owner first on every declared key for each order, at least
five percentage points improvement over A on referenced keys and no loss
of substantive hits at either cutoff. Fewer than 20 referenced targets
makes the result inconclusive. This descriptive census of a fixed sample
is not a random sample of all handbook queries. A tie with direct mapping
supports the routing contract only.

Use the same resource limits as the synthetic comparison plus a single
6 MB public input allowance. Replicate all results on an independent checkout.

[list]: https://google.aip.dev/general
[src]: https://github.com/aip-dev/google.aip.dev/tree/dd07c58c295a41c22ac63acef9545298f8d56768/aip/general
[terms]: https://github.com/aip-dev/google.aip.dev/blob/dd07c58c295a41c22ac63acef9545298f8d56768/README.md#license
[cc]: https://creativecommons.org/licenses/by/4.0/
[apache]: https://www.apache.org/licenses/LICENSE-2.0
