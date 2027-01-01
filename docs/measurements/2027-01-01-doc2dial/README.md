# Keep the lexical handbook order on Doc2Dial

Handbook maintainers should **reject same-heading promotion**. It recovered all the
evidence for six more replies needing multiple chunks but 24 fewer replies needing one.
Across 1,949 development replies it recovered 1,502 against Morgan's 1,520.
Keep the existing reader. Leave the 2,023 confirmation queries unscored.

## When the heading helped

Reviewers can use the [registered comparison](protocol.md) to see why the gain on longer
evidence fell short. Group retained Morgan's first hit and promoted other hits with its
nonempty heading. Near retained that hit and preferred chunks starting closest to its
first line. Both preserved exact identifier priority.

Only **33 replies in 21 groups** needed more than one chunk. The minimum was 25 groups.
Giving each group equal weight, Group recovered 73.81% and Near, the strongest rival,
71.43%. The **2.38 percentage point** gain missed the five-point threshold. Two groups
improved, one declined and 18 tied. The 95% paired interval ran from −4.76 to +9.52
points, crossing zero. Each of 10,000 bootstrap draws resampled whole groups and chose
the strongest rival again. A label-aware upper bound keeping the first hit could cover
32 of the 33 replies. That bound assumes perfect selection among the 20 retrieved hits.

Across all replies, Group gained 26, lost 44 and tied 1,879 compared with Morgan.
The 0.92-point loss met the two-point limit. Group delivered 1,192,020 WordPiece tokens
against 1,208,768 for Morgan, a 1.39% saving. Both fetched 11,381,377 bytes before
packing. The coverage and token limits passed, but the three primary checks failed.

## All ten orders under one budget

Retrieval engineers can use the [receipt](dev.json) to compare the tradeoffs. Each order
could deliver at most three whole chunks in a 3,600-byte UTF-8 JSON array including
citation metadata. A reply counts only when every required span is complete. The first
two counts split replies by how many chunks their labels occupy. The group mean applies
only to the 33 multi-chunk replies. Span recall, MRR, binary nDCG and delivered tokens
are averages over all 1,949 replies. The empty array itself costs two tokens.

| Order | One / 1,916 | Several / 33 | Group mean | All / 1,949 | Span recall | MRR | nDCG@3 | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empty | 0 | 0 | 0.00% | 0 | 0.000 | 0.000 | 0.000 | 2.0 |
| Source | 991 | 3 | 9.52% | 994 | 0.511 | 0.322 | 0.371 | 574.8 |
| SQL | 1,481 | 17 | 49.21% | 1,498 | 0.770 | 0.643 | 0.675 | 611.7 |
| SQL group | 1,460 | 21 | 65.87% | 1,481 | 0.761 | 0.638 | 0.669 | 605.8 |
| Morgan | 1,500 | 20 | 50.00% | 1,520 | 0.781 | 0.660 | 0.690 | 620.2 |
| Near | 1,368 | 25 | 71.43% | 1,393 | 0.715 | 0.629 | 0.651 | 589.3 |
| Overlap | 1,476 | 17 | 42.86% | 1,493 | 0.767 | 0.655 | 0.683 | 602.6 |
| Group | 1,476 | 26 | 73.81% | 1,502 | 0.771 | 0.654 | 0.684 | 611.6 |
| Blind | 1,477 | 12 | 26.19% | 1,489 | 0.765 | 0.646 | 0.676 | 608.9 |
| Blind group | 1,479 | 23 | 64.29% | 1,502 | 0.772 | 0.646 | 0.678 | 607.2 |

SQL uses SQLite FTS5 BM25. Overlap favors headings sharing query words. Blind removes
the separate heading field during ranking while retaining heading text in the source.
The grouped variants use the same displayed headings. See [orders.py.txt](orders.py.txt)
for the identifier and tie rules.

## What this test measures

Benchmark designers should restrict the finding to evidence selection within one known
page. Each query used only the preceding user turn. The [manifest](manifest.json)
covers 127 development pages, 327 dialogues and 1,262 chunks. We excluded 156 agent
turns that followed another agent. All 3,363 references mapped to source text and
every required set could fit the budget. Of 1,062 nonempty HTML headings, 987 matched
a unique source line. Three displayed headings were clipped and none repeated.

The study covers neither finding the right document nor generating a correct answer.
The stop rule left dense and hybrid retrieval untested. Formatting changes can alter
the number of multi-chunk replies. No product code or authorization behavior changed.

## Reproduce the development screen offline

Independent engineers can verify the [input mapping](pages.py.txt), controls and
[scoring](score.py.txt) with two local checkouts. The [protocol][design] preceded the
[frozen drivers][drivers]. Keep this report directory separate from a clean checkout
of Morgan at `d046439ec52519357627ae08ec51989b933b0056`. Use an isolated environment
with [Morgan's dependencies](../../../CONTRIBUTING.md) and `tokenizers` 0.22.2.

Supply the [Doc2Dial v1.0.1 ZIP][zip] and [MiniLM tokenizer JSON][tok] as static files.
The [protocol](protocol.md#task-and-licenses) credits Feng et al., links the licenses
and lists the archive and member hashes. The readers check SHA-256 before parsing
the archive, its two JSON members and the tokenizer. Run no code from these inputs.
No model weights, endpoint or personal store are needed.

Save this snippet outside the checkouts as `replay.py`. Run
`python -B replay.py REPORT BASE ZIP TOKENIZER`, substituting this report's directory,
the baseline checkout and the two local files in order. Leave assertions enabled.

```python
import json
import os
import subprocess
import sys
from pathlib import Path

report, base, archive, tokenizer = (Path(arg).resolve() for arg in sys.argv[1:])
env = dict(os.environ, PYTHONPATH=str(base), PYTHONHASHSEED="0", PYTHONUTF8="1",
           TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")


def run(name, *args):
    command = [sys.executable, "-B", "-P", report / (name + ".py.txt"), *args]
    return subprocess.check_output(command, cwd=base, env=env)


assert json.loads(run("pages", "--manifest", archive)) == json.loads(
    (report / "manifest.json").read_bytes()
)
run("orders")
actual = json.loads(run("score", archive, tokenizer))
assert actual == json.loads((report / "dev.json").read_bytes())
print("Manifest, controls and development receipt matched")
```

The exact comparison includes software versions. The Windows run used CPython 3.12.10,
SQLite 3.49.1 with FTS5 and NumPy 1.26.4. On logical CPU 4 of an AMD Ryzen AI MAX+ 395,
the full development script took 4.58 seconds with a sampled peak working set of
218,767,360 bytes. This includes scoring and bootstrapping. An independent run on the
same host reproduced the entire LF-encoded receipt, SHA-256
`3c4f8246a5e75cb2557dfa29771089f662a35c56e5fedef6e3f65d27e451127a`.
A separate calculation using integer weights reproduced the bootstrap decision.

The original scorer named the public file digest after the tokenizer. Two scanner
findings identified this public SHA-256 as a possible key. The published driver
and receipt label it `wordpiece_sha256`. Replaying against the pinned inputs
changed only that field name and the scorer file hash. The published receipt
has SHA-256 `d59cf986a2bbe8ac9ca5f8c58bad3133127d8171510ecd660edfc879f799cc64`.

[design]: https://github.com/lazarevtill/Morgan/commit/da881a5cb95b16f25e1ff3bb02aebf9b8cd9206c
[drivers]: https://github.com/lazarevtill/Morgan/commit/b7e92b317012388a5bf9559f0b6fe18b34da0f33
[zip]: https://raw.githubusercontent.com/doc2dial/doc2dial.github.io/30fa02bacefca711cc4503f118cc50365225e9b9/file/doc2dial_v1.0.1.zip
[tok]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/tokenizer.json
