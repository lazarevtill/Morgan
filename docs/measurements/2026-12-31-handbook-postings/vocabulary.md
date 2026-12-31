# Cost of unique handbook terms

Reviewers should check a second memory limit before accepting the postings index. A small
space of unique words contributes little to process-wide RSS next to the larger space in
the [service study](protocol.md). Lists of distinct catalogue codes can fill a whole space.
A dictionary per unique word could increase retained memory even if the service gets faster.

## Independent allocation check

Use this supplement to measure Python allocations separately from latency and RSS. The check
is fixed before running either candidate. The service study keeps its own gates.

- A and B have the same constructor. Compare A with C on 2,048 sections of 48 distinct
  fixed-width alphanumeric body terms each. In separate panels, 0, 24 or 48 positions use
  section-specific terms. All other terms repeat across every section. Keep headings and
  paths constant. Pin Python 3.12.3, hash seed 0 and one CPU in the service environment.
- Use a fresh process for each arm and panel. Construct the sections before tracing.
  Collect garbage, start tracing and record a baseline. Build the lexical index, collect,
  read retained and peak bytes over baseline. Reset the peak, retain the first index
  and build a second over the same sections. Report both live indexes and the peak during
  reconstruction relative to the original baseline. Verify order and identifier counts
  after measurement. Compare two independent executions. No query timing or model calls.
- For 24 and 48 unique terms, flag a panel if retained allocations grow by **both**
  more than 8 MiB and more than 10% over A, with one or two indexes alive. A confirmed
  flag rules out unconditional adoption. The absolute floor avoids penalizing small
  baselines. The fractional and absolute limits mirror the service study, applied jointly
  because tracing isolates only the lexical structure. Publish every panel.
- Leave the service comparison intact. If it passes development, complete its confirmation
  as planned. Require both studies for adoption. Do not interpret a traced increase as a
  measured change in resident memory. This synthetic extreme cannot estimate how often
  real deployments have that vocabulary.
