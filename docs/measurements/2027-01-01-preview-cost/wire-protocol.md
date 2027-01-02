# Bound the repeated evidence record

SDK and benchmark maintainers can test a review concern missed by the
[first graph panel](shallow-results.md). An artifact containing literal quotation marks
is escaped in its envelope and again in the evidence response. The envelope's UTF-8
length alone cannot establish a response budget. A small deep chain makes an extra
record a large fraction of the traffic.

## Additional veto and one revision

Reviewers should apply the [original deep veto](shallow-protocol.md) to a three-record
chain with 1,300 literal quotes in its root body. Use short ASCII leaves. Compare A
(`9226100f`) with B (`b40aa630`) on the real in-process service. Stop B if it adds
both more than 4,096 response bytes and more than 10% for any such preview. The
envelope must fit within 3,072 bytes. Require a shallow control that still saves a read.

If B fails, permit one revision C. Keep the envelope check and also require a first-read
root record of at most **3,840 bytes**, including text, metadata and JSON escaping.
Measure compact UTF-8 JSON with non-ASCII characters retained. Reserve 256 bytes of
the 4 KiB allowance for the extra namespace, UTC timestamp, separator and timestamp
length variation. Use the same final snapshot rule and both verification checks.

The size rule estimates overhead for an unchanged graph. A concurrent revision can
change the set of eligible leaf IDs or other metadata. It always takes precedence over
the estimate. Require current, historical and conflicted states from the final read,
refusal of stale previews, and refusal on access denial, malformed evidence or a
namespace change. The separate fixture must test a correction and fork after discovery.
No universal byte cap on changing data or third-party transports is implied.

## Confirmation requirements

Reproducers should run a separate untimed boundary panel for A and C with the SDK
and authenticated in-process service. Use one synthetic space with both selections
(root only or one leaf), widths 3 (chain), 5, 17 and 32 as above. At each width make
the following six independent roots. Confirm actual sizes using the received JSON.

- Two ASCII-padded envelopes of 3,072 and 3,073 bytes.
- Three escaped bodies padded for complete records of 3,839, 3,840 and 3,841 bytes,
  all inside the envelope limit. Use a fixed-width recording timestamp.
- One escape-heavy case inside the envelope limit with a record above 4,096 bytes.
  Adjust the count for wider lists of source IDs.

Use quotes for development and backslashes with newline or multilingual text for
confirmation. Keep all 48 previews per panel. Require the planned requests and exact
ordered output, and **at most 4,096 extra response bytes** for every unchanged deep
case. The latter is stricter than B's veto. Repeat the original scripted guards and
loopback checks for C. Use no external data, provider or account.

For timing, use two fresh seeds, 21187 (ASCII development) and 34123 (multilingual
confirmation). Keep the [previous 72 cases and all thresholds](shallow-protocol.md)
by construction. Derive eligibility after timing from the actual first response.
Require the stricter deep byte limit as well. Time only the public call. Use the
same one-core resource limits and 12 pairs each on CPUs 4 and 9. Stop before
confirmation on a development failure. A successful outcome applies only to the
tested graphs under this read policy, with independent replication on the same host.
