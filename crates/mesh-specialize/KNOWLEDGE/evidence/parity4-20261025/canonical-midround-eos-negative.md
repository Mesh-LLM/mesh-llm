# Canonical midround EOS fixture does not reach its gate

The canonical BF16 eager and graph-auto processes exited zero at 2,049 prompt
rows, but both Run and Skip retained only `[248046]`, stopped immediately, and
discarded zero outputs. The report's arithmetic/state checks passed. The required
midround scenario did not: it requires more than one retained output, fewer than
16, and a positive unpublished suffix count.

The historical default-stack fixture at the same prompt length retained
`[22767,248046]` and discarded four outputs. That historical result does not
qualify current canonical arithmetic. The qualification reducer correctly marks
the current midround rows failed despite subprocess exit zero. The first-output
EOS rows pass separately.

No stop IDs, output limits, or gate conditions were changed. A bounded scenario
discovery run is queued using real nearby prefixes and the same Qwen EOS IDs.
It must observe genuine ordinary/speculative multi-output EOS and discarded
suffix behavior before a replacement fixture can be qualified across all KV and
graph partitions. Both failed scenarios remain retained under
`retry3-canonical-edges`; the overall head-equivalence task remains open.
