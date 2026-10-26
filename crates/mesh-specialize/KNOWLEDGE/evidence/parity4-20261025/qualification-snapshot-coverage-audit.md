# Qualification snapshot coverage audit

Six completed remote `qualification.json` indexes were downloaded and read
without starting inference. Their hashes and observed counts are retained in
`qualification-snapshot-coverage-audit.json`. This audits index coverage only;
it does not newly verify every referenced raw report or authorize combining
different source/arithmetic snapshots into a final pass.

| Retained run | Inventory rows | Observed | Passed | Limitation |
| --- | ---: | ---: | ---: | --- |
| qualification-bounded-entry | 340 | 8 | 3 | Five failure rows were rejected by the historical shell predicate; later cleanup receipts are separate evidence. |
| qualification-bf16-eager-short | 360 | 8 | 6 | Both default-stack 2047-row fresh continuations failed ordinary/speculative identity. |
| interleaving-four-partitions | 382 | 4 | 4 | Interleaving only. |
| generation-quality-exact-control | 382 | 8 | 8 | Named generation cases only. |
| quality-default-fp8-short | 382 | 1 | 1 | One quality row in that index; separate comparison receipts own later quality evidence. |
| retry3-canonical-edges | 406 | 28 | 26 | Both BF16 midround EOS scenarios unmet. |

The current inventory remains 406 rows. The separately verified 224 canonical
boundary cases and recovered 56 combined BF16 eager cases retain their own
tool/PTX/selection bindings. Neither fills missing operator, full-stack safety,
quality, or final-performance observations. The full-quality batch currently
running and the already queued boundary, EOS, lifecycle and safety batches must
finish before their applicable rows can be admitted.

The next integration is evidence-driven: retain every failed/partial output,
verify actual row identity and hashes, and join only compatible source, selectors,
model, input and scenario contracts. No final `qualification.json` was assembled
from these incompatible historical snapshots, and no gate or required row was
removed.
