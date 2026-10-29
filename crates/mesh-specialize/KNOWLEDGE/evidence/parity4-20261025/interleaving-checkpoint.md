# Real interleaved-session isolation

All four BF16/FP8 by eager/graph partitions passed the actual checker. Each
compared two separately completed control sessions with the same two sessions
executed in A/B/A/B order on shared stream/graph slots. Widths were
1, 2, 3, 4, 5, then 1 again, with 24 alternating forwards per partition.

Every forward compared all hidden bytes, all retained BF16 logits, selected IDs,
active GDN and KV bytes, and actual cursors against its isolated control.
Final snapshots retain both owners. Graph-mode receipts show 16 decode launches,
seven updates, and six replays; verify has 32 launches, 12 updates, eight
replays, and eight launches at each width 2 through 5. Eager receipts report
both graph modes off. Actual graph execution is proved rather than inferred
from an environment label.

`MESH_SPECIALIZE_BOUNDARY_INTERLEAVING=on` enables only this checker path.
Production inference and ordinary/MTP arithmetic remain unchanged. Executable
readers are retired while session owners still exist. The source-bound immutable
interleaving bundle passed native tests and Clippy before execution.

The full 382-row qualification index remains incomplete with 378 rows unrun in
this bounded invocation and exit 1. These four passing rows establish session
isolation, not scheduler fairness, simultaneous execution, prefix restoration,
or ordinary-versus-speculative numerical identity.
