# Independent review receipt, 2026-10-17

Approved for narrow diagnostic attribution only, with no blockers.
Independent general reviewer: `ses_eb6c412caffd56Te906gHykjHu`.
This receipt records the completed reviewer and parent findings supplied at handoff.
It is not a new raw-data run or a fabricated command log.

The reviewer approved the scripts and bounded attribution. The parent separately
reviewed all scripts, recomputed raw SQLite kernel/API totals and replay windows,
and independently checked the 14 same-KV archived identities.
All 55 original manifest entries and all 14 archived identities were independently
checked. Local checksum consistency is separate from those raw attribution checks.

| Reviewed measurement | BF16 | FP8 |
| --- | ---: | ---: |
| Verify graphs / rounds | 65 | 67 |
| Attention partial kernel count | 1040 | 1072 |
| Attention partial GPU sum, ms | 181.413129 | 2339.621417 |
| Host verify, ms | 1167.487648 | 3373.213568 |
| Attention partial GPU ms/round | 2.790971 | 34.919723 |

Sync stacks for 65/67 verify graphs resolve to `forward_verify_graph`.
Selected FP8 synchronous D2D activity totals 2144 calls, 171520 bytes,
4.173965 ms inclusive host API time, and 2.240897 ms GPU time.
Memory callchains are null, so the dynamic exact status callsite remains unproven.
Kernel sums overlap by about 1.1 ms and cannot be added to waits or phase time.

Nsight 2024.6.2 reports driver 13.4 unsupported and uses CUDA 12.8 libraries.
This is one BF16-then-FP8 pair with differing outputs and 65/67 rounds.
It does not qualify an optimization, a default, profiling overhead, a gain,
or cross-engine equivalence. No inference code or thresholds changed.
Original copies and `source-inventory.json` remain byte-for-byte unchanged.
