# Session zero mode vs cold time to first token (2026-10-29)

Carrack GPU0 RTX 5090, bundle head-bundle-a5e57a21db, `xtask specialize
qwen-request-sequence` on RT/inputs/sched-prefix-sequence.json (wiki-32k:
2048-token prefix + suffix A, + suffix B, 8192-token prefix + suffix C, + D,
exact repeat of request 1), 64 outputs, BF16, MTP off, graphs off, 3 runs per
mode in fresh processes. Script RT/inputs/szab.sh; evidence
/data/parity4-evidence-20261025/session-zero-ttft-ab-20261029.

TTFT ms per request (A, B, C, D, repeat):

| Mode | run 0 | run 1 | run 2 |
|---|---|---|---|
| host (old default) | 284 286 769 767 130 | 283 285 768 768 129 | 283 286 767 768 130 |
| device | 160 162 644 644 5 | 160 161 644 645 5 | 160 162 643 645 5 |
| selective | 159 160 642 643 3 | 159 160 642 643 3 | 159 160 643 642 3 |

Generated token IDs are identical across all nine runs. Host zeroing costs
about 124 ms per cold request (the unattributed fixed cost in prefill-gap).
NInfer on the same sequence: 141, 137, 574, 574, 1 ms. With selective, cold
TTFT is 1.13x NInfer at 2080 tokens (was 2.0x) and 1.12x at 8224 (was 1.34x).

`selective` was qualified EXACT on 2026-10-23 (findings/session-selective-
zero-20261023.md: byte and 0xAB/0xFF poison checks over prefill and decode).

Raw output and input hashes:

```
SZAB host 0 rc=0 [284,286,769,767,130]
SZAB device 0 rc=0 [160,162,644,644,5]
SZAB selective 0 rc=0 [159,160,642,643,3]
SZAB host 1 rc=0 [283,285,768,768,129]
SZAB device 1 rc=0 [160,161,644,645,5]
SZAB selective 1 rc=0 [159,160,642,643,3]
SZAB host 2 rc=0 [283,286,767,768,130]
SZAB device 2 rc=0 [160,162,643,645,5]
SZAB selective 2 rc=0 [159,160,643,642,3]
SZAB_IDS device-0.json same_as_first
SZAB_IDS device-1.json same_as_first
SZAB_IDS device-2.json same_as_first
SZAB_IDS host-0.json same_as_first
SZAB_IDS host-1.json same_as_first
SZAB_IDS host-2.json same_as_first
SZAB_IDS selective-0.json same_as_first
SZAB_IDS selective-1.json same_as_first
SZAB_IDS selective-2.json same_as_first
SZAB_DONE
9c7543cc0bc251f50380db69db973ca28bd1f4ebd7785dba1d0fb4cee21536ff  /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-a5e57a21db/xtask
6f6fce4c6b76e14612d57aaffe813baf08cdde36caeff65e5efdbb87c47f7799  /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-a5e57a21db/probes.ptx
a2860e6206de97c4c12d29c0e9965b4b1103d6bca05fb24902a7595faa849790  inputs/szab.sh
f34d72f7d10295e075cdc16a5530e64fa25754168596f57a257c946feae3ea55  /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/inputs/sched-prefix-sequence.json
```
