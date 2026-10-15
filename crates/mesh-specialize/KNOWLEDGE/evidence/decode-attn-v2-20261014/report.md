| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=32767 | 7 | parity |  |
| mtp0-bf16,in=512 | 7 | PASS |  |
| mtp0-bf16,in=8192 | 7 | parity |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=32767 | target_prefill_ms | 7 | 3717.216 | 3711.609 | 1.0009 | [0.9980, 1.0020] | [0.9954, 1.0035] | parity |
| mtp0-bf16,in=32767 | ttft_ms | 7 | 3717.216 | 3711.609 | 1.0009 | [0.9980, 1.0020] | [0.9954, 1.0035] | parity |
| mtp0-bf16,in=32767 | decode_tok_s | 7 | 67.699 | 61.417 | 1.1023 | [1.1022, 1.1024] | [1.0989, 1.1104] | PASS |
| mtp0-bf16,in=32767 | full_request_ms | 7 | 7491.566 | 7870.544 | 0.9516 | [0.9501, 0.9521] | [0.9453, 0.9542] | PASS |
| mtp0-bf16,in=32767 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | target_prefill_ms | 7 | 43.711 | 43.701 | 0.9998 | [0.9993, 1.0004] | [0.9992, 1.0008] | PASS |
| mtp0-bf16,in=512 | ttft_ms | 7 | 43.711 | 43.701 | 0.9998 | [0.9993, 1.0004] | [0.9992, 1.0008] | PASS |
| mtp0-bf16,in=512 | decode_tok_s | 7 | 75.134 | 73.394 | 1.0237 | [1.0236, 1.0237] | [1.0236, 1.0238] | PASS |
| mtp0-bf16,in=512 | full_request_ms | 7 | 3444.389 | 3525.352 | 0.9770 | [0.9769, 0.9772] | [0.9767, 0.9774] | PASS |
| mtp0-bf16,in=512 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | target_prefill_ms | 7 | 651.025 | 651.129 | 1.0004 | [0.9992, 1.0010] | [0.9994, 1.0014] | parity |
| mtp0-bf16,in=8192 | ttft_ms | 7 | 651.025 | 651.129 | 1.0004 | [0.9992, 1.0010] | [0.9994, 1.0014] | parity |
| mtp0-bf16,in=8192 | decode_tok_s | 7 | 72.470 | 70.450 | 1.0287 | [1.0286, 1.0288] | [0.9979, 1.0419] | PASS |
| mtp0-bf16,in=8192 | full_request_ms | 7 | 4177.080 | 4278.799 | 0.9764 | [0.9761, 0.9767] | [0.9642, 1.0058] | PASS |
| mtp0-bf16,in=8192 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
