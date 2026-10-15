| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp1-bf16,in=32767 | 7 | PASS |  |
| mtp1-bf16,in=8192 | 7 | PASS |  |
| mtp4-bf16,in=32767 | 7 | parity |  |
| mtp4-bf16,in=8192 | 7 | PASS |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp1-bf16,in=32767 | target_prefill_ms | 7 | 3717.770 | 3721.099 | 0.9989 | [0.9984, 1.0023] | [0.9979, 1.0015] | PASS |
| mtp1-bf16,in=32767 | ttft_ms | 7 | 3717.770 | 3721.099 | 0.9989 | [0.9984, 1.0023] | [0.9979, 1.0015] | PASS |
| mtp1-bf16,in=32767 | decode_tok_s | 7 | 109.386 | 109.310 | 1.0007 | [1.0006, 1.0007] | [1.0006, 1.0007] | PASS |
| mtp1-bf16,in=32767 | full_request_ms | 7 | 6180.377 | 6185.311 | 0.9993 | [0.9990, 1.0010] | [0.9988, 1.0007] | PASS |
| mtp1-bf16,in=32767 | draft_prefill_ms (info) | 7 | 112.720 | 112.721 | 1.0004 | [0.9996, 1.0016] | [0.9994, 1.0021] | parity |
| mtp1-bf16,in=32767 | mtp_round_ms (info) | 7 | 16.807 | 16.819 | 0.9993 | [0.9991, 0.9994] | [0.9991, 0.9994] | PASS |
| mtp1-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=32767 | graph_captures (info) | 7 | 2.000 | 2.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=32767 | graph_replays (info) | 7 | 131.000 | 131.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=8192 | target_prefill_ms | 7 | 653.637 | 653.812 | 0.9991 | [0.9985, 0.9999] | [0.9982, 1.0000] | PASS |
| mtp1-bf16,in=8192 | ttft_ms | 7 | 653.637 | 653.812 | 0.9991 | [0.9985, 0.9999] | [0.9982, 1.0000] | PASS |
| mtp1-bf16,in=8192 | decode_tok_s | 7 | 110.734 | 110.655 | 1.0008 | [1.0005, 1.0010] | [1.0001, 1.0012] | PASS |
| mtp1-bf16,in=8192 | full_request_ms | 7 | 3086.453 | 3091.347 | 0.9991 | [0.9983, 0.9996] | [0.9982, 1.0001] | PASS |
| mtp1-bf16,in=8192 | draft_prefill_ms (info) | 7 | 28.813 | 28.819 | 1.0001 | [0.9988, 1.0005] | [0.9991, 1.0010] | parity |
| mtp1-bf16,in=8192 | mtp_round_ms (info) | 7 | 15.792 | 15.803 | 0.9992 | [0.9990, 0.9995] | [0.9987, 0.9999] | PASS |
| mtp1-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=8192 | graph_captures (info) | 7 | 2.000 | 2.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=8192 | graph_replays (info) | 7 | 143.000 | 143.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | target_prefill_ms | 7 | 3724.585 | 3723.047 | 1.0003 | [0.9994, 1.0008] | [0.9993, 1.0009] | parity |
| mtp4-bf16,in=32767 | ttft_ms | 7 | 3724.585 | 3723.047 | 1.0003 | [0.9994, 1.0008] | [0.9993, 1.0009] | parity |
| mtp4-bf16,in=32767 | decode_tok_s | 7 | 174.600 | 174.308 | 1.0016 | [1.0014, 1.0018] | [1.0015, 1.0018] | PASS |
| mtp4-bf16,in=32767 | full_request_ms | 7 | 5315.957 | 5316.394 | 1.0000 | [0.9991, 1.0002] | [0.9991, 1.0004] | parity |
| mtp4-bf16,in=32767 | draft_prefill_ms (info) | 7 | 112.729 | 112.715 | 1.0003 | [1.0000, 1.0009] | [0.9999, 1.0008] | parity |
| mtp4-bf16,in=32767 | mtp_round_ms (info) | 7 | 20.734 | 20.773 | 0.9982 | [0.9980, 0.9984] | [0.9980, 0.9984] | PASS |
| mtp4-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | graph_captures (info) | 7 | 2.000 | 2.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=32767 | graph_replays (info) | 7 | 65.000 | 65.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | target_prefill_ms | 7 | 653.969 | 653.997 | 0.9998 | [0.9993, 1.0005] | [0.9993, 1.0004] | PASS |
| mtp4-bf16,in=8192 | ttft_ms | 7 | 653.969 | 653.997 | 0.9998 | [0.9993, 1.0005] | [0.9993, 1.0004] | PASS |
| mtp4-bf16,in=8192 | decode_tok_s | 7 | 142.556 | 142.148 | 1.0028 | [1.0023, 1.0029] | [1.0023, 1.0031] | PASS |
| mtp4-bf16,in=8192 | full_request_ms | 7 | 2573.854 | 2578.993 | 0.9983 | [0.9979, 0.9985] | [0.9977, 0.9986] | PASS |
| mtp4-bf16,in=8192 | draft_prefill_ms (info) | 7 | 28.853 | 28.845 | 1.0002 | [0.9979, 1.0033] | [0.9975, 1.0033] | parity |
| mtp4-bf16,in=8192 | mtp_round_ms (info) | 7 | 18.525 | 18.580 | 0.9972 | [0.9971, 0.9975] | [0.9969, 0.9976] | PASS |
| mtp4-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | graph_captures (info) | 7 | 4.000 | 4.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=8192 | graph_replays (info) | 7 | 92.000 | 92.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
