| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp1-bf16,in=2048 | 7 | parity |  |
| mtp1-bf16,in=512 | 7 | parity |  |
| mtp4-bf16,in=2048 | 7 | parity |  |
| mtp4-bf16,in=512 | 7 | parity |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp1-bf16,in=2048 | target_prefill_ms | 7 | 142.284 | 142.414 | 0.9993 | [0.9990, 1.0001] | [0.9990, 1.0000] | PASS |
| mtp1-bf16,in=2048 | ttft_ms | 7 | 142.284 | 142.414 | 0.9993 | [0.9990, 1.0001] | [0.9990, 1.0000] | PASS |
| mtp1-bf16,in=2048 | decode_tok_s | 7 | 119.391 | 119.403 | 1.0000 | [0.9997, 1.0002] | [0.9808, 1.0471] | parity |
| mtp1-bf16,in=2048 | full_request_ms | 7 | 2409.714 | 2408.949 | 1.0003 | [1.0001, 1.0008] | [0.9601, 1.0179] | parity |
| mtp1-bf16,in=2048 | draft_prefill_ms (info) | 7 | 7.707 | 7.767 | 0.9941 | [0.9915, 0.9972] | [0.9918, 0.9975] | PASS |
| mtp1-bf16,in=2048 | mtp_round_ms (info) | 7 | 15.421 | 15.419 | 1.0000 | [0.9998, 1.0003] | [0.9549, 1.0197] | parity |
| mtp1-bf16,in=2048 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=2048 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=2048 | graph_replays (info) | 7 | 138.000 | 138.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=2048 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=2048 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=2048 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | target_prefill_ms | 7 | 43.748 | 43.713 | 1.0003 | [1.0002, 1.0006] | [0.9999, 1.0011] | parity |
| mtp1-bf16,in=512 | ttft_ms | 7 | 43.748 | 43.713 | 1.0003 | [1.0002, 1.0006] | [0.9999, 1.0011] | parity |
| mtp1-bf16,in=512 | decode_tok_s | 7 | 122.378 | 122.393 | 0.9998 | [0.9998, 0.9999] | [0.9998, 1.0001] | parity |
| mtp1-bf16,in=512 | full_request_ms | 7 | 2259.237 | 2258.248 | 1.0001 | [0.9998, 1.0023] | [0.9986, 1.0024] | parity |
| mtp1-bf16,in=512 | draft_prefill_ms (info) | 7 | 2.400 | 2.407 | 0.9978 | [0.9962, 0.9994] | [0.9962, 0.9993] | PASS |
| mtp1-bf16,in=512 | mtp_round_ms (info) | 7 | 15.192 | 15.190 | 1.0002 | [1.0001, 1.0002] | [0.9999, 1.0003] | parity |
| mtp1-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=512 | graph_replays (info) | 7 | 137.000 | 137.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | target_prefill_ms | 7 | 142.239 | 142.409 | 0.9997 | [0.9986, 1.0006] | [0.9988, 1.0004] | PASS |
| mtp4-bf16,in=2048 | ttft_ms | 7 | 142.239 | 142.409 | 0.9997 | [0.9986, 1.0006] | [0.9988, 1.0004] | PASS |
| mtp4-bf16,in=2048 | decode_tok_s | 7 | 202.924 | 202.844 | 1.0005 | [1.0004, 1.0007] | [1.0004, 1.0006] | PASS |
| mtp4-bf16,in=2048 | full_request_ms | 7 | 1530.540 | 1530.588 | 1.0002 | [0.9995, 1.0003] | [0.9996, 1.0007] | parity |
| mtp4-bf16,in=2048 | draft_prefill_ms (info) | 7 | 7.726 | 7.747 | 0.9975 | [0.9910, 0.9994] | [0.9911, 0.9997] | PASS |
| mtp4-bf16,in=2048 | mtp_round_ms (info) | 7 | 17.841 | 17.848 | 0.9995 | [0.9994, 0.9997] | [0.9994, 0.9996] | PASS |
| mtp4-bf16,in=2048 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | graph_captures (info) | 7 | 3.000 | 3.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=2048 | graph_replays (info) | 7 | 69.000 | 69.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=2048 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | target_prefill_ms | 7 | 43.729 | 43.747 | 1.0000 | [0.9993, 1.0003] | [0.9992, 1.0006] | parity |
| mtp4-bf16,in=512 | ttft_ms | 7 | 43.729 | 43.747 | 1.0000 | [0.9993, 1.0003] | [0.9992, 1.0006] | parity |
| mtp4-bf16,in=512 | decode_tok_s | 7 | 193.855 | 193.706 | 1.0008 | [1.0006, 1.0009] | [1.0005, 1.0010] | PASS |
| mtp4-bf16,in=512 | full_request_ms | 7 | 1490.494 | 1491.767 | 0.9994 | [0.9982, 0.9998] | [0.9976, 1.0002] | PASS |
| mtp4-bf16,in=512 | draft_prefill_ms (info) | 7 | 2.399 | 2.407 | 0.9964 | [0.9951, 0.9966] | [0.9947, 0.9977] | PASS |
| mtp4-bf16,in=512 | mtp_round_ms (info) | 7 | 17.507 | 17.520 | 0.9992 | [0.9991, 0.9994] | [0.9990, 0.9995] | PASS |
| mtp4-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | graph_captures (info) | 7 | 3.000 | 3.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | graph_replays (info) | 7 | 74.000 | 74.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
