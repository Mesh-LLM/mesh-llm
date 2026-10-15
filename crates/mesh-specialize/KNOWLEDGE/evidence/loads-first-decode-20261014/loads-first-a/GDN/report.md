| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=512 | 7 | FAIL |  |
| mtp0-bf16,in=8192 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=512 | target_prefill_ms | 7 | 43.724 | 43.723 | 1.0001 | [0.9991, 1.0007] | [0.9991, 1.0011] | parity |
| mtp0-bf16,in=512 | ttft_ms | 7 | 43.724 | 43.723 | 1.0001 | [0.9991, 1.0007] | [0.9991, 1.0011] | parity |
| mtp0-bf16,in=512 | decode_tok_s | 7 | 72.553 | 73.383 | 0.9888 | [0.9885, 0.9890] | [0.9885, 0.9890] | FAIL |
| mtp0-bf16,in=512 | full_request_ms | 7 | 3565.352 | 3526.037 | 1.0111 | [1.0106, 1.0115] | [1.0104, 1.0122] | FAIL |
| mtp0-bf16,in=512 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | target_prefill_ms | 7 | 650.930 | 651.158 | 0.9996 | [0.9993, 1.0005] | [0.9992, 1.0004] | PASS |
| mtp0-bf16,in=8192 | ttft_ms | 7 | 650.930 | 651.158 | 0.9996 | [0.9993, 1.0005] | [0.9992, 1.0004] | PASS |
| mtp0-bf16,in=8192 | decode_tok_s | 7 | 69.699 | 70.445 | 0.9895 | [0.9894, 0.9895] | [0.9894, 0.9895] | FAIL |
| mtp0-bf16,in=8192 | full_request_ms | 7 | 4317.349 | 4278.788 | 1.0089 | [1.0088, 1.0092] | [1.0088, 1.0092] | FAIL |
| mtp0-bf16,in=8192 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
