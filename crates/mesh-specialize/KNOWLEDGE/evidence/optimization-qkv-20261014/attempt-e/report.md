| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=32767 | 7 | FAIL |  |
| mtp0-bf16,in=512 | 7 | parity |  |
| mtp0-bf16,in=8192 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=32767 | target_prefill_ms | 7 | 3745.592 | 3711.069 | 1.0088 | [1.0084, 1.0095] | [1.0083, 1.0095] | FAIL |
| mtp0-bf16,in=32767 | ttft_ms | 7 | 3745.592 | 3711.069 | 1.0088 | [1.0084, 1.0095] | [1.0083, 1.0095] | FAIL |
| mtp0-bf16,in=32767 | decode_tok_s | 7 | 61.423 | 61.428 | 0.9999 | [0.9998, 1.0000] | [0.9998, 1.0001] | parity |
| mtp0-bf16,in=32767 | full_request_ms | 7 | 7903.692 | 7869.447 | 1.0043 | [1.0039, 1.0046] | [1.0039, 1.0045] | FAIL |
| mtp0-bf16,in=32767 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | target_prefill_ms | 7 | 42.857 | 43.707 | 0.9807 | [0.9800, 0.9811] | [0.9794, 0.9818] | PASS |
| mtp0-bf16,in=512 | ttft_ms | 7 | 42.857 | 43.707 | 0.9807 | [0.9800, 0.9811] | [0.9794, 0.9818] | PASS |
| mtp0-bf16,in=512 | decode_tok_s | 7 | 73.394 | 73.398 | 1.0000 | [0.9999, 1.0000] | [0.9999, 1.0001] | parity |
| mtp0-bf16,in=512 | full_request_ms | 7 | 3523.590 | 3524.717 | 0.9998 | [0.9995, 0.9999] | [0.9996, 0.9999] | PASS |
| mtp0-bf16,in=512 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | target_prefill_ms | 7 | 660.300 | 651.143 | 1.0138 | [1.0135, 1.0146] | [1.0134, 1.0144] | FAIL |
| mtp0-bf16,in=8192 | ttft_ms | 7 | 660.300 | 651.143 | 1.0138 | [1.0135, 1.0146] | [1.0134, 1.0144] | FAIL |
| mtp0-bf16,in=8192 | decode_tok_s | 7 | 70.451 | 70.452 | 0.9999 | [0.9999, 1.0001] | [0.9999, 1.0001] | parity |
| mtp0-bf16,in=8192 | full_request_ms | 7 | 4286.249 | 4277.336 | 1.0021 | [1.0020, 1.0023] | [1.0019, 1.0024] | FAIL |
| mtp0-bf16,in=8192 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
