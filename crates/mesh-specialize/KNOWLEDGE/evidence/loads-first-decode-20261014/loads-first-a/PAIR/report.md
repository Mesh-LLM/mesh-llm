| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=512 | 7 | parity |  |
| mtp0-bf16,in=8192 | 7 | PASS |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=512 | target_prefill_ms | 7 | 43.736 | 43.728 | 1.0002 | [1.0000, 1.0006] | [0.9997, 1.0008] | parity |
| mtp0-bf16,in=512 | ttft_ms | 7 | 43.736 | 43.728 | 1.0002 | [1.0000, 1.0006] | [0.9997, 1.0008] | parity |
| mtp0-bf16,in=512 | decode_tok_s | 7 | 73.459 | 73.391 | 1.0009 | [1.0008, 1.0012] | [1.0008, 1.0012] | PASS |
| mtp0-bf16,in=512 | full_request_ms | 7 | 3522.870 | 3526.294 | 0.9992 | [0.9985, 0.9995] | [0.9986, 0.9994] | PASS |
| mtp0-bf16,in=512 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | target_prefill_ms | 7 | 650.877 | 651.041 | 1.0000 | [0.9987, 1.0003] | [0.9990, 1.0005] | PASS |
| mtp0-bf16,in=8192 | ttft_ms | 7 | 650.877 | 651.041 | 1.0000 | [0.9987, 1.0003] | [0.9990, 1.0005] | PASS |
| mtp0-bf16,in=8192 | decode_tok_s | 7 | 70.511 | 70.448 | 1.0009 | [1.0007, 1.0011] | [1.0007, 1.0011] | PASS |
| mtp0-bf16,in=8192 | full_request_ms | 7 | 4275.737 | 4279.142 | 0.9991 | [0.9990, 0.9997] | [0.9988, 0.9996] | PASS |
| mtp0-bf16,in=8192 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
