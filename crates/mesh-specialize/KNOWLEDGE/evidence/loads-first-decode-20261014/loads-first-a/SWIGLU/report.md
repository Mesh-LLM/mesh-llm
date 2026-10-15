| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=512 | 7 | PASS |  |
| mtp0-bf16,in=8192 | 7 | PASS |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=512 | target_prefill_ms | 7 | 43.706 | 43.724 | 0.9996 | [0.9989, 1.0004] | [0.9983, 1.0010] | PASS |
| mtp0-bf16,in=512 | ttft_ms | 7 | 43.706 | 43.724 | 0.9996 | [0.9989, 1.0004] | [0.9983, 1.0010] | PASS |
| mtp0-bf16,in=512 | decode_tok_s | 7 | 73.549 | 73.390 | 1.0022 | [1.0020, 1.0022] | [1.0020, 1.0023] | PASS |
| mtp0-bf16,in=512 | full_request_ms | 7 | 3518.528 | 3526.288 | 0.9978 | [0.9978, 0.9981] | [0.9977, 0.9981] | PASS |
| mtp0-bf16,in=512 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | target_prefill_ms | 7 | 651.018 | 651.271 | 0.9996 | [0.9985, 1.0001] | [0.9988, 1.0002] | PASS |
| mtp0-bf16,in=8192 | ttft_ms | 7 | 651.018 | 651.271 | 0.9996 | [0.9985, 1.0001] | [0.9988, 1.0002] | PASS |
| mtp0-bf16,in=8192 | decode_tok_s | 7 | 70.584 | 70.449 | 1.0020 | [1.0019, 1.0021] | [1.0019, 1.0021] | PASS |
| mtp0-bf16,in=8192 | full_request_ms | 7 | 4271.451 | 4278.499 | 0.9981 | [0.9981, 0.9985] | [0.9980, 0.9985] | PASS |
| mtp0-bf16,in=8192 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
