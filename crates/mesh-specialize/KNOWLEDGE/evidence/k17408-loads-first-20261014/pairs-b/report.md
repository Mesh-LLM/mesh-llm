| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=2048 | 7 | FAIL |  |
| mtp0-bf16,in=512 | 7 | FAIL |  |
| mtp4-bf16,in=512 | 7 | parity |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=2048 | target_prefill_ms | 7 | 142.470 | 142.525 | 1.0000 | [0.9988, 1.0014] | [0.9989, 1.0012] | PASS |
| mtp0-bf16,in=2048 | ttft_ms | 7 | 142.470 | 142.525 | 1.0000 | [0.9988, 1.0014] | [0.9989, 1.0012] | PASS |
| mtp0-bf16,in=2048 | decode_tok_s | 7 | 73.511 | 73.565 | 0.9993 | [0.9992, 0.9994] | [0.9992, 0.9994] | FAIL |
| mtp0-bf16,in=2048 | full_request_ms | 7 | 3616.495 | 3614.133 | 1.0007 | [1.0005, 1.0008] | [1.0005, 1.0009] | FAIL |
| mtp0-bf16,in=2048 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=2048 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=2048 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=2048 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=2048 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=2048 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=2048 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=2048 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | target_prefill_ms | 7 | 43.645 | 43.644 | 1.0000 | [0.9998, 1.0001] | [0.9997, 1.0003] | parity |
| mtp0-bf16,in=512 | ttft_ms | 7 | 43.645 | 43.644 | 1.0000 | [0.9998, 1.0001] | [0.9997, 1.0003] | parity |
| mtp0-bf16,in=512 | decode_tok_s | 7 | 73.978 | 74.020 | 0.9994 | [0.9993, 0.9995] | [0.9993, 0.9995] | FAIL |
| mtp0-bf16,in=512 | full_request_ms | 7 | 3496.194 | 3493.591 | 1.0007 | [1.0005, 1.0008] | [1.0005, 1.0009] | FAIL |
| mtp0-bf16,in=512 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | target_prefill_ms | 7 | 43.676 | 43.670 | 1.0002 | [0.9999, 1.0005] | [0.9999, 1.0006] | parity |
| mtp4-bf16,in=512 | ttft_ms | 7 | 43.676 | 43.670 | 1.0002 | [0.9999, 1.0005] | [0.9999, 1.0006] | parity |
| mtp4-bf16,in=512 | decode_tok_s | 7 | 195.037 | 195.049 | 1.0000 | [0.9998, 1.0001] | [0.9997, 1.0002] | parity |
| mtp4-bf16,in=512 | full_request_ms | 7 | 1360.386 | 1360.280 | 1.0001 | [1.0000, 1.0002] | [0.9999, 1.0003] | parity |
| mtp4-bf16,in=512 | draft_prefill_ms (info) | 7 | 2.392 | 2.393 | 0.9998 | [0.9986, 1.0005] | [0.9975, 1.0008] | PASS |
| mtp4-bf16,in=512 | mtp_round_ms (info) | 7 | 17.401 | 17.400 | 1.0000 | [1.0000, 1.0002] | [0.9998, 1.0003] | parity |
| mtp4-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | graph_captures (info) | 7 | 3.000 | 3.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | graph_replays (info) | 7 | 74.000 | 74.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
