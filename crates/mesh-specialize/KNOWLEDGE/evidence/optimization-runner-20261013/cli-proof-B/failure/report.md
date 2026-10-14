| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=106 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=106 | target_prefill_ms | 7 | 111.111 | 100.000 | 1.1111 | [1.1111, 1.1111] | [1.1111, 1.1111] | FAIL |
| mtp0-bf16,in=106 | ttft_ms | 7 | 111.111 | 100.000 | 1.1111 | [1.1111, 1.1111] | [1.1111, 1.1111] | FAIL |
| mtp0-bf16,in=106 | decode_tok_s | 7 | 90.000 | 100.000 | 0.9000 | [0.9000, 0.9000] | [0.9000, 0.9000] | FAIL |
| mtp0-bf16,in=106 | full_request_ms | 7 | 111.111 | 100.000 | 1.1111 | [1.1111, 1.1111] | [1.1111, 1.1111] | FAIL |
| mtp0-bf16,in=106 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=106 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=106 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=106 | graph_captures (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=106 | graph_replays (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=106 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=106 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=106 | sync_count (info) | 0 | null | null | null | null | null | n/a |
