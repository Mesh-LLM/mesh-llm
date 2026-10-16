| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=32767 | 7 | parity |  |
| mtp0-bf16,in=8192 | 7 | PASS |  |
| mtp4-bf16,in=32767 | 7 | parity |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=32767 | target_prefill_ms | 7 | 3386.661 | 3708.856 | 0.9128 | [0.9117, 0.9136] | [0.9116, 0.9138] | PASS |
| mtp0-bf16,in=32767 | ttft_ms | 7 | 3386.661 | 3708.856 | 0.9128 | [0.9117, 0.9136] | [0.9116, 0.9138] | PASS |
| mtp0-bf16,in=32767 | decode_tok_s | 7 | 61.545 | 61.568 | 0.9999 | [0.9996, 1.0002] | [0.9995, 1.0001] | parity |
| mtp0-bf16,in=32767 | full_request_ms | 7 | 7534.807 | 7859.369 | 0.9590 | [0.9584, 0.9592] | [0.9584, 0.9594] | PASS |
| mtp0-bf16,in=32767 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | target_prefill_ms | 7 | 633.720 | 651.868 | 0.9725 | [0.9722, 0.9734] | [0.9718, 0.9733] | PASS |
| mtp0-bf16,in=8192 | ttft_ms | 7 | 633.720 | 651.868 | 0.9725 | [0.9722, 0.9734] | [0.9718, 0.9733] | PASS |
| mtp0-bf16,in=8192 | decode_tok_s | 7 | 70.674 | 70.664 | 1.0002 | [1.0001, 1.0002] | [1.0001, 1.0002] | PASS |
| mtp0-bf16,in=8192 | full_request_ms | 7 | 4247.721 | 4266.307 | 0.9956 | [0.9956, 0.9960] | [0.9953, 0.9965] | PASS |
| mtp0-bf16,in=8192 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | target_prefill_ms | 7 | 3398.036 | 3721.048 | 0.9128 | [0.9125, 0.9135] | [0.9121, 0.9135] | PASS |
| mtp4-bf16,in=32767 | ttft_ms | 7 | 3398.036 | 3721.048 | 0.9128 | [0.9125, 0.9135] | [0.9121, 0.9135] | PASS |
| mtp4-bf16,in=32767 | decode_tok_s | 7 | 174.267 | 174.254 | 0.9998 | [0.9995, 1.0001] | [0.9995, 1.0001] | parity |
| mtp4-bf16,in=32767 | full_request_ms | 7 | 4991.871 | 5317.804 | 0.9392 | [0.9387, 0.9393] | [0.9385, 0.9395] | PASS |
| mtp4-bf16,in=32767 | draft_prefill_ms (info) | 7 | 113.003 | 112.698 | 1.0027 | [1.0023, 1.0031] | [1.0022, 1.0033] | FAIL |
| mtp4-bf16,in=32767 | mtp_round_ms (info) | 7 | 20.773 | 20.779 | 1.0001 | [0.9997, 1.0003] | [0.9997, 1.0004] | parity |
| mtp4-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | graph_captures (info) | 7 | 2.000 | 2.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=32767 | graph_replays (info) | 7 | 65.000 | 65.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
