| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp1-bf16,in=32767 | 7 | parity |  |
| mtp4-bf16,in=32767 | 7 | PASS |  |
| mtp4-bf16,in=8192 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp1-bf16,in=32767 | target_prefill_ms | 7 | 3394.396 | 3395.020 | 0.9999 | [0.9997, 1.0003] | [0.9996, 1.0003] | PASS |
| mtp1-bf16,in=32767 | ttft_ms | 7 | 3394.396 | 3395.020 | 0.9999 | [0.9997, 1.0003] | [0.9996, 1.0003] | PASS |
| mtp1-bf16,in=32767 | decode_tok_s | 7 | 109.335 | 109.397 | 0.9995 | [0.9994, 1.0000] | [0.9991, 1.0003] | parity |
| mtp1-bf16,in=32767 | full_request_ms | 7 | 5858.351 | 5860.032 | 1.0000 | [0.9994, 1.0005] | [0.9993, 1.0006] | parity |
| mtp1-bf16,in=32767 | draft_prefill_ms (info) | 7 | 113.004 | 112.969 | 1.0008 | [0.9998, 1.0024] | [0.9994, 1.0025] | parity |
| mtp1-bf16,in=32767 | mtp_round_ms (info) | 7 | 16.686 | 16.805 | 0.9929 | [0.9925, 0.9931] | [0.9921, 0.9934] | PASS |
| mtp1-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=32767 | graph_captures (info) | 7 | 2.000 | 2.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=32767 | graph_replays (info) | 7 | 132.000 | 131.000 | 1.0076 | [1.0076, 1.0076] | [1.0076, 1.0076] | info |
| mtp1-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | target_prefill_ms | 7 | 3393.762 | 3394.354 | 0.9997 | [0.9994, 1.0002] | [0.9990, 1.0005] | PASS |
| mtp4-bf16,in=32767 | ttft_ms | 7 | 3393.762 | 3394.354 | 0.9997 | [0.9994, 1.0002] | [0.9990, 1.0005] | PASS |
| mtp4-bf16,in=32767 | decode_tok_s | 7 | 185.326 | 174.246 | 1.0637 | [1.0632, 1.0646] | [1.0632, 1.0644] | PASS |
| mtp4-bf16,in=32767 | full_request_ms | 7 | 4902.210 | 4990.876 | 0.9817 | [0.9815, 0.9827] | [0.9813, 0.9827] | PASS |
| mtp4-bf16,in=32767 | draft_prefill_ms (info) | 7 | 112.989 | 113.062 | 0.9995 | [0.9987, 1.0006] | [0.9984, 1.0005] | PASS |
| mtp4-bf16,in=32767 | mtp_round_ms (info) | 7 | 19.733 | 20.773 | 0.9499 | [0.9489, 0.9502] | [0.9491, 0.9502] | PASS |
| mtp4-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | graph_captures (info) | 7 | 2.000 | 2.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=32767 | graph_replays (info) | 7 | 64.000 | 65.000 | 0.9846 | [0.9846, 0.9846] | [0.9846, 0.9846] | info |
| mtp4-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | target_prefill_ms | 7 | 635.614 | 635.254 | 1.0005 | [1.0003, 1.0009] | [1.0003, 1.0009] | FAIL |
| mtp4-bf16,in=8192 | ttft_ms | 7 | 635.614 | 635.254 | 1.0005 | [1.0003, 1.0009] | [1.0003, 1.0009] | FAIL |
| mtp4-bf16,in=8192 | decode_tok_s | 7 | 148.217 | 142.179 | 1.0425 | [1.0415, 1.0431] | [1.0407, 1.0435] | PASS |
| mtp4-bf16,in=8192 | full_request_ms | 7 | 2488.845 | 2561.595 | 0.9716 | [0.9706, 0.9762] | [0.9693, 0.9776] | PASS |
| mtp4-bf16,in=8192 | draft_prefill_ms (info) | 7 | 29.217 | 29.154 | 1.0032 | [1.0014, 1.0041] | [0.9934, 1.0248] | parity |
| mtp4-bf16,in=8192 | mtp_round_ms (info) | 7 | 18.185 | 18.573 | 0.9791 | [0.9786, 0.9801] | [0.9783, 0.9805] | PASS |
| mtp4-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | graph_captures (info) | 7 | 2.000 | 4.000 | 0.5000 | [0.5000, 0.5000] | [0.5000, 0.5000] | info |
| mtp4-bf16,in=8192 | graph_replays (info) | 7 | 92.000 | 92.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
