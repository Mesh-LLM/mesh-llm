| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp0-bf16,in=32767 | 7 | parity |  |
| mtp0-bf16,in=512 | 7 | FAIL |  |
| mtp0-bf16,in=8192 | 7 | PASS |  |
| mtp4-bf16,in=8192 | 7 | parity |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp0-bf16,in=32767 | target_prefill_ms | 7 | 3385.341 | 3383.891 | 1.0000 | [0.9998, 1.0009] | [0.9997, 1.0007] | parity |
| mtp0-bf16,in=32767 | ttft_ms | 7 | 3385.341 | 3383.891 | 1.0000 | [0.9998, 1.0009] | [0.9997, 1.0007] | parity |
| mtp0-bf16,in=32767 | decode_tok_s | 7 | 68.784 | 67.916 | 1.0128 | [1.0126, 1.0131] | [1.0126, 1.0131] | PASS |
| mtp0-bf16,in=32767 | full_request_ms | 7 | 7092.602 | 7139.472 | 0.9933 | [0.9932, 0.9939] | [0.9931, 0.9938] | PASS |
| mtp0-bf16,in=32767 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | target_prefill_ms | 7 | 43.575 | 43.562 | 1.0003 | [1.0002, 1.0009] | [1.0001, 1.0009] | FAIL |
| mtp0-bf16,in=512 | ttft_ms | 7 | 43.575 | 43.562 | 1.0003 | [1.0002, 1.0009] | [1.0001, 1.0009] | FAIL |
| mtp0-bf16,in=512 | decode_tok_s | 7 | 76.430 | 75.387 | 1.0138 | [1.0137, 1.0139] | [1.0137, 1.0139] | PASS |
| mtp0-bf16,in=512 | full_request_ms | 7 | 3380.011 | 3426.186 | 0.9866 | [0.9865, 0.9866] | [0.9865, 0.9866] | PASS |
| mtp0-bf16,in=512 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | target_prefill_ms | 7 | 632.977 | 633.499 | 0.9996 | [0.9986, 1.0006] | [0.9983, 1.0010] | PASS |
| mtp0-bf16,in=8192 | ttft_ms | 7 | 632.977 | 633.499 | 0.9996 | [0.9986, 1.0006] | [0.9983, 1.0010] | PASS |
| mtp0-bf16,in=8192 | decode_tok_s | 7 | 73.704 | 72.699 | 1.0138 | [1.0137, 1.0139] | [1.0137, 1.0140] | PASS |
| mtp0-bf16,in=8192 | full_request_ms | 7 | 4093.174 | 4141.159 | 0.9883 | [0.9883, 0.9887] | [0.9882, 0.9886] | PASS |
| mtp0-bf16,in=8192 | draft_prefill_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | mtp_round_ms (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | graph_replays (info) | 7 | 255.000 | 255.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp0-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp0-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | target_prefill_ms | 7 | 635.669 | 635.769 | 0.9996 | [0.9994, 1.0002] | [0.9991, 1.0001] | PASS |
| mtp4-bf16,in=8192 | ttft_ms | 7 | 635.669 | 635.769 | 0.9996 | [0.9994, 1.0002] | [0.9991, 1.0001] | PASS |
| mtp4-bf16,in=8192 | decode_tok_s | 7 | 142.174 | 142.130 | 0.9999 | [0.9995, 1.0004] | [0.9996, 1.0005] | parity |
| mtp4-bf16,in=8192 | full_request_ms | 7 | 2558.898 | 2562.144 | 0.9997 | [0.9994, 1.0001] | [0.9989, 1.0004] | PASS |
| mtp4-bf16,in=8192 | draft_prefill_ms (info) | 7 | 29.241 | 29.048 | 0.9998 | [0.9991, 1.0069] | [0.9966, 1.0068] | PASS |
| mtp4-bf16,in=8192 | mtp_round_ms (info) | 7 | 18.572 | 18.575 | 1.0000 | [0.9996, 1.0004] | [0.9995, 1.0004] | PASS |
| mtp4-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | graph_captures (info) | 7 | 4.000 | 4.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=8192 | graph_replays (info) | 7 | 92.000 | 92.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
