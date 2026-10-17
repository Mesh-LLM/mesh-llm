Both sides OUR runtime. stats side ninfer=baseline, ours=candidate. No NInfer comparison.
Historical ttft_ms is target prefill first-token timing, NOT aligned request TTFT. full_request_ms is same-engine sequence wall, excluding load and memory sampling.
Committed output is a separate diagnostic metric, not accepted by historical report_gate. No supported gain for noisy/parity CIs. No phase-movement claim.
Normal plan exactly 116 calls. Per call 900 seconds. Total deadline 12 hours. GPU0 only.

Historical-v1 timing boundaries retained. TTFT and full_request are not aligned end-to-end; see AUDIT.md finding 7.
Prompt identity is counts + rendered-text SHA, not server token-ID proof. A gate PASS is not full item-26 qualification.

| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp1-bf16,in=2048 | 7 | parity |  |
| mtp1-bf16,in=512 | 7 | parity |  |
| mtp4-bf16,in=2048 | 7 | parity |  |
| mtp4-bf16,in=512 | 7 | parity |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp1-bf16,in=2048 | target_prefill_ms | 7 | 140.527 | 140.622 | 0.9993 | [0.9992, 0.9999] | [0.9990, 1.0001] | PASS |
| mtp1-bf16,in=2048 | ttft_ms | 7 | 140.527 | 140.622 | 0.9993 | [0.9992, 0.9999] | [0.9990, 1.0001] | PASS |
| mtp1-bf16,in=2048 | decode_tok_s | 7 | 119.386 | 119.383 | 1.0000 | [1.0000, 1.0001] | [0.9999, 1.0001] | PASS |
| mtp1-bf16,in=2048 | full_request_ms | 7 | 2408.647 | 2407.871 | 1.0001 | [0.9996, 1.0009] | [0.9996, 1.0007] | parity |
| mtp1-bf16,in=2048 | draft_prefill_ms (info) | 7 | 7.720 | 7.745 | 0.9980 | [0.9948, 1.0009] | [0.9947, 1.0010] | PASS |
| mtp1-bf16,in=2048 | mtp_round_ms (info) | 7 | 15.422 | 15.422 | 1.0000 | [0.9999, 1.0000] | [0.9999, 1.0001] | PASS |
| mtp1-bf16,in=2048 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=2048 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=2048 | graph_replays (info) | 7 | 138.000 | 138.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=2048 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=2048 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=2048 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | target_prefill_ms | 7 | 43.600 | 43.611 | 0.9998 | [0.9995, 1.0004] | [0.9994, 1.0004] | PASS |
| mtp1-bf16,in=512 | ttft_ms | 7 | 43.600 | 43.611 | 0.9998 | [0.9995, 1.0004] | [0.9994, 1.0004] | PASS |
| mtp1-bf16,in=512 | decode_tok_s | 7 | 122.365 | 122.372 | 1.0000 | [0.9997, 1.0000] | [0.9998, 1.0001] | parity |
| mtp1-bf16,in=512 | full_request_ms | 7 | 2258.012 | 2258.280 | 1.0001 | [0.9998, 1.0015] | [0.9993, 1.0013] | parity |
| mtp1-bf16,in=512 | draft_prefill_ms (info) | 7 | 2.407 | 2.402 | 1.0006 | [0.9996, 1.0029] | [0.9988, 1.0026] | parity |
| mtp1-bf16,in=512 | mtp_round_ms (info) | 7 | 15.194 | 15.193 | 1.0000 | [1.0000, 1.0003] | [0.9999, 1.0002] | parity |
| mtp1-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | graph_captures (info) | 7 | 1.000 | 1.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=512 | graph_replays (info) | 7 | 137.000 | 137.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp1-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp1-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | target_prefill_ms | 7 | 140.643 | 140.653 | 1.0003 | [0.9995, 1.0013] | [0.9996, 1.0012] | parity |
| mtp4-bf16,in=2048 | ttft_ms | 7 | 140.643 | 140.653 | 1.0003 | [0.9995, 1.0013] | [0.9996, 1.0012] | parity |
| mtp4-bf16,in=2048 | decode_tok_s | 7 | 202.875 | 202.891 | 0.9999 | [0.9994, 1.0003] | [0.9995, 1.0002] | parity |
| mtp4-bf16,in=2048 | full_request_ms | 7 | 1527.995 | 1527.885 | 1.0002 | [0.9998, 1.0004] | [0.9997, 1.0008] | parity |
| mtp4-bf16,in=2048 | draft_prefill_ms (info) | 7 | 7.746 | 7.719 | 1.0017 | [1.0012, 1.0074] | [0.9974, 1.0082] | parity |
| mtp4-bf16,in=2048 | mtp_round_ms (info) | 7 | 17.846 | 17.845 | 1.0001 | [0.9997, 1.0006] | [0.9998, 1.0005] | parity |
| mtp4-bf16,in=2048 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | graph_captures (info) | 7 | 3.000 | 3.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=2048 | graph_replays (info) | 7 | 69.000 | 69.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=2048 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=2048 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | target_prefill_ms | 7 | 43.584 | 43.595 | 0.9996 | [0.9995, 1.0004] | [0.9993, 1.0005] | PASS |
| mtp4-bf16,in=512 | ttft_ms | 7 | 43.584 | 43.595 | 0.9996 | [0.9995, 1.0004] | [0.9993, 1.0005] | PASS |
| mtp4-bf16,in=512 | decode_tok_s | 7 | 193.750 | 193.763 | 0.9999 | [0.9998, 1.0003] | [0.9996, 1.0003] | parity |
| mtp4-bf16,in=512 | full_request_ms | 7 | 1490.714 | 1490.303 | 1.0008 | [1.0001, 1.0030] | [0.9998, 1.0028] | parity |
| mtp4-bf16,in=512 | draft_prefill_ms (info) | 7 | 2.406 | 2.404 | 1.0010 | [1.0004, 1.0012] | [0.9997, 1.0024] | parity |
| mtp4-bf16,in=512 | mtp_round_ms (info) | 7 | 17.516 | 17.515 | 1.0001 | [0.9997, 1.0002] | [0.9997, 1.0004] | parity |
| mtp4-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | graph_captures (info) | 7 | 3.000 | 3.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | graph_replays (info) | 7 | 74.000 | 74.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
