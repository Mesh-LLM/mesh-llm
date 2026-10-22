Historical-v1 timing boundaries retained. TTFT and full_request are not aligned end-to-end; see AUDIT.md finding 7.
Prompt identity is counts + rendered-text SHA, not server token-ID proof. A gate PASS is not full item-26 qualification.

| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp4-fp8,in=32767 | 7 | FAIL |  |
| mtp4-fp8,in=8192 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp4-fp8,in=32767 | target_prefill_ms | 7 | 7267.092 | 3445.425 | 2.1099 | [2.1065, 2.1107] | [2.1071, 2.1114] | FAIL |
| mtp4-fp8,in=32767 | ttft_ms | 7 | 7267.092 | 3445.425 | 2.1099 | [2.1065, 2.1107] | [2.1071, 2.1114] | FAIL |
| mtp4-fp8,in=32767 | decode_tok_s | 7 | 149.348 | 149.247 | 1.0007 | [1.0005, 1.0010] | [1.0003, 1.0012] | PASS |
| mtp4-fp8,in=32767 | full_request_ms | 7 | 8981.471 | 5160.069 | 1.7406 | [1.7390, 1.7412] | [1.7392, 1.7416] | FAIL |
| mtp4-fp8,in=32767 | draft_prefill_ms (info) | 7 | 112.587 | 114.288 | 0.9849 | [0.9844, 0.9855] | [0.9841, 0.9865] | PASS |
| mtp4-fp8,in=32767 | mtp_round_ms (info) | 7 | 23.803 | 23.794 | 1.0003 | [1.0000, 1.0006] | [0.9998, 1.0007] | parity |
| mtp4-fp8,in=32767 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=32767 | graph_captures (info) | 7 | 5.000 | 5.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-fp8,in=32767 | graph_replays (info) | 7 | 68.000 | 68.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-fp8,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | target_prefill_ms | 7 | 836.313 | 644.086 | 1.2979 | [1.2973, 1.2999] | [1.2961, 1.2999] | FAIL |
| mtp4-fp8,in=8192 | ttft_ms | 7 | 836.313 | 644.086 | 1.2979 | [1.2973, 1.2999] | [1.2961, 1.2999] | FAIL |
| mtp4-fp8,in=8192 | decode_tok_s | 7 | 160.721 | 160.660 | 1.0004 | [0.9997, 1.0011] | [0.9998, 1.0011] | PASS |
| mtp4-fp8,in=8192 | full_request_ms | 7 | 2429.636 | 2238.367 | 1.0854 | [1.0851, 1.0860] | [1.0848, 1.0862] | FAIL |
| mtp4-fp8,in=8192 | draft_prefill_ms (info) | 7 | 28.509 | 29.461 | 0.9685 | [0.9677, 0.9696] | [0.9669, 0.9696] | PASS |
| mtp4-fp8,in=8192 | mtp_round_ms (info) | 7 | 19.476 | 19.472 | 1.0002 | [0.9995, 1.0009] | [0.9995, 1.0008] | parity |
| mtp4-fp8,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | graph_captures (info) | 7 | 5.000 | 5.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-fp8,in=8192 | graph_replays (info) | 7 | 80.000 | 80.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-fp8,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
