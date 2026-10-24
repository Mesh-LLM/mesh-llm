Historical-v1 timing boundaries retained. TTFT and full_request are not aligned end-to-end; see AUDIT.md finding 7.
Prompt identity is counts + rendered-text SHA, not server token-ID proof. A gate PASS is not full item-26 qualification.

| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| fastest,in=32767 | 7 | FAIL |  |
| fastest,in=8192 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| fastest,in=32767 | target_prefill_ms | 7 | 3129.306 | 2788.065 | 1.1225 | [1.1220, 1.1227] | [1.1219, 1.1228] | FAIL |
| fastest,in=32767 | ttft_ms | 7 | 3129.306 | 2799.844 | 1.1174 | [1.1172, 1.1179] | [1.1170, 1.1178] | FAIL |
| fastest,in=32767 | decode_tok_s | 7 | 179.385 | 232.509 | 0.7715 | [0.7713, 0.7716] | [0.7713, 0.7716] | FAIL |
| fastest,in=32767 | full_request_ms | 7 | 4550.967 | 3896.940 | 1.1676 | [1.1674, 1.1681] | [1.1674, 1.1680] | FAIL |
| fastest,in=32767 | draft_prefill_ms (info) | 0 | 115.682 | null | null | null | null | gap |
| fastest,in=32767 | mtp_round_ms (info) | 7 | 20.090 | 16.873 | 1.1908 | [1.1906, 1.1910] | [1.1906, 1.1910] | FAIL |
| fastest,in=32767 | peak_mem_mib (info) | 7 | 25065.000 | 23373.000 | 1.0724 | [1.0724, 1.0724] | [1.0724, 1.0724] | FAIL |
| fastest,in=32767 | graph_captures (info) | 0 | 5.000 | null | null | null | null | gap |
| fastest,in=32767 | graph_replays (info) | 0 | 66.000 | null | null | null | null | gap |
| fastest,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=8192 | target_prefill_ms | 7 | 636.046 | 575.173 | 1.1058 | [1.1050, 1.1068] | [1.1045, 1.1068] | FAIL |
| fastest,in=8192 | ttft_ms | 7 | 636.046 | 578.668 | 1.0993 | [1.0979, 1.0999] | [1.0976, 1.1001] | FAIL |
| fastest,in=8192 | decode_tok_s | 7 | 152.401 | 162.011 | 0.9407 | [0.9405, 0.9408] | [0.9405, 0.9409] | FAIL |
| fastest,in=8192 | full_request_ms | 7 | 2309.394 | 2152.815 | 1.0726 | [1.0722, 1.0730] | [1.0721, 1.0730] | FAIL |
| fastest,in=8192 | draft_prefill_ms (info) | 0 | 29.480 | null | null | null | null | gap |
| fastest,in=8192 | mtp_round_ms (info) | 7 | 18.469 | 16.395 | 1.1264 | [1.1263, 1.1266] | [1.1262, 1.1267] | FAIL |
| fastest,in=8192 | peak_mem_mib (info) | 7 | 24825.000 | 23373.000 | 1.0621 | [1.0621, 1.0621] | [1.0621, 1.0621] | FAIL |
| fastest,in=8192 | graph_captures (info) | 0 | 5.000 | null | null | null | null | gap |
| fastest,in=8192 | graph_replays (info) | 0 | 89.000 | null | null | null | null | gap |
| fastest,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
