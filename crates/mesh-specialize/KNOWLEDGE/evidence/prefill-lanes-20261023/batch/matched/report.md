Historical-v1 timing boundaries retained. TTFT and full_request are not aligned end-to-end; see AUDIT.md finding 7.
Prompt identity is counts + rendered-text SHA, not server token-ID proof. A gate PASS is not full item-26 qualification.

| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| fastest,in=32767 | 7 | FAIL |  |
| fastest,in=8192 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| fastest,in=32767 | target_prefill_ms | 7 | 3148.470 | 2783.435 | 1.1309 | [1.1300, 1.1316] | [1.1298, 1.1324] | FAIL |
| fastest,in=32767 | ttft_ms | 7 | 3148.470 | 2799.983 | 1.1258 | [1.1245, 1.1262] | [1.1240, 1.1274] | FAIL |
| fastest,in=32767 | decode_tok_s | 7 | 179.413 | 232.502 | 0.7718 | [0.7716, 0.7718] | [0.7716, 0.7718] | FAIL |
| fastest,in=32767 | full_request_ms | 7 | 4569.906 | 3897.184 | 1.1737 | [1.1726, 1.1739] | [1.1722, 1.1748] | FAIL |
| fastest,in=32767 | draft_prefill_ms (info) | 0 | 115.489 | null | null | null | null | gap |
| fastest,in=32767 | mtp_round_ms (info) | 7 | 20.089 | 16.873 | 1.1905 | [1.1903, 1.1905] | [1.1903, 1.1906] | FAIL |
| fastest,in=32767 | peak_mem_mib (info) | 7 | 25065.000 | 23373.000 | 1.0724 | [1.0724, 1.0724] | [1.0724, 1.0724] | FAIL |
| fastest,in=32767 | graph_captures (info) | 0 | 5.000 | null | null | null | null | gap |
| fastest,in=32767 | graph_replays (info) | 0 | 66.000 | null | null | null | null | gap |
| fastest,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=8192 | target_prefill_ms | 7 | 641.375 | 574.722 | 1.1162 | [1.1147, 1.1190] | [1.1144, 1.1185] | FAIL |
| fastest,in=8192 | ttft_ms | 7 | 641.375 | 578.373 | 1.1094 | [1.1078, 1.1105] | [1.1077, 1.1106] | FAIL |
| fastest,in=8192 | decode_tok_s | 7 | 152.435 | 162.026 | 0.9409 | [0.9407, 0.9410] | [0.9405, 0.9410] | FAIL |
| fastest,in=8192 | full_request_ms | 7 | 2314.406 | 2152.802 | 1.0753 | [1.0748, 1.0757] | [1.0748, 1.0757] | FAIL |
| fastest,in=8192 | draft_prefill_ms (info) | 0 | 29.452 | null | null | null | null | gap |
| fastest,in=8192 | mtp_round_ms (info) | 7 | 18.465 | 16.394 | 1.1263 | [1.1261, 1.1265] | [1.1261, 1.1266] | FAIL |
| fastest,in=8192 | peak_mem_mib (info) | 7 | 24825.000 | 23373.000 | 1.0621 | [1.0621, 1.0621] | [1.0621, 1.0621] | FAIL |
| fastest,in=8192 | graph_captures (info) | 0 | 5.000 | null | null | null | null | gap |
| fastest,in=8192 | graph_replays (info) | 0 | 89.000 | null | null | null | null | gap |
| fastest,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| fastest,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
