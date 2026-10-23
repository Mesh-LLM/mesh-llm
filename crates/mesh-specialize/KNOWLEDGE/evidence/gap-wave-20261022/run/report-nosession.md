Historical-v1 timing boundaries retained. TTFT and full_request are not aligned end-to-end; see AUDIT.md finding 7.
Prompt identity is counts + rendered-text SHA, not server token-ID proof. A gate PASS is not full item-26 qualification.

| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp4-bf16,in=512 | 7 | FAIL |  |
| mtp4-bf16,in=8192 | 7 | parity |  |
| mtp4-fp8,in=512 | 7 | FAIL |  |
| mtp4-fp8,in=8192 | 7 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp4-bf16,in=512 | target_prefill_ms | 7 | 43.781 | 43.581 | 1.0050 | [1.0041, 1.0059] | [1.0038, 1.0057] | FAIL |
| mtp4-bf16,in=512 | ttft_ms | 7 | 43.781 | 43.581 | 1.0050 | [1.0041, 1.0059] | [1.0038, 1.0057] | FAIL |
| mtp4-bf16,in=512 | decode_tok_s | 7 | 183.726 | 184.047 | 0.9980 | [0.9980, 0.9985] | [0.9972, 1.0003] | parity |
| mtp4-bf16,in=512 | full_request_ms | 7 | 1438.024 | 1560.107 | 0.9218 | [0.9211, 0.9222] | [0.9196, 0.9228] | PASS |
| mtp4-bf16,in=512 | draft_prefill_ms (info) | 7 | 3.174 | 2.404 | 1.3203 | [1.3169, 1.3211] | [1.3171, 1.3214] | FAIL |
| mtp4-bf16,in=512 | mtp_round_ms (info) | 7 | 17.753 | 17.732 | 1.0014 | [1.0009, 1.0015] | [0.9991, 1.0022] | parity |
| mtp4-bf16,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | graph_captures (info) | 7 | 3.000 | 3.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | graph_replays (info) | 7 | 77.000 | 77.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | target_prefill_ms | 7 | 634.830 | 634.715 | 1.0011 | [0.9999, 1.0020] | [1.0001, 1.0020] | parity |
| mtp4-bf16,in=8192 | ttft_ms | 7 | 634.830 | 634.715 | 1.0011 | [0.9999, 1.0020] | [1.0001, 1.0020] | parity |
| mtp4-bf16,in=8192 | decode_tok_s | 7 | 148.669 | 147.910 | 1.0051 | [1.0048, 1.0053] | [1.0049, 1.0053] | PASS |
| mtp4-bf16,in=8192 | full_request_ms | 7 | 2356.705 | 2489.527 | 0.9470 | [0.9462, 0.9472] | [0.9464, 0.9473] | PASS |
| mtp4-bf16,in=8192 | draft_prefill_ms (info) | 7 | 37.304 | 29.112 | 1.2802 | [1.2788, 1.2859] | [1.2771, 1.2862] | FAIL |
| mtp4-bf16,in=8192 | mtp_round_ms (info) | 7 | 18.852 | 18.832 | 1.0012 | [1.0010, 1.0013] | [1.0010, 1.0013] | FAIL |
| mtp4-bf16,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | graph_captures (info) | 7 | 3.000 | 3.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-bf16,in=8192 | graph_replays (info) | 7 | 87.000 | 88.000 | 0.9886 | [0.9886, 0.9886] | [0.9886, 0.9886] | info |
| mtp4-bf16,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-bf16,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=512 | target_prefill_ms | 7 | 45.956 | 44.009 | 1.0442 | [1.0438, 1.0447] | [1.0437, 1.0448] | FAIL |
| mtp4-fp8,in=512 | ttft_ms | 7 | 45.956 | 44.009 | 1.0442 | [1.0438, 1.0447] | [1.0437, 1.0448] | FAIL |
| mtp4-fp8,in=512 | decode_tok_s | 7 | 161.007 | 187.311 | 0.8597 | [0.8595, 0.8598] | [0.8594, 0.8598] | FAIL |
| mtp4-fp8,in=512 | full_request_ms | 7 | 1634.102 | 1479.629 | 1.1041 | [1.1037, 1.1045] | [1.1038, 1.1045] | FAIL |
| mtp4-fp8,in=512 | draft_prefill_ms (info) | 7 | 3.164 | 2.405 | 1.3158 | [1.3124, 1.3161] | [1.3125, 1.3173] | FAIL |
| mtp4-fp8,in=512 | mtp_round_ms (info) | 7 | 19.758 | 17.881 | 1.1048 | [1.1047, 1.1050] | [1.1046, 1.1051] | FAIL |
| mtp4-fp8,in=512 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=512 | graph_captures (info) | 7 | 3.000 | 2.000 | 1.5000 | [1.5000, 1.5000] | [1.5000, 1.5000] | info |
| mtp4-fp8,in=512 | graph_replays (info) | 7 | 79.000 | 76.000 | 1.0395 | [1.0395, 1.0395] | [1.0395, 1.0395] | info |
| mtp4-fp8,in=512 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=512 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=512 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | target_prefill_ms | 7 | 669.563 | 639.252 | 1.0473 | [1.0468, 1.0479] | [1.0466, 1.0484] | FAIL |
| mtp4-fp8,in=8192 | ttft_ms | 7 | 669.563 | 639.252 | 1.0473 | [1.0468, 1.0479] | [1.0466, 1.0484] | FAIL |
| mtp4-fp8,in=8192 | decode_tok_s | 7 | 124.438 | 160.624 | 0.7747 | [0.7745, 0.7750] | [0.7743, 0.7750] | FAIL |
| mtp4-fp8,in=8192 | full_request_ms | 7 | 2723.091 | 2300.512 | 1.1836 | [1.1829, 1.1838] | [1.1807, 1.1848] | FAIL |
| mtp4-fp8,in=8192 | draft_prefill_ms (info) | 7 | 37.401 | 29.055 | 1.2872 | [1.2823, 1.2915] | [1.2812, 1.2918] | FAIL |
| mtp4-fp8,in=8192 | mtp_round_ms (info) | 7 | 20.321 | 19.482 | 1.0433 | [1.0427, 1.0434] | [1.0427, 1.0437] | FAIL |
| mtp4-fp8,in=8192 | peak_mem_mib (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | graph_captures (info) | 7 | 2.000 | 2.000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] | info |
| mtp4-fp8,in=8192 | graph_replays (info) | 7 | 98.000 | 79.000 | 1.2405 | [1.2405, 1.2405] | [1.2405, 1.2405] | info |
| mtp4-fp8,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
