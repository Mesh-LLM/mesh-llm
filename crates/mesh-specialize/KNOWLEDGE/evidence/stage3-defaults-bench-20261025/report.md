Historical-v1 timing boundaries retained. TTFT and full_request are not aligned end-to-end; see AUDIT.md finding 7.
Prompt identity is counts + rendered-text SHA, not server token-ID proof. A gate PASS is not full item-26 qualification.

| Cell | Pairs | Verdict | Note |
|---|---:|---|---|
| mtp4-fp8,in=32767 | 3 | FAIL |  |
| mtp4-fp8,in=8192 | 3 | FAIL |  |

| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| mtp4-fp8,in=32767 | target_prefill_ms | 3 | 3002.134 | 2788.578 | 1.0757 | [1.0744, 1.0782] | [1.0713, 1.0808] | FAIL |
| mtp4-fp8,in=32767 | ttft_ms | 3 | 3002.134 | 2804.021 | 1.0700 | [1.0697, 1.0728] | [1.0667, 1.0750] | FAIL |
| mtp4-fp8,in=32767 | decode_tok_s | 3 | 198.477 | 208.648 | 0.9514 | [0.9512, 0.9515] | [0.9510, 0.9517] | FAIL |
| mtp4-fp8,in=32767 | full_request_ms | 3 | 4357.598 | 4026.592 | 1.0817 | [1.0814, 1.0836] | [1.0792, 1.0852] | FAIL |
| mtp4-fp8,in=32767 | draft_prefill_ms (info) | 0 | 115.747 | null | null | null | null | gap |
| mtp4-fp8,in=32767 | mtp_round_ms (info) | 3 | 17.711 | 19.096 | 0.9274 | [0.9273, 0.9275] | [0.9272, 0.9276] | PASS |
| mtp4-fp8,in=32767 | peak_mem_mib (info) | 3 | 24975.000 | 31085.000 | 0.8034 | [0.8034, 0.8035] | [0.8034, 0.8036] | PASS |
| mtp4-fp8,in=32767 | graph_captures (info) | 0 | 3.000 | null | null | null | null | gap |
| mtp4-fp8,in=32767 | graph_replays (info) | 0 | 65.000 | null | null | null | null | gap |
| mtp4-fp8,in=32767 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=32767 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=32767 | sync_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | target_prefill_ms | 3 | 609.626 | 574.325 | 1.0615 | [1.0597, 1.0631] | [1.0572, 1.0657] | FAIL |
| mtp4-fp8,in=8192 | ttft_ms | 3 | 609.626 | 577.809 | 1.0551 | [1.0551, 1.0566] | [1.0533, 1.0578] | FAIL |
| mtp4-fp8,in=8192 | decode_tok_s | 3 | 163.027 | 143.987 | 1.1322 | [1.1158, 1.1331] | [1.1031, 1.1515] | PASS |
| mtp4-fp8,in=8192 | full_request_ms | 3 | 2243.953 | 2349.304 | 0.9565 | [0.9552, 0.9660] | [0.9446, 0.9740] | PASS |
| mtp4-fp8,in=8192 | draft_prefill_ms (info) | 0 | 29.335 | null | null | null | null | gap |
| mtp4-fp8,in=8192 | mtp_round_ms (info) | 3 | 17.054 | 18.840 | 0.9052 | [0.9045, 0.9184] | [0.8901, 0.9289] | PASS |
| mtp4-fp8,in=8192 | peak_mem_mib (info) | 3 | 24733.000 | 31085.000 | 0.7957 | [0.7957, 0.7957] | [0.7957, 0.7957] | PASS |
| mtp4-fp8,in=8192 | graph_captures (info) | 0 | 2.000 | null | null | null | null | gap |
| mtp4-fp8,in=8192 | graph_replays (info) | 0 | 89.000 | null | null | null | null | gap |
| mtp4-fp8,in=8192 | alloc_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | transfer_count (info) | 0 | null | null | null | null | null | n/a |
| mtp4-fp8,in=8192 | sync_count (info) | 0 | null | null | null | null | null | n/a |
