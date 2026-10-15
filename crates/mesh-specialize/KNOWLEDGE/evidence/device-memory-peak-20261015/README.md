# Item 21: device-memory peak

Carrack GPU high-water measurements cover all 12 combinations of MTP off/1/4, BF16/FP8 KV, and 8192/32767 input tokens. Each process ran in a fresh configuration; the counter high-water categories are independent peaks. `peak.md` contains the measured table, and `peak.json` plus raw reports retain reset points and run data.

| Mode | KV | Input | target_kv | draft_kv | arena | pool_parked | other | weights | total | NVIDIA max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off | bf16 | 8192 | 2560.00 | 0.00 | 619.02 | 21.13 | 162.94 | 19431.76 | 22773.73 | 23723 |
| off | bf16 | 32767 | 2560.00 | 0.00 | 619.02 | 21.13 | 162.94 | 19431.76 | 22773.73 | 23723 |
| off | fp8 | 8192 | 1471.62 | 0.00 | 635.09 | 38.82 | 162.94 | 19431.76 | 21701.42 | 22651 |
| off | fp8 | 32767 | 1471.62 | 0.00 | 635.09 | 38.82 | 162.94 | 19431.76 | 21701.42 | 22651 |
| mtp1 | bf16 | 8192 | 2560.00 | 160.00 | 619.02 | 570.75 | 650.82 | 20203.12 | 24496.44 | 25459 |
| mtp1 | bf16 | 32767 | 2560.00 | 160.00 | 619.02 | 570.62 | 890.81 | 20203.12 | 24736.30 | 25699 |
| mtp1 | fp8 | 8192 | 1471.62 | 160.00 | 635.09 | 588.44 | 650.82 | 20203.12 | 23424.12 | 24389 |
| mtp1 | fp8 | 32767 | 1471.62 | 160.00 | 635.09 | 588.31 | 890.81 | 20203.12 | 23663.98 | 24629 |
| mtp4 | bf16 | 8192 | 2560.00 | 160.00 | 619.02 | 598.67 | 650.82 | 20203.12 | 24524.35 | 25497 |
| mtp4 | bf16 | 32767 | 2560.00 | 160.00 | 619.02 | 598.54 | 890.81 | 20203.12 | 24764.21 | 25733 |
| mtp4 | fp8 | 8192 | 1471.62 | 160.00 | 635.09 | 616.36 | 650.82 | 20203.12 | 23452.04 | 24433 |
| mtp4 | fp8 | 32767 | 1471.62 | 160.00 | 635.09 | 616.23 | 890.81 | 20203.12 | 23691.90 | 24663 |

FP8 KV reduces target KV by 1088 MiB. MTP adds 160 MiB draft KV, roughly 550–600 MiB parked pool, 488–728 MiB other, and 771 MiB weights. NVIDIA sampled max is 949–981 MiB above the sum; this is context overhead, not measured by the counters.

The console's initial EXIT=1 was an extraction-runner bug: it expected `after_weights_loaded` for MTP, which correctly resets at `after_native_mtp_loaded`. Corrected extraction validation passed without rerunning the 12 processes; original failure receipts remain.

The counter implementation (`driver_memory.rs` and related work) is unstaged in the working tree and is not in HEAD or this evidence commit. Driver-internal graph/JIT/context reservations are excluded from category counters.
