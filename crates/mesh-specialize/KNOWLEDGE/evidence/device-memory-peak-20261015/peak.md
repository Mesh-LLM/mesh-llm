# Item 21 device-memory high-water

All memory values in MiB. Total includes weights. Category peaks are independent.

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

Reset points, reset baselines, transient_peak_measured, sample files, and run receipts are retained in peak.json and raw reports.

All 12 benchmark processes exited 0. Corrected extraction validation passed for all cells.
Reset is after_weights_loaded for off and after_native_mtp_loaded for mtp1/mtp4. transient_peak_measured is true in every cell.
The initial runner EXIT=1 came from requiring the off-mode reset label for MTP. See extraction-validation.json; original receipts are preserved.
NVIDIA sampled maximum minus total high-water ranges from 949.27 to 980.96 MiB. Total already includes weights.
