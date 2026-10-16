# Decode attention v2 quality

Teacher-forced stream M1, BF16 KV, speculation off, capacity 40960. Final 512 targets per input.

| Input | Prefix | v1 NLL | v2 NLL | Delta | First top1 divergence (0-based) | Top1 agreement |
|---|---:|---:|---:|---:|---:|---:|
| pg19-00-512 | 512 | 1.776989230 | 1.769145737 | -0.007843493 | 5 | 0.968750 |
| zhwiki-00-512 | 512 | 2.932935286 | 2.925558823 | -0.007376462 | 9 | 0.958984 |
| pg19-00-2048 | 2048 | 2.092618010 | 2.080822766 | -0.011795243 | 99 | 0.962891 |
| zhwiki-00-2048 | 2048 | 1.936425097 | 1.941263219 | +0.004838122 | 4 | 0.951172 |
| pg19-00-8192 | 8192 | 1.925436979 | 1.925722162 | +0.000285183 | 5 | 0.958984 |
| zhwiki-00-8192 | 8192 | 1.790322440 | 1.795965414 | +0.005642974 | 12 | 0.951172 |
| wiki-long-offset0 | 32255 | 6.638186933 | 6.591959139 | -0.046227793 | 19 | 0.939453 |
| wiki-long-offset512 | 31743 | 1.800423977 | 1.801040370 | +0.000616393 | 35 | 0.970703 |

Mean paired delta: -0.007732540 nats/token; paired 95% t CI [-0.021755507, +0.006290427].
Rule verdict: NOT ACCEPTABLE. No promotion decision.

Selection proven for each run in raw/*.selection.json and raw/*/manifest.json.
Top1 agreement before first forced-history divergence is 1.0; no free-running divergence measured.

Two long-context inputs overlap and share wiki source; input-level CI does not establish corpus generalization.
Scorer has no suffix-only option: all earlier tokens are teacher-forced M1 too; final 512 rows only enter metrics.
No greedy generation performed; divergence denotes top1 on identical forced histories, not free-running divergence.
Bundle hashes match user pin; snapshot provenance names 9843f3c79 rather than requested HEAD 141c1c75c.
