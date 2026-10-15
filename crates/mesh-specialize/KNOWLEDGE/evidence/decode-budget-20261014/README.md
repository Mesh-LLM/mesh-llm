# Plain decode budget (2026-10-14)

## Method

Carrack GPU0, RTX 5090; BF16 KV, MTP off, capacity 40960, 256 output tokens.
Three fresh processes per arm and input length. Graph-on runs provide wall
throughput; `STREAM_PROFILE=decode` runs use eager CUDA events, per-launch
synchronization, and eight profiled forwards. Hashes and service cleanup are
retained in the receipts. No native source or bundle was changed.

| Input tokens | Graph tok/s | NInfer d44ab584 historical tok/s | Ours behind |
|---:|---:|---:|---:|
| 512 | 73.214 | 76.8 | 4.7% |
| 2048 | 72.934 | 76.4 | 4.5% |
| 8192 | 70.306 | 74.9 | 6.1% |
| 32767 | 61.278 | 69.8 | 12.2% |

Top eager event families (ms/token, 512 / 32767):

| Family | 512 | 32767 |
|---|---:|---:|
| NVFP4 SwiGLU | 3.676 | 3.675 |
| FP8 GDN projection + conv | 2.673 | 2.673 |
| NVFP4 MLP down | 1.945 | 1.949 |
| FP8 linear + residual | 1.908 | 1.907 |
| FP8 paired projections | 1.080 | 1.085 |
| BF16 split attention | 0.654 | 3.306 |

## Caveats and source

NInfer figures are historical, not re-measured in this run. Eager event
attribution includes synchronization overhead and is not comparable to graph
wall time; event sums are not graph savings. At 32K, split attention is 18.5%
of eager event time. 766 launches/token.

Carrack source: `/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT/`
receipts: `decode-budget-a/`; runner and console: `decode-budget-a.sh` and
`decode-budget-a.console.log`. The raw/ subdirectory was absent at copy time.
