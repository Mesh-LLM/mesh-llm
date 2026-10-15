# MTP4 verify-attention share

Measurement receipts for item 17, captured on Carrack. The share values below
are taken from `share.json` (the authoritative summary).

Method: Nsight Systems CUDA activity durations; MTP4; BF16; context cap 40960.
Attribution used eager, graph-off segmentation; throughput used separate,
uninstrumented graph-on wall runs. Three fresh processes per arm/context.

| Context | Draft ms/round | Teacher ms/round | Verify attention ms/round (decode wall) | Verify linear ms/round | Other ms/round | Graph-on tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 8K | 2.037 | 0.835 | 1.333 (7.04%) | 12.744 | 1.992 | 144.483 |
| 32K | 2.495 | 0.892 | 3.075 (14.49%) | 12.739 | 2.020 | 188.846 |

Removing all verify attention gives an estimated zero-attention ceiling of
+7.73% at 8K and +17.38% at 32K. These are upper bounds, **not measured
Q-cache gains**. The estimate transfers eager attention time per round to the
graph-on wall and assumes unchanged kernels, acceptance, and no overlap benefit.

The three-process count is the number of fresh processes per arm/context.
See `share.json` for attribution details and limitations; `samples.json` holds
the underlying sample data. `raw-manifest.txt` records receipts excluded by
the file-size/type policy, with their SHA-256 and byte count.
