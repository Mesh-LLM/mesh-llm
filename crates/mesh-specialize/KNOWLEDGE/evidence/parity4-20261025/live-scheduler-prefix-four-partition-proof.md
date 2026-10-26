# Live scheduler rotation and prefix replay

All four BF16/FP8 eager/graph partitions passed the real two-owner scheduler
and ordinary prefix-reuse request batch. Each scheduler performed 20 actual CUDA
forwards over two independent requests, with prefill rotation `[0,1,0,1,0,1]`.
Queued cancellation completed, and both reservation units retired. The VMM probe
observed stable virtual addresses, an unmapped middle range, exact tail roundtrip,
and retirement. These are serial GPU scheduling observations, not concurrent
batching evidence.

Each cold/cache request pair completed three 106-input/32-output requests with
exact IDs and cursor137. Cache counters reported one insertion, two hits,
106 computed prompt tokens, and 212 restored tokens. The cold control had no
prefix cache. Parent checked every generated vector and all application counters
in the twelve raw reports. The full command exited zero.

The JSON proof binds each scheduler report, cold/cache report, executable/PTX,
and launch script. Broader request-pressure fairness/admission, affected-stack
sanitizers, draft rebuild integration, paired latency, and complete NInfer runtime
technique parity remain open. No default is promoted by this bounded proof.
