# Bounded eager FP8 trace

One Nsight invocation. Target 0, profiler 0, unchanged checker 0/PASS.
Five correctness objects and all fixture hashes exactly match operator-a; 120 samples/scope.
Initial managed runner exited 1 only because offline analyzer assumed every CUPTI table had start.
Original failure retained. Offline v2/classify recovery does not rerun the workload.
Cleanup: owned groups reaped; ninfer active, Comfy inactive; health HTTP 200.

## Visibility
cuEventRecord 960, cuEventSynchronize 480, cuLaunchKernel 1342, DtoH 2369 visible.
cuEventElapsedTime and context push/pop absent. CUDA_EVENT IDs exist, GPU event timestamps do not.
Exact GPU event-pair attribution INCOMPLETE. Host-record launch grouping is resolved.
All 480 host pairs match 2/2/2/4 launch patterns and source AB/BA 20-sample blocks.
Selected 1200 kernels; excluded 142 correctness/setup/warmup kernels.
Driver 13.4 unsupported warning retained in diagnostics; collection used 12.8 libraries.

## Durations in microseconds
Scope | kernel sum min/median/max | event envelope min/median/max | idle median/max
--- | --- | --- | ---
direct_fp8_v1_partial_reduce | 2170.577/2200.784/2309.523 | 2187.616/2212.752/2326.944 | 0.256/0.288
predecoded_bf16_v2_partial_reduce | 169.761/224.786/1272.938 | 191.072/236.944/1288.096 | 0.256/0.288
decode_k_v_with_status_writes | 323.235/417.539/2450.836 | 333.152/428.624/2610.976 | 0.256/0.288
decode_k_v_with_status_writes_bf16_v2_partial_reduce | 489.828/499.268/3884.767 | 501.568/510.400/3899.968 | 0.768/0.832

Kernel sums are sequential here, with explicit non-overlap assertions; idle is span minus sum.
API sync waits are separate and are not added to kernels, copies, or event envelopes.
Observed 0 interkernel gaps with next host launch entering >100us after previous kernel ended.
No >100us late-submission interkernel gap is established; host-delay causation remains a hypothesis.
Direct kernel cost is tight here; BF16/decode/combined kernel maxima themselves vary substantially.
This trace does not reproduce the original millisecond medians or explain their cause.
No copies occur within selected first-to-last kernel spans. Event-boundary idle remains unresolved.
Full decoded readbacks, about 160MiB/sample, remain outside event intervals and perturb execution.
Profiler medians differ materially from original medians; do not treat this run as a speedup result.
Original raw arrays and new arrays remain in their device-result.json files.
Whole-model graph 2182/174us observation uses graph-position variants/different paths; not compared.
No confidence interval, gain, model qualification, or race/sanitizer claim follows.
