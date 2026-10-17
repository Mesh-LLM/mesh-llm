# Paired FP8 verify diagnostic

One BF16 process then one FP8 process. Existing pinned xtask, exact frozen wiki-32k IDs, MTP4, capacity 40960, 256 outputs. Both complete. No optimization or performance-gain claim.

Measured verify deficit is predominantly inside correlated graph GPU execution, specifically FP8 v1 attention partial kernels. FP8 minus BF16 attention partial GPU sum is 2158.208 ms; host verify delta is 2205.726 ms. Different outputs and 67 vs 65 rounds prevent an identical-workload causal claim. Status gathering is not the dominant observed cost: all selected FP8 synchronous D2D APIs total 4.174 ms; D2H APIs total 0.770 ms. Exact check_encode_status API stack attribution is blocked by absent memory callchainId, but graph-wait stacks resolve forward_verify_graph. No new instrumentation is needed to identify the dominant kernel family; exact status callsite CPU cost still needs additional visibility if required.

| KV | rounds | accepted | verify host ms | correlated GPU kernel ms | graph envelopes ms | launch through selection ms |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 65 | 190 | 1167.488 | 1114.613 | 1136.735 | 1167.359 |
| fp8 | 67 | 188 | 3373.214 | 3314.417 | 3337.326 | 3373.077 |

## bf16 API interval

| API | calls | inclusive host ms | GPU copy ms | bytes | stacks |
|---|---:|---:|---:|---:|---:|
| cuStreamSynchronize | 65 | 1136.379 | 0.000 | 0 | 65 |
| cuGraphLaunch | 65 | 30.234 | 12.129 | 840321560 | 0 |
| cuMemcpyDtoH_v2 | 65 | 0.440 | 0.035 | 5200 | 0 |

### Attention

| kernel | occurrences | GPU ms |
|---|---:|---:|
| attention_split_fine_bf16_v2_position | 1040 | 181.413 |
| attention_split_reduce_bf16 | 1040 | 19.787 |

## fp8 API interval

| API | calls | inclusive host ms | GPU copy ms | bytes | stacks |
|---|---:|---:|---:|---:|---:|
| cuStreamSynchronize | 67 | 3336.828 | 0.000 | 0 | 67 |
| cuGraphLaunch | 67 | 30.170 | 12.492 | 866177608 | 0 |
| cuMemcpyDtoD_v2 | 2144 | 4.174 | 2.241 | 171520 | 0 |
| cuMemcpyDtoH_v2 | 134 | 0.770 | 0.064 | 176880 | 0 |

### Attention

| kernel | occurrences | GPU ms |
|---|---:|---:|
| attention_split_fine_fp8_position | 1072 | 2339.621 |
| attention_split_reduce_bf16 | 1072 | 20.352 |

## Window proof

Full prompt plus 6-output warmup has 2 rounds: one 5-row verify graph and one ordinary final-step graph. Exactly N remaining 5-row verify launches match N measured rounds; counters include warmup, not just measurement. Selected kernels use actual launch correlation IDs; capture enqueue is excluded. API intervals run graph launch through the first subsequent 80-byte selection DtoH return. They omit ingress, capture, acceptance CPU work, initial draft, and teacher work. Not exact full decode or host verify timer windows.

Nsight exports two nested cuStreamSynchronize rows per correlation, one with the stack. API analysis deduplicates by correlationId and name, retaining the longest enclosing row. GraphLaunch-associated copy rows are graph-node copies, not synchronous status API calls. GPU copy sums and host-inclusive times are separate overlapping measures.

Same-KV archive comparison: 14/14 match generated IDs, acceptance per round, and final cursor. Each source path and hash is recorded in attribution.json.

Exact SQL, SQLite schema, per-replay timestamp windows, bounded top kernels, and diagnostics are in the adjacent analysis files and attribution.json.

## Limits

- Instrumented single-process pair, not unprofiled performance or cross-engine qualification. Different KV outputs and round counts are different workloads.
- GPU durations, graph envelopes, host waits, and inclusive API times overlap. Never add those columns.
- Nsight reports CUDA driver 13.4 unsupported; traces use 12.8 libraries. CPU kernel stacks unavailable at perf paranoid 2; user LBR samples collected.
- Memory APIs have no exported CUDA callchain despite requested memory:0. Status-specific stack attribution must remain unknown unless independently resolved. Static enqueue counters are not replay counts.
