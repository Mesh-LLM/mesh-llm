# All-flags MTP4 round attribution vs NInfer dev 2c94555b (FP8 KV), stage-3 final

Ours: `qualF/run/ours-round-<prompt>.nsys-rep`, graphs on, `--cuda-graph-trace=node`, env = `all-flags-fp8.env`
(fastest stack + ten stage-3 lanes), bundle 0d01e3fde. The window is the last (timed) request, starting at round 1's
first `fp8_embedding_gather` after the bulk draft-prefill launches (`native_mtp_q8_sliced_k_fc_c8` grid 320x410,
5.9 ms each, 15 at 32K). Starting earlier counts those launches as round time, which was the first version's mistake
(1.38 ms/round at 32K). NInfer is the Phase-0 round profile, with the window running from the end of the timed request's
last `prefill.{gdn,attention,post_mixer}` to the end of its `generate`. Raw kernels: `round-allflags.txt`.

## Per round

| | 8K ours | 8K NInfer | 8K delta | 32K ours | 32K NInfer | 32K delta |
|---|---|---|---|---|---|---|
| Rounds | 90 | 96 | | 66 | 65 | |
| Window ms/round | 17.171 | 16.923 | **+0.248 (1.015x)** | 17.809 | 17.252 | **+0.557 (1.032x)** |
| Busy (union) ms/round | 16.794 | 16.342 | +0.452 | 17.429 | 16.947 | +0.482 |
| Launch/host gap | 0.377 | 0.581 | -0.204 | 0.380 | 0.305 | +0.075 |

Baseline (Phase 0, `round-attribution.md`): 18.669 vs 16.924 at 8K (1.103x) and 20.402 vs 17.256 at 32K (1.182x).
The lanes cut the round by **1.50 ms at 8K and 2.59 ms at 32K**.

## Roles at 32K (ms/round, matched by function)

| Role | Ours | NInfer | Delta | Named kernel |
|---|---|---|---|---|
| Target verify attention | fp8_kv_verify_v2 0.908 | grouped 0.847 + natural merge (share) | about +0.06 | R6a closed this (was +1.15) |
| Draft-layer attention | fp8_kv_grouped_mma_decode 0.159 | grouped 0.184 (share) | about 0 | R6d closed this (was +0.61) |
| NVFP4 verify down | nvfp4_verify_down_add_v2 2.058 | nvfp4_a16_simt 2.095 | -0.04 | R6b closed this (was +0.51) |
| GDN verify record/fold | 0.375 + fold ~0.17 + conv | record 0.332 + fold 0.168 + conv 0.120 | about +0.05 | R6c |
| Draft head + layer (MTP Q4 head + Q8 projections) | head_gemv 0.857 + q8 projections ~0.85 + fc_c4 0.12 | q4_a16_gemv 0.851 + q8_a16_sliced_k 1.158 | about -0.2 | at parity |
| FP8/NVFP4 projections + LM head | small_t + head_mma_rows + swiglu | sliced_k + a4_mma + a8_mma | about +0.4 | **the remaining gap**: our `fp8_a16_small_t_*` + `nvfp4_swiglu_small_t` + `fp8_a16_head_mma_rows` + `fp8_verify_swiglu` vs NInfer's `fp8_a16_sliced_k_mma` + `nvfp4_a4_mma` + `fp8_a8_mma` |
| Embedding/residual norms | 0.36 | 0.31 | +0.05 | |

Reading: after R6a-R6d, attention, GDN and the verify down projection match NInfer per round. What remains at 32K
(+0.56 ms/round, 3.2%) is spread across the verify projection GEMMs, about +0.4 ms over roughly 140 launches.
No single kernel holds it. The cause needs a shape-specific source/resource comparison.
The October 25 source recheck does not find the TMA producer/register split in NInfer's
FP8 A16 sliced-K kernel, so the earlier universal 232-register-consumer explanation
was unsupported. At 8K the round is 1.5% above NInfer.
