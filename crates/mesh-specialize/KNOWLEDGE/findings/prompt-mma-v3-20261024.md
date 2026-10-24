# FP8 prompt attention v3, 2026-10-24

## Design recorded before implementation

Class CHANGED. GPU NOT RUN. NInfer reference is
2c94555b8a74c3feff25df8a50b767c22961e559. All references below are relative to
its src/ops tree. The supplied 32K measurements are v2 producer 864 ms versus
NInfer 763 ms, merge 58 versus 54 ms, not measurements of this candidate.

The four-warp claim is false for the FP8 tiled kernel. The instance in
softmax_attention/dense/causal_cache/fp8/instances.h:19 is <128,64>.
softmax_attention/kernels/causal/fp8/schedule.cuh:26-30 defines
kRowTiles=QueryTile/16, kWarps=kRowTiles, kThreads=kWarps*32. Both implementations
therefore use eight warps, 256 threads and 16 query rows per warp. Reducing to
four warps would double per-thread output state, already 128 FP32 accumulators,
and is rejected rather than pretending it is NInfer's schedule.

### Three structural changes

1. Packed FP16 V expansion and vector shared stores. NInfer
   common/quant/fp8.cuh:95-110 converts each E4M3 pair directly to half2 and
   multiplies by a duplicated FP16 scale. Its producer
   softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:226-237 uses eight-byte
   source vectors and sixteen-byte destination stores. V2 instead expands to
   scalar FP32, multiplies, rounds each pair, and stores four shared words.
   V3 uses packed half2 multiply and vector load/store, reducing conversion,
   scalar arithmetic and shared instruction issue. E4M3 values and FP16 scales
   are exactly representable in FP32; their product needs at most 15 significand
   bits, so direct FP16 rounding agrees absent unsupported overflow inputs.
2. Separate full-key tiles from the causal fringe and use scaled-max FMA
   exponentials. NInfer mxfp8_tiled_mma.cuh:310-398 and :441-446 specializes
   FullTile, packs P after exp2(fma(score,scale,-scaled_max)), and updates sums
   with FMA. V2 masks every score every tile and uses subtract then multiply.
   V3 removes mask predicates for the long prefix and one arithmetic operation
   per exponential. It keeps one rescale per 64-key tile and deferred quad sums;
   it does not change the FP16 P layout or PV contraction order.
3. Global proportional key partitions, clipped per query CTA. NInfer
   mxfp8_tiled_mma.cuh:79-89 partitions the full visible prefix before clipping
   to the CTA's causal frontier. V2 repartitions every CTA's shorter frontier
   with ceil division. V3 aligns split boundaries across CTAs and avoids ceil
   padding imbalance. Split count still follows the v2 170-SM wave selector.
   This can change summation grouping and is covered by CHANGED tolerances.

### Already adopted and retained

Both use 16-byte cp.async.cg, one K/code staging buffer, one separate expanded
V buffer, and next-tile issue after QK/convert before softmax/PV. This is one
tile of prefetch, not a second full shared arena. QK and PV fragments each have
two register banks. Q/K XOR swizzles, paired QK ldmatrix loads, resident Q row
scales, FP16 K/V scales, and eight-row warp merge were already adopted in v2.
NInfer uses unswizzled V codes before expansion; v3 retains v2's code swizzle
because adjacent eight-byte loads remain aligned within each 16-byte chunk.
K scales are applied after QK, V scales during expansion. Both defer row-sum
reduction to the epilogue and rescale output once per tile. NInfer packs P into
four 4-register FP16 fragments; v3 keeps that layout in compacted score storage.
tile_io.cuh:23-35 uses separate partial and statistic arrays; our interleaved
[split,row,24,258] FP32 ABI remains unchanged, with unscaled max and sum.
tiled_merge.cuh:23-49 uses one warp per row and eight rows per CTA; we retain
v2's serial split sum/division rather than changing the merge's arithmetic.

## Selection and limits

MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V3=off|on is default off and read once.
On requires MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on and all existing prerequisites.
V3 supersedes V2 when both are on. V1 and V2 sources remain unchanged.
K stays K_ROTATED and V stays unrotated. No promotion or timing claim is made.
BF16 and raw comparisons against v1/v2 and sampled host FP64 must have maximum
absolute error <=2e-2 and mean <=2e-3, finite output and intact poisoned guards.
The operation check rejects CUDA local memory in every tested entry.

The performance target is <=763 ms main-kernel time at 32K, requiring >=101 ms
or 11.7% saved from v2. Packed V expansion and full-tile specialization remove
work from every long-prefix tile; 100-140 ms is a design budget, not a measured
prediction. GPU timing, numerical checks, sanitizers and ptxas allocation are
not available on this lane host. Miri cannot execute NVPTX inline assembly.

## PTX facts from this host (not ptxas)

Offline nightly-2026-09-25 PTX: v3 producer has 0 `.local` references (v2: 0), virtual
b32 registers 1730 vs v2 1630 (+100, mostly packed-V and FMA softmax temporaries; virtual
counts are not physical). v3 merge has 0 `.local`. v3 gets the same entry-local
`.maxntid 256 / .maxnreg 249` as v2 (injected at module load in driver.rs, one additive
line); the op check requires zero local bytes and reports physical registers. If ptxas
allocates 249 with spill, the check fails; the fallback is to drop the cap, not to accept spill.
