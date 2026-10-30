# FP8 verify attention: corrected attribution and vector V staging

Base: `40bf99b2637bb995298ed74c6b89afc9c837f71f`. NInfer source pin:
`2c94555b8a74c3feff25df8a50b767c22961e559` on Carrack.

The promoted FP8 verify v2 path already has grouped MMA, device-live split
partitioning, and a parallel natural merge. Applying the BF16 repair again
would duplicate those mechanisms. A narrower default-off candidate,
`MESH_SPECIALIZE_KV_FP8_VERIFY_VECTOR=on`, expands eight V channels per loader
iteration instead of two, matching NInfer's loader granularity. It retains
the existing FP16x2 multiply, QK/PV order, shared layout, splits, and merge.
Arithmetic class is EXACT against v2; GPU qualification remains required.

## Corrected trace attribution

The old mapper matched `QuantizedCausalCacheView` in a function argument
before recognizing `fp8_kv_grouped_mma_kernel`, incorrectly assigning the
attention producer to quantize. `causal_natural_merge_kernel` fell into
other. Entry-name matching now precedes generic argument/name matching.
`evidence/parity4-20261025/fp8-verify-attention.py` separates target verify
from draft and teacher by exact entry/template and launch geometry, requires
graph-node visibility, and checks 16 partials plus 16 merges per round.

Complete node traces under `/data/parity4-evidence-20261025/`:

- Ours: `ours-nsys-verify-mtp4-8192-20261029-DxJYXx/fp8.sqlite`, audited
  window `[62857456415,64417107500]`, 89 rounds. Partial: 1424 calls,
  34.611774 ms total; merge: 1424 calls, 3.916608 ms total.
- NInfer: `ninfer-nsys-node-mtp4-8192-20261029/fp8.sqlite`, last generate
  after initial sampling, window `[7324610769,8683036836]`, 82 rounds.
  Five-row partial: 1312 calls, 27.336031 ms; five-row natural merge:
  1312 calls, 5.280863 ms. The non-node trace named in the initial brief
  cannot replace this complete graph-node capture for kernel attribution.

Ours partial+merge is 0.432903 ms/round versus NInfer 0.397767,
a 0.035136 ms/round difference, not the entire 0.76 ms round gap.
Our partial is 0.388896 versus 0.333366 ms/round; our merge is already
faster (0.044007 versus 0.064401). Ours includes one four-row final round;
88 rounds have five rows. Append and RoPE are excluded from these totals;
NInfer's partial fuses append, so the scopes are not identical instructions.

## NInfer schedule references

Paths relative to `src/ops/softmax_attention/`:

- `dense/causal_cache/fp8/instances.h:8-17`: five rows select
  `Fp8KvGroupedMmaSchedule<5,8,64,1,true>`. D256, 24 query heads,
  four KV heads, six grouped heads, 30 packed rows in two 16-row tiles.
- `kernels/causal/fp8/schedule.cuh:7-18`: eight warps, 256 threads,
  64 keys per tile, one minimum resident block, dynamic arena.
- `dense/causal_cache/fp8/plan.cpp:87-100` and
  `kernels/causal/partition.h:10-26`: four independent tiles, one CTA per
  SM unless complete tile groups underfill by over 10%; 170 SMs gives target
  42. Active count is min(ceil(visible/256),42): 2/32/42 at
  512/8192/32767. Capture reserves capacity while replay uses live count.
- `kernels/causal/fp8/grouped_mma.cuh:121-126`: proportional ownership of
  64-key tiles, from floor(split*tiles/active) to
  floor((split+1)*tiles/active). The observed grid is `[4,42,1]`.
- `grouped_mma.cuh:190-240,316-349`: warp-row Hadamard Q quantization;
  two QK producer warps perform FP8 MMA. Q and K scales multiply FP32
  scores after MMA, not a full-cache dequantization pass.
- `grouped_mma.cuh:430-445`: remaining six warps expand eight V codes
  into FP16 with the represented FP16 scale before PV, concurrently with QK.
  `:395-401,462-501`: one FP16 P plane, all eight warps consume FP16 PV.
- `kernels/causal/merge.cuh:12-110`: parallel maximum/denominator and
  split weights, then a per-channel weighted sum. Observed target grid
  `[24,1,5]`, block `[256,1,1]`.

## Candidate and checks

The new entries use the existing v2 workspace and merge. Off retains the old
entry names; on requires v2 and its grouped/MMA prerequisites. The execution
report includes `kv_fp8_verify_vector` with selector, selected state, names,
EXACT class, and default off. No BF16 files or shared merge source change.

`kv-fp8-verify-v2-check` selects the candidate when enabled and keeps the
independent FP64 dequantized-cache reference and F1b comparison, tolerances
max absolute 0.02 and mean absolute 0.002. It additionally demands bit-exact
BF16 and FP32 agreement with v2, tests eager and device-position outputs,
poison guards, and includes exactly 512/8192/32767 visible keys at five rows.
Device-position invocation is not a captured graph replay test.

GPU0 is forbidden for this helper. Operator execution, model timing,
sanitizers and quality are parent-run gates, not claimed by host checks.
Miri cannot execute NVPTX inline assembly. Final build/resource receipts and
the alternating seven-pair parent runner are delivered under `.omo/notes/`.

Host gates passed in a fresh pinned HEAD archive on Carrack: fmt, 1829 lib
tests (zero failed, one existing ignored), check, warning-denying Clippy for
mesh-specialize and xtask, release xtask, NVPTX, and offline ptxas. Vector
partials use 172 registers versus v2's 168, both zero stack/spills. Shared
memory remains 78,592 dynamic bytes. The unchanged merge uses 40 registers,
2048 static shared bytes, zero stack/spills. Both HEAD and HEAD plus the
BF16 vattn patch pass git apply --check for this patch. No GPU claim follows
from these CPU-only gates.
