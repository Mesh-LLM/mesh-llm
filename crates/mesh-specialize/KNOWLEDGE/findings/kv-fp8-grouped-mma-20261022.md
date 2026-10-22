# Grouped FP8 QK and FP16 PV attention

`MESH_SPECIALIZE_KV_FP8_GROUPED=off|on` is process-fixed and defaults to off.
Arithmetic class CHANGED. Carrack qualification pending.

The grouped partial rotates each BF16 query row with the normalized 256-point
Hadamard H/16, quantizes it with one FP32 row scale, and uses unit-scaled
SM120a E4M3 m16n8k32 tensor-core QK. Cached K is rotated before quantization.
The QK dot is multiplied by the query and represented FP16 K scales. Cached V
is not rotated. Hardware E4M3x2-to-FP16x2 conversion and row scaling stage V
into shared memory; FP16 m16n8k16 PV accumulates in FP32. High/low FP16
probability fragments retain more than one FP16 part of softmax precision.

Each CTA owns one KV head and split slot, with 128 threads. Tokens times six
query heads pack into two 16-row MMA tiles. The existing 258-float partial
record and `attention_split_reduce_bf16` remain the merge interface. The active
split budget is min(85, ceil(live_keys/128)) for decode and
min(85, ceil(live_keys/256)) for verify, bounded by fixed slot capacity.
Unused slots write maximum=-infinity, sum=0, and all accumulator channels=0.

On requires FP8 KV, direct FP8 split-decode attention, and prompt-direct off.
All direct readers with rows 1..5 must select this partial. Other row counts
use scratch decoded back into the original basis. The scratch K encoder
rotates before quantization and its decoder applies H/16 again. V retains
the ordinary codec and native draft BF16 cache is unaffected.

`xtask specialize kv-fp8-grouped-check --ptx PATH --device N --output NEW_FILE`
checks the full append/partial/reduce pipeline for rows 1..5 at past
0, 2047, 8191, and 32767. Both eager and position entries are exercised.
The independent host reference decodes the cache codes and scales, inverse
rotates K in FP64, and computes causal attention using unquantized BF16 Q.
The JSON reports max and mean BF16-output absolute errors with limits 2e-2
and 2e-3. Prefix inverse decoding is compared against the FP64 inverse.
Cache encode/decode status and append-position agreement are checked.

Local formatting, native warning-denying Clippy, and all 912 library tests pass.
Linux `cargo check -p mesh-specialize` passes with four pre-existing dead-code
warnings in the V-format contract. Linux warning-denying Clippy fails on
pre-existing warnings outside this lane. The xtask Linux check also encounters
the missing `x86_64-linux-gnu-gcc` needed by aws-lc-sys. No warnings are suppressed.
The pinned nightly SM120a PTX build passes and contains all six new entries.
The build retains seven pre-existing warnings in TMA/native-MTP sources.
There is no local CUDA GPU. PTX emission alone
cannot establish fragment mapping, synchronization safety, output accuracy,
model quality, or performance. No model throughput claim is made.


## Integration fix, 2026-10-22: duplicate shared declaration

The first Carrack bundle failed `ptxas` with "Duplicate definition of variable
'kv_fp8_hadamard_scratch'". `kv_fp8_hadamard.rs` declared its 1 KiB CTA workspace in the
inline asm of the `#[inline(always)]` `scratch()` helper, so every inlined call site emitted
its own `.shared` definition. The local NVPTX build does not run `ptxas`, so no lane check
caught it. The workspace is now declared once with `global_asm!` at module scope, and
`scratch()` only takes its address. The local PTX now holds exactly one definition.
