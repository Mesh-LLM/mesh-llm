# Private Q8 K/V C128 pair, first batch

Status at first batch: private Rust device candidate and independent CPU tests
ready for parent integration. The 2026-10-14 GPU qualification and decision are
recorded below; first-batch limitations remain historical. Existing window/T1/T5
dispatch remains untouched.

Date: 2026-10-13. Workspace: `ninfer-direct-runtime`. The continuation ledger's
checkpoint is `20315d79ba8bc74f1f7d35049638247335ff9e03`; this worker did not
inspect Git identity, so that is not an assertion of the current revision.
GPU architecture, driver, clocks, emitted PTX/registers/spills, and performance:
not measured. Normal/sanitizer/CPU test results: not run.

## Frozen interface and resources

`native_mtp_q8_kv_c128_pair(codes:*const u8, scales:*const u16,
input:*const u16, key:*mut u16, value:*mut u16, tokens:u32)`.

- Full parent codes `[14336,5120]`, signed i8 bytes, not pre-offset K/V bases.
- Full parent FP16 G32 scales `[14336,160]`, including signed finite scales.
- Key first parent row 6144; value first parent row 13312; each has 1024 rows.
- Input BF16 `[T,5120]`, key and value separate disjoint BF16 `[T,1024]`.
- Block `(256,1,1)`, grid `(64, T.div_ceil(128),1)`. Skip launch for T=0.
- Static shared memory 18432 bytes per CTA; dynamic shared memory zero.
- Shared code planes: two 16x64 byte tiles, offsets 0 and 1024.
- Shared activation plane: 128x64 BF16, offset 2048, 16384 bytes.
- No intermediate global workspace, split-K atomics, or output readback.
- Sixteen FP32 accumulator words per thread. Actual register usage needs codegen.

Each CTA owns 16 K rows and 16 V rows across 128 tokens. Eight warps own
16 tokens each, with two m16n8 fragments per projection. All eight warps reuse
both staged weight tiles; K and V share the same staged input tile. This is a
wide weight-reuse schedule, not sixteen serial five-token launches.

## Exact reduction schedule

K advances serially in 80 tiles of 64 columns. Each tile has two G32 groups.
Within each group, reset the four FP32 dot accumulators to positive zero, then
issue two ordered `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
operations at group columns 0..15 and 16..31. Signed i8 codes convert exactly
to BF16. Apply the group's FP16 scale with one `fma.rn.f32` to the persistent
projection accumulator. Thus groups accumulate strictly 0..159, with no
cross-warp reduction. Convert final FP32 with `cvt.rn.bf16.f32`.

This intentionally differs from the existing four/eight split-warp reduction.
It is not a promise of arbitrary-input bit identity with window/T1/T5.
The independent reference serially decodes logical parent bytes, performs
32 scalar FP32 fused products per group, then the group-scale FP32 FMA.
Exact GPU comparison is limited to inputs in `{+0,-0,+0.5,-0.5,+1,-1,+2,-2}`.
Products and G32 sums in this dyadic fixture domain are exact FP32, independent
of tensor-core internal summation order. A separate FP64 mathematical sum and
absolute term sum are diagnostics, not relaxed GPU tolerances.

Tail copies use cp.async source-size zero and a valid input base as dummy source.
No out-of-range token pointer is formed. Every staged word is initialized.
Every CTA thread commits, waits, enters the staging barrier, performs both
projections, and enters the reuse barrier in every K iteration. Only stores
are token-masked. The entry's empty-window return is CTA-uniform.

## PTX sites for parent inventory

New `native_mtp_q8_kv_c128_pair/staging.rs`: static shared allocation/address
materialization in `base`; `cvta.to.global.u64` and variable-source-size
`cp.async.ca.shared.global` in `copy`.

Read-only reuse of `native_mtp_q8_projection/instructions.rs`: coordinates and
grid-y register reads, commit/wait, `bar.sync`, shared code loads, global FP16
scale-pair loads, indexed full-mask shuffle, signed-byte conversion and BF16
packing, `ldmatrix.m8n8.x2`, BF16 MMA, FP16 conversion, FP32 FMA, BF16 RNE.
Its split-reduction wrappers are not called by this candidate.
No existing helpers or asm inventory were edited.

## Independent tests and qualification recipe

Reference files live under `reference/native_mtp_q8_kv_c128_pair.rs` and its
subdirectory. They import neither device helpers nor the old projection oracle.
Tests cover offset-distinguishing decoy parent rows, -128/-1 signed codes,
negative scales, FP16 subnormal cancellation, positive/negative BF16 ties,
two poison patterns `0x7fc1`/`0xdead`, malformed sliced parents/nonfinite input,
last-K/last-output-row fixtures, and exact one-write coverage for both output
planes' identical geometry at T=0/1/2/5/7/15/16/17/31/32/33/127/128/129.
Tail arithmetic tests inspect selected rows to keep CPU cost bounded; they do
not simulate barriers or prove the emitted device implementation.

Parent integration steps:

1. Add the private device module to the NVPTX build and private reference module
   to the host test build. Run the reference tests before registering a selector.
2. Bind the resident QKV object's code base and its full scale-plane base, without
   `SliceKind::plane_offsets`. Allocate two independent `T*1024*2` output buffers.
3. Replace only the two wide `wide_kv::run_kv` projection calls in an opt-in lane
   with one driver launch using the geometry above. Keep key norm/RoPE, V handling,
   append, cursor transactions, final-row/T1/T5 controls unchanged.
4. For each tail size, compare every live K/V BF16 word to `run(Request)` twice
   with distinct poison initializations. Require `mismatch_counts == [0,0]`.
   Guard input/output allocation ends; verify no canary mutation or tail reads.
5. Run memcheck, synccheck, and racecheck on the same operator cases. Then qualify
   arbitrary real activations, cache rows, chunk offsets, acceptance, and full
   request behavior independently. Measure paired end-to-end timing before any
   promotion. CPU dyadic tests are not GPU or model qualification.

Only LSP was requested locally. All new Rust files are deliberately unlinked;
rust-analyzer reports an unlinked-file hint and cannot type-check them. Parent
build/test authority is required to resolve those remaining verification gates.

## Qualification 2026-10-14

Qualified jointly with FC R64T128; receipts and full result are in
[the Q8 prefill archive](../evidence/q8-prefill-20261014/). At that checkpoint,
`MESH_SPECIALIZE_MTP_Q8_KV_PREFILL` accepted `window` (then the default)
or `c128-pair`.
Identity was 24/24 identical versus OFF across FC-only, KV-only, and ON arms,
MTP1/MTP4, BF16/FP8, and input 512/2048, at 256 tokens each. Timing and
sanitizer scope, failures, and the NOT VERIFIED capacity/provenance gate are
reported in the linked README. Decision: reject as default; retain both Q8
selectors opt-in with default `window`, and claim no gain.

## Default since the 2026-11-30 paired MMA campaign

Unset or `mma` selects paired MMA at 86 through 2,048 draft history rows.
Use `window` to restore the separate K/V projections. `c128-pair` still
selects the existing alternative. The 8K MTP4 Carrack suite improved TTFT
on 12/13 BF16 and 13/13 FP8 prompts and reduced mean request time by
1.851 ms and 4.443 ms respectively. Mean acceptance changed by +0.001
and -0.057 percentage points, with identical output IDs in all 26 pairs.
