# Private compressed FP8 verify attention v2

Status: private implementation and independent tests prepared, not compiled or
executed. Date: 2026-10-13. Source base is the local task checkout; no revision
identity was collected. Device, driver, clocks, and PTX toolchain are not measured.
No quality, safety, speedup, token-identity, or model-parity claim is made.

## Contract and implementation

Owned files are `kernels/nvptx/attention_split_fp8_v2.rs` and its `staging.rs` /
`state.rs` children, `reference/attention_split_fp8_v2.rs` and its `logical.rs` /
`tests.rs` children, and this finding. Registries, dispatch, common helpers,
FP8 v1, BF16 v2, codec, reducer, Cargo, teacher, and knowledge indexes are unchanged.
The parent owns registration, selector policy, builds, GPU checks, and commits.

Entries are `attention_split_fine_fp8_v2` and
`attention_split_fine_fp8_v2_position`. Pointer types and argument order match
the corresponding v1 fine entries exactly:

```text
q:*const u16,k:*const u8,v:*const u8,ks:*const u16,vs:*const u16,
partial:*mut f32,rows:u32,qheads:u32,kvheads:u32,width:u32,
past:u32,capacity:u32,slots:u32,scale:f32

q:*const u16,k:*const u8,v:*const u8,ks:*const u16,vs:*const u16,
partial:*mut f32,position:*const u32,rows:u32,qheads:u32,kvheads:u32,
width:u32,capacity:u32,slots:u32,scale:f32
```

Exact launch: grid `[4,slots,1]`, block `[192,1,1]`, dynamic shared 0,
static shared 49,152 bytes. Register count, spills, occupancy, and timing are
unmeasured. Q is aligned BF16 `[rows,24,256]`; compressed K/V codes are
`[capacity,4,256]`, FP16 scales `[capacity,4]`. Partial is FP32
`[rows,24,slots,258]`, records `(maximum,sum,accumulator256)`.
Rows 2..8 only, nonzero past, capacity at most 262144, initialized prefix
past+rows no larger than capacity. Common slot maximum remains 512.
Keep v1 fine sizing `min(85,ceil(total/16))` in the parent; v2 partitions 32-key
tiles over `active=min(slots,ceil(total/32))`. Decode M1 is separate.
The unchanged reducer launches grid `[rows*24,1,1]`, block `[256,1,1]`, dynamic
shared 0. Partial bytes are `rows*24*slots*258*4`.

Staging calls the existing E4M3FN decode, FP16 conversion, `mul.rn.f32`, then
`cvt.rn.bf16.f32`. It uses byte code reads, so it adds no code-pointer alignment
requirement. Q retains BF16 v2's 16-byte alignment requirement. Scale and partial
pointers retain their element alignments. Tail rows write zero without reading
either codes or scales. K has two swizzled 16 KiB tiles; V is linear 16 KiB.
Unlike BF16 v2's cp.async, compressed staging uses synchronous shared-word stores.
Initial K publication has one CTA barrier. Each tile stages V and alternate K,
reads the already-published current K, then barriers before PV and after PV.
The final barrier protects both V reuse and alternate-K reuse. All six warps
participate even when a row has no causal keys. Inactive slots and causal-empty
row/slots write `[-inf,+0,+0...]`, replacing all poisoned partial elements.

## PTX site inventory for parent integration

| Owned site | Instruction | Purpose and contract |
| --- | --- | --- |
| staging.rs::shared_base | `.shared .align 16 .b8 ...[49152]`, `mov.u32` | CTA-local K0/K1/V allocation |
| staging.rs::load | `ld.shared.v4.b32` | Published aligned eight-BF16 chunk |
| state.rs::shuffle | `shfl.sync.idx.b32` | Full-warp key probability broadcast |
| state.rs::warp_max | `shfl.sync.bfly.b32` | Full-warp tile maximum |

Inherited helper sites are math coordinates (`mov.u32` special registers),
`bar.sync 0`, `st.shared.b32`, butterfly sum; ops `max.f32`, `ex2.approx.f32`,
`fma.rn.f32`; codec `cvt.f32.f16`, `mul.rn.f32`, `cvt.rn.bf16.f32`.
No cp.async, tensor-core MMA, or new codec instruction is introduced.
Parent must add the owned sites to the common assembly inventory when registering.

## Independent oracle and tests

Reference `Inputs` borrows Q/codes/scales; `Shape` carries rows/past/capacity/scale.
`stage` validates full plane extents but decodes only the initialized prefix using
the independent logical CPU codec, never the device codec. Prefix codec batches
stay within its 262144-row limit even at large token capacities.
The `logical` module computes complete 256-channel FP64 dots, stable FP64 softmax,
and normalized FP64 value sums after BF16 staging, independent of lane/split order.
`compare` reuses the unchanged BF16 v2 component budgets 5e-6 absolute and 3e-5
times visible value bound, raw per-head relative L2 1e-3, and exact RNE BF16 check.
`validate_partial` checks every active record and exact neutral empty record before
reduction; it does not certify synchronization or arithmetic.

Prepared test names:

- `causal_gqa_means_when_all_verify_rows_cross_tile_boundaries`: rows2..8,
  past1/23/31/32/63/65, four distinct GQA value groups, causal means, poisoned tails.
- `staging_preserves_frozen_codec_when_codes_and_scales_are_extreme`: all finite
  signed codes, signed zero, subnormal and normal scales including maximum FP16,
  independent mathematical decode/scale expectations for both planes.
- `oracle_rejects_invalid_prefix_when_tail_poison_is_ignored`: poisoned capacity
  tails ignored, initialized NaN code or zero scale rejected.
- `established_gates_reject_error_and_wrong_bf16_rounding`: unchanged acceptance
  gates reject numeric drift and incorrect BF16 rounding.
- `partial_coverage_rejects_poison_when_every_record_must_be_written`: active,
  causal-empty, and inactive85-slot coverage, poisoned metadata/channel endpoints.
- `logical_softmax_uses_scaled_complete_dot_when_scores_are_nonuniform`: independent
  analytic nonuniform softmax expectations on both causal rows.

Tests, PTX compilation, ABI inspection, poisoned GPU partial/output launches,
by-value versus position replay equivalence, rollback, memcheck, synccheck,
racecheck, model quality, and matched performance remain UNRUN. LSP identifies
these private modules as unlinked, so it cannot type-check them before registration.
Miri cannot execute NVPTX inline assembly; device sanitizer runs remain required.
Durable rule: compression freezes codec staging only. It does not grant quality
or safety qualification to a different attention schedule.
