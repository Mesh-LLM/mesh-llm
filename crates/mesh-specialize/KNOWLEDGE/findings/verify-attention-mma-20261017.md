# BF16 verify grouped tensor-core attention, first source batch

Status: source implementation only, opt-in, default off. Date: 2026-10-17, workspace
`ninfer-direct-runtime`, uncommitted overlay (not a revision-qualified artifact).
No GPU, ssh, ptxas or Linux host was used. **NOTRUN:** device correctness, register and
spill counts, timing, graph capture and replay, sanitizer, model quality, identity.
Nothing here supports a speed, quality or promotion claim.

## Entries and selector

`attention_split_fine_bf16_mma` and `attention_split_fine_bf16_mma_position`
(`kernels/nvptx/attention_split_mma.rs`). Same 12-argument ABIs, grid `[4,slots,1]`,
split partition (32-key tiles, `active = min(ceil((past+rows)/32), slots)`), 258-float
partial record and neutral inactive records as `attention_split_fine_bf16_v2[_position]`,
so `attention_split_reduce_bf16` is reused unchanged. Block is 128 threads (v2: 192),
static shared 49,152 B (K0, K1, V, XOR-swizzled), dynamic shared 0.

Selector `src/kernels/verify_attention_mma.rs`: `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA`
= `off` (default) | `on`, `OnceLock`-fixed, rejects empty, unknown and non-Unicode.
`on` is an error with FP8 KV, a non-`fine` `MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE`,
or `MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE=on`. Dispatch in `split_attention.rs` is
by `rows` only (2..=5, any past, eager and graph position form), so a captured graph
never needs an eager fallback and `graph_admits` is unchanged. The report adds
`verify_attention_kernel: "v2_mma"` and `verify_attention_mma.dispatch_count`
(enqueues that launched or captured the kernel; graph replays are not counted). The
device kernel returns without writing for rows outside 1..=5; the host rejects first
(`ensure_launch`).

## Mapping

Packed M index `m = row * 6 + head_in_group`, so 5 rows x 6 heads = 30 <= 32 = two
m16 tiles. Warp `w`: M-tile `w & 1`, channel half `w >> 1` (128 channels each).
- QK: 16 k-steps x four 8-key n-tiles of BF16 `mma.m16n8k16`, FP32 accumulate. A comes
  from global Q (per-thread `u32` pairs, zero for padding rows). B comes from `ldmatrix.x4`
  on swizzled K. The two warps of an M-tile compute identical scores (redundant, no
  exchange) and keep identical softmax state.
- Softmax: v2 arithmetic (`exp2((s*scale - m) * log2 e)`), quad max/sum, per-row causal
  limit `key < past + row + 1`. The denominator sums the unrounded FP32 `p`.
- PV: `p` is split `hi = RNE_bf16(p)`, `lo = RNE_bf16(p - hi)`; each feeds one BF16 MMA
  against unconverted BF16 V (`ldmatrix.x4.trans`). The two C fragments of QK n-tiles
  `2s, 2s+1` are exactly the A fragment of PV k-step `s`.

## Decisions and alternatives rejected

- **PV precision.** NInfer's reference uses FP16 PV with a BF16->FP16 V conversion. The
  v2 oracle budget is `5e-6 + 3e-5 * |v|max` per component, which a single BF16 rounding
  of `p` (2^-9 relative) can exceed. The hi+lo split keeps P to ~16 bits using only BF16
  MMAs on V unmodified, and doubles PV MMAs (the PV share of tensor work, not QK).
  Rejected: single-BF16 P (budget risk), FP16 V conversion (extra shared pass, V range
  risk). Whether hi+lo meets the budget on device is NOTRUN.
- **Four warps, redundant QK.** Rejected a cross-warp score exchange to avoid an extra
  barrier per tile. Cost: QK tensor work is done twice.
- **Rows > 5** would need three M-tiles; not attempted.

## Verification run (local, CPU/host only)

- PTX built with `nightly-2026-09-25`, `-Ctarget-cpu=sm_120a`, `-Zbuild-std=core`:
  both `.visible .entry` names present; zero `.local` in both entries (v2: 808).
  128 `mma.sync` and 48 `ldmatrix` in each MMA entry; 3 `bar.sync`.
- `cargo test -p mesh-specialize --lib verify_attention_mma`: 9 passed.
- Operator check (needs SM120): `xtask specialize verify-attention-mma-check --ptx PATH
  --device N --output NEW_FILE [--keys K] [--rows R]` compares MMA, MMA position and v2
  with the FP64 oracle (14 cases, rows 2..=5, tails at 27/28/31/32, past 0, wide
  magnitude, wide capacity), checks a rows=6 out-of-contract no-write case, and times
  v2 vs MMA with AB/BA CUDA events at 8192 and 32767 keys, rows 5. Never run.

## Risks

Precision margin of hi+lo P; ptxas register/spill outcome (unrolled 16x16 accumulators
and fragment loads; PTX shows no local memory before ptxas); unaligned `u32` Q reads are
safe only because Q is 16-byte aligned; shared bank behavior of the K/V swizzle under
`ldmatrix`; graph position form and synccheck unproven.

## Qualification 2026-10-17

The Carrack qualification measured MMA/v2 operator ratios of 0.664 at 8192 keys and
0.658–0.664 at 32767, with all operator cases correct. At model level, output diverged
at pg19-512 token 28 and pg19-8k token 79 (MTP1 and MTP4); wiki-32k remained identical.
Decode NLL delta was zero, but decode scoring does not exercise verify attention, so
verify-path quality remains unmeasured. Graph synccheck exited rc11 with zero errors;
eager synccheck and graph filtered racecheck passed. The gate was 42 valid cases across
seven pairs: mtp4@8192 failed (+4.2% decode, +0.06% prefill; full 0.97), mtp4@32767
passed (+6.4% decode; full 0.98), and mtp1@32767 had parity. Keep
`MESH_SPECIALIZE_VERIFY_ATTENTION_MMA` opt-in and default off; do not promote because
output diverges, verify quality is unmeasured, and graph synccheck exits rc11. Compact
receipts: [qualification evidence](../evidence/verify-attention-mma-20261017/README.md).
