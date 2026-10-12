# Verify attention v2: lane-parallel keys, double-buffered staging

Status: Default since 5a5469e89 (`MESH_SPECIALIZE_VERIFY_ATTENTION_KERNEL=v1` restores v1). Kernel added in 968b0fefc; ptxas 416-byte stack frame, 0 spill.
Evidence: `KNOWLEDGE/evidence/verify-attention-v2-20261012/` (w36 MTP4 A/B, score-w37 quality).

## Measured (RTX 5090, MTP4 OUT=256, device pool on)

| Prompt | v1 tok/s | v2 tok/s | v1 acc | v2 acc | md5 v1 / v2 |
|---|---|---|---|---|---|
| pg19-512 | 169.82 | 180.91 (+6.5%) | 0.587 | 0.602 | 8c845ed3 / 8c845ed3 |
| wiki-2k | 173.57 | 192.01 (+10.6%) | 0.668 | 0.663 | 4d9b66d0 / 4b6b19b4 |
| pg19-8k | 97.25 | 133.26 (+37%) | 0.443 | 0.431 | 0c45fc34 / 343ccf2b |

chain_equal true in every arm. Quality (score-w37, verify mode, BF16 KV, ctx512): NLL vs NInfer -0.00412, determinism True, verdict PASS. Rule: long-context verify attention was per-CTA latency bound (scalar per-key softmax, 16-key barrier pairs); lane-parallel keys fix it without more splits.

Motivation: [verify-split-cap-20261012.md](verify-split-cap-20261012.md). `attention_split_fine_bf16` costs ~92 us at 2K and ~300 us at 8K per launch against ~19 us of ideal bandwidth at 8K. More splits did not help, so the cost is per-CTA latency: per-key dot, then 5-step shuffle reduce, then scalar online-softmax update, plus a barrier pair every 16 keys.

## Design

Entries `attention_split_fine_bf16_v2` and `attention_split_fine_bf16_v2_position` in `kernels/nvptx/attention_split_v2.rs`. Same ABI, grid `[4,slots,1]`, block 192, workspace `[rows,24,slots,258]` FP32 and `attention_split_reduce_bf16` as v1. Rows 1..=8 (host uses v2 only for rows > 1, fine schedule). Decode paths and `kv_fp8/direct.rs` are untouched.

| Item | v1 fine | v2 |
| --- | --- | --- |
| Threads | 192 (6 warps, one per query head) | same |
| Keys per step | 16, warp-cooperative per key | 32, lane `j` owns key `j` |
| QK | 8 floats per lane, `warp_sum` (5 shuffles) per key per row | lane computes full 256-dim dot of its own K row per row; no shuffles |
| Softmax | scalar online update per key per row | one `warp_max` + one `exp2` per (row, tile); denominator lane-local, `warp_sum` once at the end |
| PV | lane owns channels `lane + 32c` | lane owns channels `8*lane..8*lane+8`; `p_j` broadcast by `shfl.idx` |
| Staging | 16 keys K+V, `st.shared.b32`, single buffer | 32 keys, `cp.async` 16 B, K double-buffered, V single; next K and current V are issued together |
| Barriers | 2 per 16 keys | 2 per 32 keys |
| Shared | 16 KiB | 48 KiB static (K0, K1, V at 16 KiB each) |
| Slots | `ceil(n/16)` capped at 85 | active = `min(ceil(n/32), slots)`; slots from the host stay `fine_slots`, so v2 splits own whole 32-key tiles and inactive slots write neutral records |

Layout details: K rows are stored with the 16-byte chunk index XOR `row & 7` so 32 lanes reading chunk `c` of 32 different rows hit distinct banks. V rows are linear. Key tails (`position >= past+rows`) zero-fill K and V so masked lanes never read poison. Causal mask `position <= past + row` makes masked scores `-inf`; a tile with no visible key for a row leaves that row's state unchanged (warp-uniform skip). The first visible tile sets `alpha = 0`, matching v1's `sum == 0` rule. Scaling is `score * scale` before max, as in v1. Partial record is `[max, sum, acc[256]]` with the same channel order as v1 (`acc[8*lane+i]` is written to `offset + 2 + 8*lane + i`, a pure relabeling of dims, since PV is channel-wise).

Register estimate at M=5: acc 40, scores/p/alpha 15, max/sum 10, K and Q unpack 16, addressing about 20, so about 110. M=8 about 150. Under the 255 cap at 192 threads, but spills at M=8 are possible. Check PTX for `.local`.

Arithmetic differs from v1: FMA order in the 256-dim dot (sequential per lane, not 32-way split), tile-level max, `exp2((x - m) * log2e)` after the multiply, and the lane-local denominator summed at the end. FP32 accumulation throughout. This needs the verify quality gate.

## Host

`stream_forward/split_attention.rs`: `KERNEL_ENV`, `v2_requested`, `OnceLock` parse (same pattern as `MAX_SPLITS_ENV`). v2 loads only when the fine schedule is on; for rows > 1 `enqueue` swaps the fine pair for the v2 pair, with the same grid, 192-thread block and arguments. Report keys `verify_attention_kernel` and `v2_kernels`. Unit test `verify_kernel_defaults_to_v1_and_rejects_junk`.

## Expected behavior (to verify)

- Rows 1..=8, past 0..32767: partials merged by the reduce kernel match the FP64 oracle within the existing attention gates, and are not bit equal to v1.
- compute-sanitizer memcheck and racecheck clean (cp.async ordering: `wait_group 0` then `bar.sync`, V/K reuse after the second barrier).
- 8K per-launch time well under 300 us. No number exists yet; do not report one from this note.

## Known risks

1. Q is read from global (warp-uniform address, L1-broadcast) per K chunk because the 48 KiB static shared budget is full. That is 32 x M extra 16-byte loads per lane per tile against 32 shared K loads. If L1 throughput is the new limit, move Q to dynamic shared (needs a host attribute and launch change) or hold a Q slice in registers per chunk group.
2. Lane `j` reads a 512-byte-strided row, so the swizzle must be conflict-free for `ld.shared.v4`; a 16-byte-per-lane read is served in 4 quarter-warp phases and each phase maps 8 rows to 8 distinct chunk slots. Unverified on hardware.
3. Parallelism per CTA is unchanged (6 warps, one head each) and a 32-key tile halves the tile count per split. Where `slots` is capped (8K context: 85 slots x 4 heads = 340 CTAs, each with about 3 tiles of 32 keys) the pipeline prologue is a larger fraction. Occupancy is bounded by registers: 192 threads at about 110 to 150 registers each is 21K to 29K registers per CTA, so 2 CTAs per SM fit the 64K register file and the 48 KiB static shared; at M=8 spills would cut that. Unmeasured.
4. Q, K and V must be 16-byte aligned. `dispatch` returns without writing when they are not, which would leave stale partials; the host buffers are arena-aligned but this is not asserted on the host.
5. The `ex2.approx` argument is `(a - b) * log2e`, not `a * log2e - b * log2e`; fine for the finite non-positive range but not bit identical to v1.
6. `min(ceil(n/32), slots)` active splits against `fine_slots` host slots (16-key basis): up to half the launched CTAs are inactive neutral-record writers. Correct, but wasted launch; a v2-specific slot count (`ceil(capacity/32)`) would need the plan changed.
7. Nothing has been compiled. Unchecked: the `pub(super)` helpers of `attention_prompt_ops` used from the sibling `attention_split_v2` module (`copy_16`, `commit`, `wait_all`, `store_zero_16`, `max`, `fma`, `exp2`), the `repr(align(16))` struct read of Q, and the host `OnceLock` plumbing. `attention_split_v2` uses its own static shared symbol, separate from the prompt kernel's `.extern` dynamic one.
8. Overlap is shallow. `wait_group 0` runs after QK/softmax of the same tile, so K(next) and V(current) hide behind one tile of QK work, not two. If the profile shows exposed load latency, use a V double buffer (needs 64 KiB, dynamic shared) or `wait_group 1` with a third group.
