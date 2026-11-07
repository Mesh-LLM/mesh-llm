# FP8 paired producer-warp prefill tile at two stages (2026-11-07)

Status: DISQUALIFIED 2026-11-07. The output is nondeterministic in plain runs (see Discriminator below), so the kernel has a
correctness bug, not a sanitizer artifact. The code is uncommitted on top of HEAD 4a3814634.

## What it is

`MESH_SPECIALIZE_FP8_PREFILL_PAIR_PRODUCER_S2=off|on` (unset means `off`, and any other value, including a
non-Unicode one, fails startup) replaces only the default `t64r128` pair entry
`fp8_a8_prefill_tma_mxf8_pair` with the new `fp8_a8_prefill_tma_mxf8_pair_producer_s2`. That is the existing
`fp8_a8_prefill_tma_mxf8_pair_producer` body instantiated at two TMA stages. It mirrors NInfer's
`Fp8A8TmaMmaSchedule<64,128,128,2,4,2,1>` (288 threads, S=2), which the 106-row reference trace uses for the
paired QKV/Z projection (design: `waves/c2-prefill-w2/nvfp4-pair.md` section (b); review section 3).

| Property | Default pair | S3 producer pair (`T64_MAINLOOP=on`) | New S2 producer pair |
| --- | --- | --- | --- |
| Entry | `fp8_a8_prefill_tma_mxf8_pair` | `fp8_a8_prefill_tma_mxf8_pair_producer` | `fp8_a8_prefill_tma_mxf8_pair_producer_s2` |
| Threads | 256 | 288 | 288 |
| Stages | 3 | 3 | 2 |
| Dynamic shared | 74,816 | 74,816 | 49,216 (`S2_SHARED_BYTES`) |
| Launch bounds | none | `.maxntid 288` `.maxnreg 168` | `.maxntid 288` `.maxnreg 96` |

The 49,216 bytes are `2 * 24,576 + 64` with no alignment slack. Like `fp8_a8_prefill_tma_mxf8_s2`, the entry relies
on the dynamic shared extern being 1,024-byte aligned. `2 * (49,216 + 1,024) <= 102,400`, so two CTAs fit one SM's
shared memory. The 96-register cap makes `2 * 288 * 96 = 55,296 <= 65,536`, so two CTAs also fit the register file.
The 168 cap of the S3 producers would allow only one CTA. ptxas reported 79 registers uncapped for the S3 producer
(`fp8-prefill-t64-mainloop-20261102.md`). Whether the S2 entry stays at or under 96 registers without spilling,
and whether the driver actually makes two CTAs resident, is UNVERIFIED.

## Why the outputs should be bit-identical

`kernels/nvptx/fp8_a8_prefill_tma_producer.rs` now makes `produce`, `consume` and `run` generic over
`const STAGES`. The existing three entries call `run::<3>`, the same constant as the removed `const STAGES: u32 = 3`,
so their bodies are unchanged. The new entry calls `run::<2>`. `STAGES` only selects the shared slot
(`k_tile % STAGES`), the barrier addresses (`full::<STAGES>` and `empty::<STAGES>` from the parent) and the parity
(`(k_tile / STAGES) & 1`). Every consumer still waits for K128 tiles in order `0..k/128`, loads the same four K32
fragment steps, issues the same eight `mma_mxf8` per step into the same accumulators, and runs the same
`epilogue::Output` staging and finish. Matrix selection (`owns`) is identical to the S3 pair producer, and that
selection matches the default pair's block split. So each output element gets the same MMA chain and the same
scale/BF16 rounding as `fp8_a8_prefill_tma_mxf8_pair`. Two compile-time asserts cover the layout: four barriers fit
the 64-byte slot, and the 17,408-byte epilogue tile fits the two aliased stages.

With two stages, the producer waits on `empty` with parity `((k / 2) & 1) ^ 1`. The first two waits pass on fresh
barriers, and the consumers release each stage after their warp-synchronized reads. That is the same protocol as
S=3, just with a shorter wrap.

## Host wiring

All of it is in `src/kernels/cuda/stream_forward/fp8_prefill_tma.rs`:

- `parse_pair_producer_s2` reads `std::env::var_os`. Unset and `off` return false, `on` returns true, and anything
  else is an error. It has unit tests for unset, off, on, six junk values and non-Unicode bytes.
- `load_pair` replaces the inline pair loading in `Fp8Tma::new`. When the selector is false, it runs the same
  statements as before in the same order: it bails on `PAIR=on` without support, then
  `parse_pair(..) && pair_supported`, then `module.function(pair_kernel)` and `set_max_dynamic_shared(shared)`.
  When the selector is `on`, it requires that pairing is enabled and that `pair_supported` holds (mxf8, `t64r128`,
  global stages 3). Otherwise startup fails. It then loads the S2 entry at `S2_SHARED` (49,216).
- `Fp8Tma::pair_s2` records the choice. `pair_tile` returns the S2 shared bytes and 288 threads only when
  `pair_s2` is true, after the unchanged large-tile check. The launcher
  (`fp8_prefill_pair.rs` `fp8_prefill_group`) already takes the function, threads and shared bytes from the
  returned `Tile`, and the argument list is the same ABI as the default pair.
- Interaction: under `MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP=on` the S2 selector still replaces the pair entry.
  The single and triple entries keep their S3 producer forms.
- Report: `execution_report.rs` adds `fp8_prefill_pair_producer_s2` with `env`, `mode` (`off` or `on`) and, when
  on, the kernel, shared bytes, threads, register cap and driver `[registers, local bytes]`.
- Launch bounds: `src/kernels/ptx_launch_bounds/fp8_mainloop.rs` adds `S2_PAIR_KERNEL` with
  `S2_PAIR_MAX_REGISTERS = 96`. `launch_bounds` folds over the four existing entries at 168 and then the new entry
  at 96. The existing entries' headers are unchanged. `TRANSFORM_VERSION` is bumped to `fp8mainloop3` because the
  transform now covers one more entry. A unit test checks both pair headers, idempotence, and rejection of a
  168 header on the S2 entry.
- PTX build: the producer file is already compiled through `#[path]` from `fp8_a8_prefill_tma.rs`
  (`probes.rs:42` `mod fp8_a8_prefill_tma;`), so the new `#[no_mangle]` entry is emitted with no build-list edit.

## Default equality argument

With the selector unset, `parse_pair_producer_s2(None)` returns false. `load_pair` then returns
`(pair, false)`, where `pair` is produced by the previous statements unchanged. `pair_tile` skips the `pair_s2`
branch and returns `self.default_tile(pair)` as before. No other field, entry or launch changes. The only
additions are a new report key and the extra launch-bounds pass, which matches only
`.entry fp8_a8_prefill_tma_mxf8_pair_producer_s2(`. The parenthesis keeps it from matching the existing
`_pair_producer` entry.

## Measured (2026-11-07)

Evidence: `$RT/evidence/candidate-qual-galaxy-20261107-v1` (operator checks, sanitizers and the first 26 A/B
pairs; interrupted by an operator cleanup error, so it has no SHA256SUMS) and `candidate-qual-galaxy-20261107-v2`
(the remaining 16 pairs; SHA256SUMS present). Bundle: gates-v2 product (xtask 4adec23d, probes.ptx 7ce8ff8e) on
Carrack GPU0 (RTX 5090). Seven three-arm pairs (base | S2 | packed) per cell, with rotated order and a fresh process per
arm. Settings: MTP4, stream, capacity 40960, 64 output tokens, `pg19-8k` prefixes. All 42 pairs were token-identical
across all three arms, every admission passed, and comfyui-mcp was inactive before and after.

- **Operator check (plain):** 32/32 cases bit-identical to the default pair, both matrices, BF16 and the FP32 values;
  launch bounds applied (`.maxntid 288`, `.maxnreg 96`).
- **ptxas:** 80 registers uncapped and 96 at the cap, with 0 spill and 0 local either way.
- **Synccheck and racecheck:** 0 errors and 0 hazards, and the check passes 32/32 under both.
- **Memcheck:** memcheck reports 0 errors, but 11/32 cases are wrong on the S2 side (BF16 bit mismatches that also
  miss the FP64 reference). All cases at m <= 64 are clean; the failures are mostly `gdn_qkv_z` at m >= 65 plus
  `attention_k_v` at 2048. This looks like the memcheck-attached drift in
  `memcheck-state-drift-20261031.md` (producer-warp TMA kernels), not a race, but that is unconfirmed. Discriminator:
  `.omo/notes/s2-memcheck-discriminator.sh` (memcheck instrumenting S2 only, the default only, and nothing).

| Cell | S2 prefill ratio (range, faster pairs) | Packed prefill ratio (range, faster pairs) |
| --- | --- | --- |
| bf16/106 | 0.9972 (0.9772-0.9978, 7/7) | 0.9983 (0.9791-0.9988, 7/7) |
| bf16/192 | **1.0207** (1.0205-1.0214, 0/7) | 0.9987 (0.9981-1.0105, 6/7) |
| bf16/512 | 1.0001 (0.9917-1.0077, 3/7) | 1.0002 (0.9912-1.0007, 3/7) |
| fp8/106 | 0.9978 (0.9967-0.9982, 7/7) | 0.9977 (0.9972-0.9983, 7/7) |
| fp8/192 | **1.0203** (1.0062-1.0336, 0/7) | 0.9977 (0.9843-0.9990, 7/7) |
| fp8/512 | 1.0002 (0.9996-1.0083, 3/7) | 1.0001 (0.9998-1.0006, 2/7) |

Base prefill medians: 18.53/24.75/39.41 ms (bf16) and 18.49/24.92/39.80 ms (fp8) at 106/192/512 tokens. Decode
ratios stay within 0.9990-1.0009 for both arms in every cell.

Verdict: S2 helps only at 106 tokens (0.22-0.28%) and is consistently about 2% SLOWER at 192 tokens. Two stages hide
less latency once each SM gets more tiles, so a blanket opt-in is not useful. A row gate (<= 128 rows) could keep the
106-token gain, but that is an unmeasured new policy, and the memcheck mismatch must be explained first.

## Discriminator (2026-11-07)

Root `$RT/evidence/s2-memcheck-discriminator-galaxy-20261107-v1`, same bundle as above:

| Run | Result |
| --- | --- |
| plain 1 | FAIL: `gdn_qkv_z` m=2048 scaled, 308 BF16 / 352 FP32 (unrounded) mismatches on matrix 0 |
| plain 2 | FAIL: same case, 225 / 256 |
| plain 3 | pass 32/32 |
| memcheck, S2 only instrumented (`kns=..._s2`) | 12 cases fail, memcheck 0 errors |
| memcheck attached, nothing instrumented | 13 cases fail (m >= 65); BF16 mismatches with FP32 (unrounded) mismatches = 0 |
| memcheck, default only | no result: the `kernel=` filter syntax was rejected |

So S2 fails without any sanitizer (2/3 runs at m=2048), and memcheck's timing change widens the failure to every
m >= 65. Two symptoms: in plain runs the FP32 accumulators are wrong (mainloop data); under memcheck only the BF16 output
is wrong (epilogue staging tile). Both point at shared-memory reuse between the TMA stages and the 17,408-byte epilogue
tile at stage 0, or at barrier phase handling with only two stages. Whether the 3-stage producer
(`MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP`), which shares `run::<STAGES>`, has the same latent defect is UNKNOWN.

## Source analysis (2026-11-07, read-only, not yet confirmed on a GPU)

- **Trigger is co-residency.** Failures occur exactly when the grid exceeds the 5090's 170 SMs, so two S2 CTAs share an
  SM. The grid is `ceil(m/64) * (n0+n1)/128`: `gdn_qkv_z` is 128 CTAs at m <= 64 (passes) and >= 256 at m >= 65;
  `attention_k_v` exceeds 170 only at m = 2048. That gives 12 + 1 = 13 failing cases, matching the memcheck run.
- **In-CTA protocol checks out.** Full/empty parity, epilogue aliasing (the last tile is in stage 1, the epilogue tile
  covers stage 0 only), producer exit and `finish()` ordering are all correct.
- **Layout margin is 32 B.** Stages [0, 49152), full barriers at 49152/49160, empty barriers at 49168/49176, last byte
  used 49183, allocation 49,216. An overflow needs the link-time `.extern .shared .align 1024` base to be at least
  48 B short of 1024-aligned. That would explain both symptoms (barrier writes landing on a neighbour CTA's stage data
  or epilogue tile) but contradicts `.align 1024` and the passing 2-stage `mxf8_s2` sibling. Unproven.
- **3-stage producer entries are not affected.** They carry 1,040 B of slack and cannot co-reside (288 threads x 168
  registers, 74,816 B), so the T64_MAINLOOP opt-in is clear of this trigger.
- **No slack fix fits.** `S2_SHARED_BYTES += 1024` gives 2*(50,240+1,024) = 102,528 > 102,400, which trips the
  2-CTA assert. The 2-CTA ceiling is 50,176 B, while covering any 16-aligned shift needs 50,192.
- **Discriminating GPU tests:**
  1. Dump `shared_base() & 1023` per CTA, or read the SASS constant.
  2. Run 10 plain check runs with `CANDIDATE.shared = 52,224`, which forces 1 CTA/SM.
  3. Log mismatch (token, column) coordinates for 32 B or row-0 clustering.

## Not done (required before any promotion)

- Build the NVPTX crate, ptxas resources for the new entry (registers at or under 96, zero spill or stack), and
  driver resources at load.
- Operator check: bitwise BF16 and non-null FP32 planes against `fp8_a8_prefill_tma_mxf8_pair` and the S3
  producer pair, using two distinct matrices and asymmetric widths, M = 1, 63, 64, 65, 106, 127, 128, 192 and
  K = 512, 5120, 6144, 17408, with null raw pointers and the matrix-boundary block.
- All four compute-sanitizer tools with nonzero coverage, especially the 42-row tail at M=106, the two-stage
  parity wrap and the consumer-only epilogue barrier after the producer warp exits.
- Two-CTA residency (ncu), per-launch nsys duration across seven alternating 106/192-row pairs, and token identity.
  The S3 producer's 0.9930 whole-prefill ratio does not transfer to this entry.

## Operator check

`cargo xtask specialize fp8-prefill-pair-s2-check <probe args>` (`src/kernels/cuda/fp8_gemm_tail_trial/pair_s2.rs`)
loads the module through `Module::load`, which applies `ptx_diagnostics::prepare_ptx`, the runtime's launch-bounds
transform. It runs `fp8_a8_prefill_tma_mxf8_pair` (256 threads, 74,816 B) and the S2 entry (288 threads, 49,216 B)
on identical operands for the two pairs the prefill path launches: GDN `qkv`+`z` (10240+6144, K=5120) and attention
`k`+`v` (1024+1024, K=5120). It covers M = 1, 64, 65, 106, 128, 129, 192 and 2048, each once with unit scales and null
FP32 planes and once with non-unit row and weight scales and both FP32 planes on, for 32 cases. A case passes only
when both matrices show 0 BF16 bit mismatches and 0 FP32-plane mismatches, intact guards, finite outputs, untouched
null planes and no host FP64 oracle failure at `fp8_gemm_tail::tolerance`. The run passes only when every case passes,
the prepared S2 header is exactly `.maxntid 288, 1, 1` / `.maxnreg 96`, and the S2 driver resources show
`local_bytes == 0` and `registers <= 96`. Nothing has run yet. The S3 producer pair, the K = 512/6144/17408 widths and
M = 63/127 from the list above are not part of this check.
