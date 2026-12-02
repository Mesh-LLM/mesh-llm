# Prefill wave 3: FP16 V cache (bit-identical), wave-2 harness fixes (2026-11-14)

## Wave 4: classified append and round policy

Wave-3 scratch e6dbb5362 is the comparison base. A real 106-token request under
`KV_V_FP16=on` failed on 11 non-exact V values. Wave 4 adds
`MESH_SPECIALIZE_KV_V_FP16=round`, default remains `off`. The classified append
entries `attention_kv_append_v_fp16_classified[_position]` store the same RNE
FP16 words and update three cumulative u32 counters: overflow including infinity,
subnormal loss, and NaN. `on` rejects every counted value; `round` permits only
subnormal loss. All forward completion paths check before committing the cursor.
No reader changes. Infinity is rejected even though the old strict readback guard
accepted it: non-finite V corrupts attention. Counters are never reset on rollback.
Execution reports name the policy and each count, including download errors.

Host evidence: macOS library 1331 passed and Linux container library 2163 passed;
the exhaustive classifier and off/on/round policy tests pass. PTX comparison against
the retained pre-wave-4 build, SHA256
`9bba8921e270953e440692c945932b87ab9226bc398950984558e455dd2b9634`,
shows exactly the two classified append entries added, zero removed, zero existing
entry bodies changed. Evidence: `.omo/evidence/wave4/ptx-entry-diff.txt`.
The retained baseline is byte-identical to wave 3's `probes-new.ptx`; wave 3b's
startup repair changed host code only. GPU output/ptxas/sanitizer/NLL checks are
unrun under the no-GPU constraint. Miri cannot execute the NVPTX inline assembly.

The non-NaN conversion matches NInfer's `cvt.rn.f16.bf16`: exact BF16 widening,
then `cvt.rn.f16x2.f32`, RNE without clamp or flush. The shared device classifier
is tested against the independent FP64 half-lattice oracle for all 65,536 words.
The `round` exact-check section compares all supported readers against BF16
readers supplied host-rounded V, with zero BF16/FP32-word tolerance. The rounded
BF16 source is exact because only tiny BF16 values lose precision on finite
FP16 conversion. Separate hostile data checks all counters and rejection, including
NaN and infinity, through value and position appends. GPU checks remain unrun.

## FP8 KV acceptance arithmetic comparison

Read-only source inspection on Carrack, pinned directory
`ninfer-pin-2c94555b-galaxy-20261108-v1` under the supplied parity4 resume root.
Reference paths below are relative to that source. Draft FP8 KV is already ruled
out by the lead. Observed acceptance remains ours 2.84 versus NInfer about 3.22;
this inspection identifies arithmetic differences, not a measured cause.

| Arithmetic | Pinned NInfer | Ours |
| --- | --- | --- |
| Scale granularity | `ops/common/quant/fp8.cuh`, grouped verify: one FP16 scale per token/head D256 K or V; one FP32 query scale per D256 query after normalized Hadamard | Same granularity (`kv_fp8_hadamard.rs`, `kv_fp8_verify_v2/query.rs`) |
| Cache code formation | FP16-RNE of clamped absmax/448, then reciprocal of represented scale, multiply each value, saturated E4M3 RNE; zero row scale 0 | Half scale rounded upward whenever represented scale * 448 < absmax; zero row scale 1; divide each value by represented scale. Thus cache codes and scales can differ before attention |
| Query code formation | `kernels/causal/fp8/grouped_mma.cuh:189-210`: reciprocal of FP32 scale, then multiply | `query.rs`: FP32 divide per value; zero query scale 1 versus 0 |
| K dequant order | FP8 QK MMA with FP32 accumulators, then multiply score by Q-scale * K-scale, then attention scale (`grouped_mma.cuh:330-368`) | Same order (`tile.rs::scores`, `State::update`) |
| V dequant order | E4M3 -> FP16 pair, multiply FP16 pair by represented FP16 V scale before PV | Same in v2 (`tile.rs::dequant_half`); legacy grouped path used FP32 V-scale multiplication |
| PV accumulation | One RNE FP16 P plane, FP16 V, FP32 MMA accumulation; accumulator rescaled per tile | Same in v2 |
| Softmax denominator | Quad-reduce tile sum first, then explicit FP32 FMA `l = fma(l, alpha, tile_sum)` (`grouped_mma.cuh:403-406`) | Accumulates lane-local sums over tiles with multiply/add, then quad-reduces once at store. Different reduction and rounding order |
| exp | `softmax.cuh::causal_exp_difference`: exp2 approximation of `(score - maximum) * log2(e)` | Same expression and `ex2.approx.f32` in v2; natural merge uses the same exp-difference form |

Best single experiment: match represented cache-scale selection and code formation
to the reference, removing upward scale bias and using reciprocal multiplication.
It changes every cached target K/V row and therefore can explain persistent drift
more directly than the denominator's last-bit reduction differences. This is a
hypothesis; only matched acceptance and NLL runs can rank it empirically.
No selector implemented: making this a coherent cache format requires all target
append, fused attention-preparation, direct/decode and prompt paths to agree, with
new independent codec cases and continuation contracts. A verify-only switch
cannot repair already-quantized cache codes. That exceeds a small bounded change.

## NLL gate plan

Use `.omo/notes/fast-default-revert/c2/c2-nll-rescore-fast-v1f.sh` as the scoring
template, in a new candidate runner and evidence directory. Do not change or reuse
its retained evidence. Build one fresh product/PTX pair and bind PRODUCT, TREE,
PTX, XTASK_SHA256 and PTX_SHA256 to that pair. Add
`MESH_SPECIALIZE_KV_V_FP16=round` to both candidate `OPT_ENV` and recorded `OPT_IN`,
alongside the two existing FP8-prefill opt-ins. Restrict this candidate to BF16 KV:
round conflicts with FP8 KV, so KVS=(bf16), the manifest/export subset must declare
the corresponding 30 NLL rows instead of requiring the original 60. An FP8 control
run remains a separate unchanged arm, never a round result.

Keep the off arm explicitly KV_V_FP16=off and prevent candidate environment leakage.
For each window 512/4096/8192 and all four frozen 12,288-token streams, retain
off/on/repeat/on-decode/repeat-decode and both comparisons. Preserve the four GDN
off keys on the exact control, fast-default candidate dispatch, stride window/2,
full-logit hashes, reference/corpus hashes, repeatability, 2-nat tail and every
existing comparison gate, including NLL relative increase <= 0.001 and the pinned
NInfer same-dtype comparison. Record round policy and three counters in execution
receipts, require overflow=nan=0, allow counted subnormal loss. Also compare round
against the same fresh fast-default KV_V_FP16=off product to isolate this selector
from the exact-control schedule difference. A strict `on` arm that refuses values
is a retained refusal, not a quality score. No GPU scoring was run in wave 4.

Design: `.omo/notes/prefill-mtp0-gap/DESIGN.md` section A; progress
`.omo/notes/prefill-mtp0-gap/WAVE3-PROGRESS.md`. Base 7a1fcb4af plus the uncommitted
fast-default and wave-1/2 tree (content of candidate 6215e12ea). Host only: macOS arm64 and the
aarch64 Linux container; NVPTX via nightly-2026-09-25 (`just specialize-ptx`). **No GPU run,
no ptxas run, no timing, no sanitizer by this worker.** The new exact check is written, not
run.

## Motivation

A-0 on 6215e12ea (`prompt-v-convert-timing`, 0 bit mismatches): the tiled prompt kernel without
its per-key-block BF16->FP16 V pass (`attention_prompt_bf16_tiled_vf16`) ran at 0.924x (2K),
0.887x (16K) and 0.862x (32K, -1.29 ms per launch) of today's kernel. Today's kernel rounds every
staged V block to FP16 with `cvt.rn.f16x2.f32` before the PV MMA, so storing V as FP16 at append
with that same instruction gives prompt attention identical bits. DESIGN A3 assumed the decode
and verify readers would then become CHANGED. This wave makes them bit-identical instead.

## V-reader analysis

Readers the stream forward can launch on a BF16-KV target cache, and what each does to V today:

| Reader (rows) | Today | FP16-V form | Bits |
|---|---|---|---|
| `attention_prompt_bf16_tiled` (>= 9) | BF16 -> FP32 (shift) -> `cvt.rn.f16x2.f32` -> FP16 `mma` | `attention_prompt_bf16_tiled_vf16`: no convert pass | identical for every value (same instruction at append) |
| `attention_split_fine_bf16_v2` (1, decode v2 default; 2..=8 fine/v2 verify) | BF16 -> FP32 by `<< 16`, FP32 FMA | `attention_split_fine_vf16_v2`: FP16 -> FP32 by `cvt.f32.f16` | identical iff the FP16 word reads back as the BF16 value |
| `attention_split_fine_bf16_mma` (2..=5, default `Auto` with BF16 KV) | BF16 V straight into BF16 `mma` (`ldmatrix.trans`) | `attention_split_fine_vf16_mma`: each thread rewrites its own staged chunks FP16 -> FP32 (`cvt.f32.f16`) -> BF16 (`cvt.rn.bf16x2.f32`) before the publishing barrier | identical iff readback is exact (then the value is a BF16 value and RNE restores its bits) |
| `attention_split_reduce_bf16[_v2]`, `fp8_kv_verify_v2_merge` | FP32 workspace only | unchanged | identical |
| `attention_split_decode_bf16` (v1 decode), `attention_split_bf16` / `_fine_bf16` (v1 verify), `_v2_qcache`, canonical lift (`attention_split_canonical*`), causal/online/staged/warp/unrolled profiles | BF16 V in FP32 or FP64 | none | **rejected under `on`** (no FP16-V form; startup error names the reader) |
| MTP draft attention (`mtp.attention.{k,v}`, BF16 or FP8) | separate cache | none needed | draft cache stays BF16/FP8; `on` touches only the target |
| FP8 KV (codes + scales) | separate format | none | `on` with `KV_DTYPE=fp8` is rejected (`Fp8Conflict`) |
| Legacy resident forward (`resident_attention_core`) | BF16 readers | none | `on` rejects `ResidentForward` |

**When is BF16 -> FP16 exact?** BF16 has 8 significant bits, FP16 11. The FP16 word reads back as
the identical FP32 value for: zeros (sign kept), infinities, every |v| in [2^-14, 65504] (all 30
binades), and subnormal-range values that are multiples of 2^-24 (always true at |v| >= 2^-17,
partially below). It is not exact for: finite |v| >= 65536 (BF16 cannot hold 65505..65535, so
the largest exact BF16 is 65280; 65536 and above become infinity), BF16 values in
(0, 2^-14) with bits below 2^-24 (rounded or flushed to FP16 subnormals), and NaN (payloads).
Proven exhaustively over all 65,536 BF16 words by the host test
`readback_is_exact_exactly_inside_the_fp16_lattice` (8,706 exact words).

So the v2 and MMA readers **cannot be bit-identical for all possible values**. They are for every
value inside the FP16 lattice above, which is where real V lives (the prompt path already
requires V within FP16 range: `attention_prompt_bf16_tiled` safety contract).

**Minimal safe rule implemented: a guard counter with hard failure (no fallback).** The guarded
append (`attention_kv_append_v_fp16_guarded[_position]`) converts each V element with the prompt
kernel's `cvt.rn.f16x2.f32`, reads it back with `cvt.f32.f16`, and if the FP32 bits differ from
the BF16 source it adds one to a device u32 (`red.relaxed.gpu.global.add.u32`). The counter is
per forward object and never reset. Every forward (eager, pending/pipelined, graph decode)
reads it after completion and **fails before its cursor commits** if it is nonzero. There is no
silent fallback: once a rounded V is stored its BF16 source is gone, and no reader may consume
it as if it were exact. A prefill-only restriction would not help: the decode and verify readers
read prompt V too.

## Selector

`MESH_SPECIALIZE_KV_V_FP16=off|on` (default `off`, malformed values fail, process-fixed).
`on` requires and checks at stream construction (each unmet item names its reader):
`KV_DTYPE=bf16`, `ATTENTION_PROFILE=split-decode`, the v2 M=1 decode partial (default), the fine
v2 verify partial (defaults), `VERIFY_ATTENTION_QCACHE` off (default), ordinary-exact verify
attention off (default), the tiled NInfer prompt attention (default). The default fast stack
satisfies all of them. The `SessionVFormat` of a `StreamForward` under `on` binds exactly the
seven FP16 accesses (`kv_v_format::stream_fp16::ACCESSES`); construction rejects a partial set,
and `ensure_same_storage` rejects copying state between a BF16 and an FP16 session.
Target states (`ResidentState::new`, `new_whole_zero`) take the same contract
(`SessionVFormat::target`). Memory: unchanged (FP16 and BF16 are two bytes; same regions, same
extents, same arena).

## Device entries

| Entry | Body |
|---|---|
| `attention_kv_append_v_fp16_guarded[_position]` | `attention_kv_append_v_fp16` + readback compare + counter; PDL wait first / trigger last; position form reads `past` after the wait |
| `attention_split_fine_vf16_v2[_position]` | the v2 body with `accumulate::<true>`: V via `cvt.f32.f16` |
| `attention_split_fine_vf16_mma[_position]` | the MMA body with `compute::<true>`: own-chunk FP16->BF16 rewrite between `cp.async.wait_group` and the barrier |

The BF16 v2 and MMA entries became `dispatch::<false>` / `compute::<.., false>` instantiations
of the same const-generic bodies. **PTX identity** (normalised body diff of a `probes.ptx` built
before any wave-3 edit vs after; virtual registers, labels, comments, local depot, anonymous
constant and switch-table numbering stripped; `.omo/evidence/wave3/ptx_entry_diff.py`): 6 new
entries, 0 removed, **0 changed**. Every existing entry, including `attention_split_fine_bf16_v2`,
`_mma`, `attention_kv_append[_position]`, `attention_prompt_bf16_tiled[_vf16]`, compiles to the
same PTX. New-entry instruction counts: guarded append 1 `cvt.rn.f16x2.f32`, 1 `cvt.f32.f16`,
1 `red.relaxed`; vf16 v2 96 `cvt.f32.f16`, 0 `mma`; vf16 MMA 8 `cvt.f32.f16` + 20
`cvt.rn.bf16x2.f32` (loop body), 128 `mma.sync` (as the BF16 entry).

## Exact check

`xtask specialize kv-v-fp16-exact-check --ptx PATH --device N --output NEW_FILE`
(`cuda/kv_v_fp16_trial.rs`). Per context (2K = 2,048 and 32K = 32,768 positions, capacity
+6), both arms append the same BF16 K/V in 2,048-row chunks and run every chunk's prompt
attention, then append one decode row and a five-row verify and run each through the v2 partial
(by value and by device position) and, at rows 2..=5, the MMA partial (both forms), each with
its production merge. Zero tolerance on every BF16 and FP32 output word; K cache bytes equal;
the `on` V cache must equal the host RNE FP16 image of the `off` cache
(`reference/attention_v_fp16.rs`, independent lattice search); KV plane bytes equal; guard
counter 0. Unwritten outputs use the two-poison rule. Third way: host FP64 attention
(`attention_v2_reference::compare`, the established split-attention gate) on the `off` decode
and verify outputs. Adversarial pass per context: every 97th V word out of range (65536,
-98304, sub-2^-24 BF16, a BF16 subnormal); the guard count must equal the host count and be
nonzero (the stream forward would reject it). Covers append by value and by position (the
verify append of the `on` arm uses the position entry).

## Wave-2 harness fixes (test code only)

From Carrack `evidence/wave2-gpu-galaxy-20261114-v1/checks` (6215e12ea):

- `nvfp4-tma-ws-exact-check`: `all_passed` false only from `reference_unwritten_words` 1-2 per
  SwiGLU case (0xa5a5 is a valid BF16 value); all 52 arms had 0 mismatches. Now the `_ldm`
  reference runs again over poison 0x5a; a word is unwritten only if it holds 0xa5a5 in run 1
  and 0x5a5a in run 2, and the rerun must otherwise be bit-identical. Same rule applied to
  `attn-prep-qk-v2-exact-check` and `fp8-grouped-reduce-v2-exact-check` (passed on that run, but
  had the same latent bug). Others compare bytes or never-written planes, use two poisons
  already (`canonical_*` three-way), or poison with NaN (`prompt-v-convert-timing`).
- `nvfp4-tma-ws-timing`: panicked slicing the 2,048 x 5,120 residual with the SwiGLU output
  size (m x 17,408). The residual is uploaded only for the down projection now; SwiGLU's ABI
  has no residual slot.
- `fp8-prefill-wave2-timing`, `attn-prep-qk-v2-timing`: every arm was timed, but the reports
  had no `all_passed`, and `run_probe` fails any report without `all_passed == true`. No launch
  bound or resource guard was involved. `cuda/timing_verdict.rs` sets `all_passed` when every
  arm has a positive finite median (`all_passed_scope` says correctness is the exact check);
  also used by `nvfp4-tma-ws-timing`.

## Defaults changed

- B-2 `MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP_HINT` now defaults `on` (follows the producer
  mainloop when unset; `off` selectable; explicit `on` with `MAINLOOP=off` still errors). Lead
  A/B on 6215e12ea: tokens identical, prefill -0.20..-0.29%, 0 MiB (wave-2 finding table).

## Unverified

- Every GPU check, ptxas registers/spill of the new entries (the vf16 MMA rewrite adds a
  per-thread loop of 16 chunks before the barrier: its time cost on verify is unmeasured),
  sanitizers, and the A/B of `KV_V_FP16=on` (expected: the A-0 prompt saving, -1.29 ms per
  32K-chunk launch, minus the append readback; decode/verify should be time-neutral for v2, a
  small cost for MMA rows 2..=5).
- The guard covers values written by this forward object's appends. Prefix-checkpoint
  restores copy V bytes between same-format states only (`ensure_same_storage`), so a restored
  FP16 cache came from a guarded append of the same process configuration.
