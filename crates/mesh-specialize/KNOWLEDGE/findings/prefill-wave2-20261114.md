# Prefill wave 2, bit-identical items, and the FP8-KV MTP4 decode gap (2026-11-14)

Design: `.omo/notes/prefill-mtp0-gap/DESIGN.md` sections A-F and I. Wave-1 result
(candidate 45a260ea1e): prefill moved by at most 0.75%; decode is at parity or better.
Remaining prefill gaps: mtp0 106 1.003, mtp0 32K 1.046, mtp4-bf16 8K 1.036.

Base revision 7a1fcb4af plus the uncommitted wave-1 and fast-default tree. Host only:
macOS arm64 and the aarch64 Linux container; NVPTX via nightly-2026-09-25 (`just
specialize-ptx`). **No GPU run, no ptxas run, no timing, no sanitizer by this worker.**
Every exact check and timing below is written, not run.

## PTX identity of the defaults

The default entries' PTX was compared against a baseline `probes.ptx` built before any wave-2
edit (virtual registers renamed in order of first use, labels and comments stripped,
`.maxntid`/`.maxnreg` lines ignored; script `.omo/evidence/wave2/ptx_body_diff.py`):

| Entry | Result |
| --- | --- |
| `fp8_gemm_tail_partial_producer` (default 128x256 mainloop) | identical |
| `fp8_a8_swiglu_prefill_tma_t128r256` (default FP8 SwiGLU) | identical |
| `fp8_gemm_tail_partial`, `fp8_a8_prefill_tma_mxf8_t128r256_pair` | identical |
| `attention_prompt_bf16_tiled` (default BF16 prompt attention) | identical |
| `attention_prep_qk_fused`, `attention_gate_fused` | identical |
| `nvfp4_a4_{swiglu,linear_add}_prefill_tma_ldm` (default NVFP4 MLP) | identical |
| `nvfp4_a4_linear_add_prefill_tma_ws2` | identical |
| `nvfp4_a4_{swiglu,linear_add}_prefill_tma_ws` (opt-in) | one inverted branch predicate (`setp.eq`+`@!p` to `setp.ne`+`@p`), same control flow |

Two earlier drafts that shared code with the defaults (a generic `entry::<HINT>` for the tail
producer, a shared SwiGLU `store` fn, a `CONVERT` const in the tiled prompt kernel) changed the
default PTX (operand order, or `mul.rn` scheduling in the prompt kernel). They were reverted in
favor of separate entry bodies, so the production entries' code generation is untouched.

## Items

| ID | Status | Selector (default) | Exact check | Timing |
| --- | --- | --- | --- | --- |
| C-1/D-1 | done; **rejected: slower on the model** | `MESH_SPECIALIZE_NVFP4_TMA_WS=off\|on\|down\|swiglu` (`off`) | `nvfp4-tma-ws-exact-check` | `nvfp4-tma-ws-timing` |
| C-2 | done; **rejected: slower on the model** | `MESH_SPECIALIZE_NVFP4_TMA_WS_HINT=off\|on` (`off`; needs WS) | same | same |
| B-2 | done; **default `on`** (wave 3) | `MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP_HINT=off\|on` (`on` with the producer mainloop) | `fp8-prefill-wave2-exact-check` | `fp8-prefill-wave2-timing` |
| B-1 | done | `MESH_SPECIALIZE_FP8_SWIGLU_PRODUCER=off\|on\|hint` (`off`) | same | same |
| A-0 | done (falsifier) | none; entry never routed | output equality inside the timing | `prompt-v-convert-timing` |
| E-3 | done (Q/K part) | `MESH_SPECIALIZE_ATTN_PREP_QK=v1\|v2` (`v1`) | `attn-prep-qk-v2-exact-check` | `attn-prep-qk-v2-timing` |
| FP8 merge | done | follows `MESH_SPECIALIZE_ATTENTION_REDUCE` (`v2`) | `fp8-grouped-reduce-v2-exact-check` | `attention-reduce-v2-exact-check` (synthetic merge timing) |
| A-3 | skipped | | | |
| E-3 gate in place | skipped | | | |
| E-4, B-4, F | skipped | | | |

### C-1/D-1: 384-thread warp-specialized NVFP4 SwiGLU and down-add

The `_ws` entries already exist (October, rejected for 300 B spills at the 168-register cap).
DESIGN.md C3 measured today's PTX offline at 168 registers and 0 spill.

- Loader: `ptx_launch_bounds/nvfp4_tma_ws.rs` gives the `_ws` and `_ws_hint` entries
  `.maxntid 384, 1, 1` plus `.maxnreg 168`. Before this change, the runtime loader applied no
  bound to `_ws`; only `just specialize-ptx` inserted `.maxnreg 168`. A legacy header is
  completed in place, and any other header is rejected. `TRANSFORM_VERSION` gains `nvfp4ws`.
  `just specialize-ptx` now writes the same two lines.
- Host: `WS` is now per kernel (`down` or `swiglu` swaps only that kernel; the other keeps
  `_ldm`), as DESIGN C-1 step 4 asks. `on` keeps its old routing. Construction fails unless the
  driver reports <= 168 registers, `local_bytes == 0` and >= 384 threads (DESIGN C3: "must also
  require local_bytes == 0").
- Bits: the `_ws` consumers use the same operands, K order, MMAs and epilogue as `_ldm`
  (documented on each entry; the October trial was bit-identical).
- Check: every BF16 word of `_tma`, `_ws` and `_ws_hint` must equal `_ldm` at N=17,408/K=5,120
  (rows 256, 257, 511, 1023, 1024, 2047, 2048) and N=5,120/K=17,408 (rows 1024, 1025, 2047,
  2048, plus in place at 1025 and 2048), with guard bands. Resource gate: `_ws*` <= 168
  registers, 0 local bytes.

### C-2: suspend-hinted `_ws` waits

`_ws_hint` entries: `produce::<true>` / `consume_ws::<true>` route both mbarrier waits through
`ptx::wait::<true>`, which is `mbarrier.try_wait.parity ..., 0x989680` (NInfer
`pipeline.cuh:87-100`). A wait returns only after the same phase completes, so every value
read afterwards is the same. Hinted entries have 2/2 hinted waits; unhinted have none.

### B-2: suspend-hinted 128x256 producer mainloop

`fp8_gemm_tail_partial_producer_hint`: the default producer body as `run::<true>`. Both waits
(consumer full, producer empty) are hinted: 8 hinted, 0 plain; the default entry has 0 and 8.
The host loads it under the selector, only with the producer mainloop on, with a <= 168-register,
0-local guard. The check covers all five 128x256 prefill shapes (GDN qkv+z pair, Q+gate,
K+V pair, K=6144 output, K=17,408 down) at rows 193/1024/2047/2048, split and unsplit plans,
BF16 and raw FP32 planes, plus the host FP64 oracle.

### B-1: producer-warp FP8 SwiGLU

`fp8_a8_swiglu_prefill_tma_t128r256_producer[_hint]`: the Bulk tile's maps, `issue` order and
SwiGLU store run on the tail producer's mainloop (288 threads; warp 8 lane 0 waits empty and
issues; the consumers wait full, run `Bases::step` column-outer, and arrive empty). The lane
mapping (`token0 = thread/128*64`, `row0 = (thread/32 % 4)*64`) and the per-accumulator K32
order equal the 256-thread entry, so the accumulators and outputs are the same. Bounds come
from `fp8_mainloop::KERNELS` (288 / 168). The host needs `FP8_SWIGLU_TMA=bulk` and guards
registers and local bytes. Check: bitwise against `fp8_a8_swiglu_prefill_tma_t128r256` at rows
193/512/1025/2047/2048; the third way is `fp8_a8_swiglu_prefill_mxf8` at the existing
one-BF16-ULP bound.

### A-0: BF16->FP16 V conversion falsifier

`attention_prompt_bf16_tiled_vf16` is a copy of the tiled entry without `convert_v`. It reads
a V cache that is already FP16. `prompt-v-convert-timing` runs both kernels on the same Q/K and
the same represented V (host RNE FP16 via `reference/attention_v_fp16.rs`). Rows are 2048 and
past is 0, 2048, 14,336 and 30,720. Outputs must match word for word, which also proves the
pass is the only difference. The report gives the per-launch medians, the ratio, the
conversion delta per key-block step, and `a3_proceeds` (vf16 time / NInfer's 8,685.3 us < 1.01)
at past 30,720. That is DESIGN.md's decision rule. Never routed.

### E-3 (Q/K part): register-resident attention prep

`attention_prep_qk_fused_v2` normalizes from the vector-loaded pairs and the vector-loaded norm
weights, instead of scalar reloads per channel (twice for RoPE channels). With rotary 64, the
RoPE partner of channel `col` (pair slot 0) is `col ^ 32` in lane `lane ^ 16`, so it is
fetched with one `shfl.sync.bfly 16` of the packed rounded pair. Each channel still computes
`mul(mul(x, inverse), add(1, w))` and rounds once, then runs the same RoPE product, add and
rounding, so Q, K and gate words equal v1. The host routes v2 only for rotary 64 and 4-byte
aligned norm weights. Check: zero tolerance on Q, K and gate at 24/4 heads, width 256,
rotary 64, rows 1/7/9/64/255/2047/2048.

## Model A/B on 6215e12ea (lead, 2026-11-14)

Evidence: Carrack `evidence/wave2-gpu-galaxy-20261114-v1/` (`mtp0-32k-*`, `mtp4-8k-*`,
`mtp4fp8-8k-*`, raw.json + peak-memory.json per arm; `checks/` for the operator runs). Tokens
identical in every arm; arena change 0 MiB. Lead's reading: B-2 -0.22% at 32K, -0.16% at 8K,
-0.22% at FP8 8K; WS +1.7% at 32K, +2.7% at 8K; SWP, QK and WQ within +-0.3%. Single-repetition
`prefill_seconds` deltas against arm `D` recomputed by wave 3 from those raw.json files
(`.omo/evidence/wave3/wave2-ab-deltas.txt`; D2, a second default arm, moves -0.27..+0.03%,
which is the noise floor):

| Arm | mtp0 32K prefill | mtp4 8K prefill | mtp4 FP8-KV 8K prefill | Decode (all cells) | Decision |
|---|---|---|---|---|---|
| D2 (default repeat) | +0.03% | -0.27% | -0.06% | -0.18..+0.03% | noise floor |
| B-2 `FP8_PREFILL_MAINLOOP_HINT=on` (MLH) | -0.20% | -0.29% | -0.25% | -0.00..+0.02% | **default `on`** (wave 3; `off` selectable) |
| C-1/D-1 `NVFP4_TMA_WS=on` (WS) | +1.69% | +2.53% | +2.15% | -0.10..+0.05% | **rejected: slower on the model**; stays opt-in, not deleted |
| C-2 `NVFP4_TMA_WS_HINT=on` (WSH) | +1.67% | +2.26% | +2.35% | +0.02..+0.03% | **rejected: slower on the model** |
| B-1 `FP8_SWIGLU_PRODUCER` (SWP) | +0.02% | -0.04% | -0.33% | -0.08..+0.09% | stays off (within noise) |
| E-3 `ATTN_PREP_QK=v2` (QK) | +0.08% | -0.16% | -0.26% | -0.03..+0.03% | stays off (within noise) |
| `MTP_FP8_WARP_QUERY=on` (WQ, FP8 cell only) | | | -0.12% | 172.28 vs 172.02 tok/s (+0.15%) | stays off |

The NVFP4 WS operator timing (`nvfp4-tma-ws-timing`) did not run on 6215e12ea because of a
harness bug (SwiGLU timing sliced the down-projection residual; fixed in wave 3), so the
model-level slowdown has no operator breakdown yet.

## Skipped (not bit-identical, or not bounded here)

- **A-3, FP16 V cache.** Decode and verify read V through FP16, which changes rounding
  (DESIGN A3). Not implemented, as instructed. A-0 decides whether it is worth an NLL gate.
  Superseded in wave 3 by a bit-identical form (`prefill-wave3-vf16-20261114.md`).
- **E-3, gate read in place** (drop the 6,144-wide gate copy). This is bit-identical, but the
  copy's destination `attn.qp.gate` is a planned buffer that the unfused gate and the planner
  read. Dropping it needs an ABI change of `attention_gate_fused` (row stride), a lifetime
  change for `attn.q.values`, and a new planner hook. That is a separate, larger change.
  Expected saving: below 1 ms at 32K.
- **E-4** (reciprocal FP8 quantize), **B-4** (fused Q|K|V tail split) and **F** (cheaper
  SiLU): CHANGED arithmetic per DESIGN.md. Skipped.
- **E-1 / E-2:** wave 1 (E-1 is now default on; E-2 was rejected as default).

## FP8-KV MTP4 decode: why it is still ~10% short

New datum (lead, fast default): FP8 MTP4 8K decodes at about 171.6 tok/s against NInfer's
190.5 (0.90x). BF16 MTP4 8K is ahead (179 vs 171). Code and KNOWLEDGE read for this section:
`kv_fp8/direct.rs`, `kv_fp8_verify_v2.rs`, `kv_fp8_verify_v2/merge.rs`,
`resident_attention_draft_fp8.rs`, `native_draft_graph/attention.rs`, `pdl.rs`, and the
findings `kv-fp8-verify-v2-20261024`, `ninfer-stage3-20261024`
(`evidence/stage3-20261024/round-attribution-allflags.md`), `mtp-fp8-warp-query-20261105`,
`verify-attention-grouped-20261030` and `fast-verify-default-20261113`. No new trace exists,
so the gap is not attributed by measurement.

1. **The target verify merge is not the cause.** `fp8_kv_verify_v2_merge` already has NInfer's
   shape (`merge.cuh:12-110`): parallel max and denominator over splits, one weight per split,
   one weighted sum per channel, and SM-count split rule `slots(capacity, 170)` = 42 at 32K.
   The stage-3 attribution put target verify attention at +0.06 ms/round at 32K after R6a
   (`round-attribution-allflags.md`, roles table). There is no bit-identical lever left in it.
   Its arithmetic already differs from v1, so any further change is CHANGED.
2. **The FP8 path did not get G-1.** In the FP8-KV path, the two other merges still used the
   serial v1 reduce (`attention_split_reduce_bf16`), unconditionally:
   - the MTP draft layer's attention (graph `native_draft_graph/attention.rs::finish`, eager
     `resident_attention_draft_fp8.rs`), which runs every draft step, four per MTP4 round, at
     85 slots;
   - FP8 M=1 target decode (`kv_fp8/direct.rs`, `REDUCE_KERNEL`).
   G-1 (`attention_split_reduce_bf16_v2`, default since the wave-1 A/B, +1.22% decode at 32K)
   was wired only into `SplitAttention`, the BF16 path. The v1 merge walks all 85 slots
   serially per channel thread, with two `ex2` per live split, at about 18.7 us per launch
   at capacity 40,960 (DESIGN G-1 measured on BF16). Four draft merges per round is about
   0.05-0.075 ms of a round. That is a likely contributor to the FP8-only shortfall, though
   not the whole 10% (at 171.6 tok/s and about 3 tokens per round, a round is about 17.5 ms;
   10% is about 1.7 ms).
3. **Likely larger contributors, not bit-identical or not bounded:**
   - Draft-layer partial `fp8_kv_grouped_mma_decode` spills 88 B at 128 registers. The
     EXACT `_warp` form (`MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`, 107/109 registers, 0 spill,
     bitwise and sanitizer-clean) has never been timed (`mtp-fp8-warp-query-20261105`
     PENDING). It is the cheapest bit-identical lever left on the FP8 draft path: it needs
     only the 7-pair A/B the finding specifies.
   - The verify projection GEMMs were +0.4 ms/round at 32K in stage 3. They are KV-dtype
     independent, so they do not explain FP8 lagging while BF16 leads.
   - Acceptance: FP8 KV changes draft and target logits. A lower accepted-tokens-per-round
     on the FP8 cell would show up as tok/s with no kernel cost (the pg19-8k acceptance
     confound recorded for R4/R6a). Not checkable without the run's `accepted_per_round`.

**Bit-identical fix implemented (bounded):** the FP8 draft merges (graph and eager), the FP8 M=1
decode merge, and the BF16 native draft merge (`mtp_ops::merge_entry` for the non-candidate
case) now resolve the merge through `MESH_SPECIALIZE_ATTENTION_REDUCE`. That makes them
default `attention_split_reduce_bf16_v2`, with `v1` selectable. v2 has the same ABI, grid,
block and output bits as v1 (wave-1 finding). It also has the same PDL wait-first and
trigger-last structure, so it was added to `pdl::ENTRIES` for draft-graph PDL. The direct
report's `reduce_kernel` now names the selected entry. New check:
`fp8-grouped-reduce-v2-exact-check` merges real `fp8_kv_grouped_mma_*` workspaces (rows 1..5,
past 0/31/2047/8191/32767, 85 slots) with v1 and v2, at zero tolerance on BF16 and FP32, plus
host FP64. The existing `attention-reduce-v2-exact-check` already covers the 85-slot synthetic
merge timing.

**Next step to close the FP8 cell (needs GPU):** an nsys pair of the FP8 MTP4 8K cell (ours vs
NInfer, fast default), round-windowed as `round-attribution-allflags.md` did, with
`accepted_per_round` from both reports. Then the 7-pair A/B of `MTP_FP8_WARP_QUERY=on` with
this tree's merge default.

## FP8-KV decode (wave 3 follow-up, from existing evidence)

Source: the same A/B (`mtp4-8k-D` vs `mtp4fp8-8k-D`, same prompt and 256 output tokens,
tokens differ between KV dtypes only through FP8 KV), the `request_timing.groups` (one group
per speculative round) and `device_proposal.rounds`, plus stage 3's NInfer FP8 round profile
(`evidence/stage3-20261024/round-attribution-allflags.md`, 8K: 96 rounds x 16.923 ms).

| | BF16 KV (ours) | FP8 KV (ours) | NInfer FP8 KV (stage 3) |
|---|---|---|---|
| decode tok/s | 179.10 | 172.02 (WQ 172.28) | 190.5 |
| rounds for 256 tokens | 86 | 90 | 96 (for its own output) |
| tokens per round | 2.977 | 2.844 | |
| decode ms / round (`decode_total_seconds` / rounds) | 16.555 (D2 16.585) | 16.471 (D2 16.482) | 16.923 |
| median spacing of consecutive round completions | 16.780 ms | 16.668 ms | |

1. **The FP8 round is not slower than the BF16 round: it is 0.084 ms/round faster**
   (16.471 vs 16.555 ms; median round-completion spacing 16.668 vs 16.780 ms, -0.112 ms;
   both repeats agree; numbers in `.omo/evidence/wave3/wave2-ab-deltas.txt`). FP8 KV
   dequant in verify attention, the FP8 draft cache, and the FP8 merges therefore cost nothing
   net per round against BF16. The whole BF16-to-FP8 drop (179.10 to 172.02 tok/s, -3.95%) is
   **acceptance**: FP8 needs 90 rounds where BF16 needs 86 (+4.65% rounds, -4.47% tokens per
   round), and 90 x 16.471 = 1,482 ms vs 86 x 16.555 = 1,424 ms.
2. **Against NInfer the FP8 round is 0.45 ms faster (16.47 vs 16.92 ms), not slower.** NInfer's
   190.5 tok/s therefore needs about 3.22 accepted tokens per round (190.5 x 16.923 ms / 1000),
   against our 2.84. NInfer's stage-3 profile took 96 rounds for its 8K request, so its output
   length or prompt differs from this A/B; the per-round time comparison holds, the tokens per
   round figure is derived from 190.5 tok/s and its round time, not measured in the same run.
3. **Concrete per-round cost difference:** BF16 vs FP8 ours: -0.084 ms/round (FP8 cheaper).
   FP8 ours vs NInfer FP8: -0.452 ms/round (ours cheaper). The 0.90x is entirely
   tokens-per-round (2.84 vs about 3.22, -12%), i.e. draft acceptance under FP8 KV. Kernel-only
   levers (warp query: +0.15%) cannot close it.
4. **Suspects for the acceptance gap (not bit-identical, not implemented):** the draft model's
   own KV cache is FP8 by default with an FP8 target (`MESH_SPECIALIZE_MTP_DRAFT_FP8_KV`, class
   CHANGED, Hadamard-rotated K); NInfer's draft K/V is built inside its target prefill. A
   BF16 draft cache with an FP8 target (`MTP_DRAFT_FP8_KV=off`) is the cheapest A/B: if
   rounds drop toward 86 at the same round time, the draft cache quantization is the cause.
   Second, the target FP8 verify attention (`fp8_kv_verify_v2`) and its natural merge differ
   from NInfer's rounding, which changes target logits and so acceptance. Both need GPU runs
   with `device_proposal.rounds` recorded; neither is a kernel-time problem.

## Commands (not run)

All take `--ptx PATH --device N --output NEW_FILE`:

```
xtask specialize nvfp4-tma-ws-exact-check     xtask specialize nvfp4-tma-ws-timing
xtask specialize fp8-prefill-wave2-exact-check xtask specialize fp8-prefill-wave2-timing
xtask specialize prompt-v-convert-timing
xtask specialize attn-prep-qk-v2-exact-check  xtask specialize attn-prep-qk-v2-timing
xtask specialize fp8-grouped-reduce-v2-exact-check
```

## Unverified

- ptxas registers and spill for every new entry, driver JIT `local_bytes`, and every GPU check,
  sanitizer and timing.
- B-1 at 288 threads with 128 accumulators per consumer: whether ptxas fits 168 registers
  without spill. The tail producer it copies fits today (DESIGN B1); the SwiGLU epilogue holds
  the same accumulators.
- Whether C-1 is faster on the GPU (the October trial was 19% slower because of spills;
  DESIGN.md I.2 risk).
