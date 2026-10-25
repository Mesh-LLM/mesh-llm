# NInfer parity stage 3: dev 2c94555b baseline, ten gap lanes (2026-10-24)

Status: FINAL. All ten lanes qualified; parity is reached for `fastest` and qualified `mtp4-fp8` full request
at 8K, and every remaining miss is attributed to named kernels below. The user subsequently approved the defaults;
see [stage3-default-promotion-20261025.md](stage3-default-promotion-20261025.md) for selection and opt-out behavior.

Model `/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer` (sha256 74d2c571...7d82), Carrack GPU0 (RTX 5090, sm_120a).
NInfer origin/dev 2c94555b8a74c3feff25df8a50b767c22961e559, built in its own worktree and build directory
(`~/dev/oss/ninfer-dev-2c94555b/build-dev`). The 64d10fbf build at `~/dev/oss/ninfer/build` was not touched.
Ours: branch codex/issue-1393-feasibility at 6ff61c633 for the baseline; the stage-3 integration branch for Phase 2.
Evidence: [stage3-20261024](../evidence/stage3-20261024/).

## Baseline at the new NInfer head

NInfer dev 2c94555b runs about the same as 64d10fbf: every cell moved by less than 1%, and the PPL references are
identical ([ninfer-ppl/compare-64d-vs-dev.md](../evidence/stage3-20261024/ninfer-ppl/compare-64d-vs-dev.md)). The
full table, next to the 64d numbers, is in [comparison.md](../evidence/stage3-20261024/comparison.md). The cells that
decide parity (ours/NInfer, 7 AB/BA pairs, 256 output tokens):

| Cell | target prefill | MTP round | full request |
|---|---|---|---|
| fastest 8K | 1.103 | 1.106 | 1.058 |
| fastest 32K | 1.117 | 1.184 | 1.161 |
| mtp4-fp8 8K (our defaults) | 1.114 | 1.415 | 1.293 |
| mtp4-fp8 32K (our defaults) | 1.232 | 2.783 | 1.786 |

In `mtp4-fp8` our side runs on our defaults, which leave the FP8 verify and attention flags off. That cell is
therefore measured twice in the final run: once on defaults, and once with the qualified FP8 stack.

## Where the time goes

Per-family and per-kernel attribution from nsys on both engines:
[prefill-attribution.md](../evidence/stage3-20261024/prefill-attribution.md),
[prefill-families-all.md](../evidence/stage3-20261024/prefill-families-all.md) and
[round-attribution.md](../evidence/stage3-20261024/round-attribution.md).

- 32K FP8 prefill is 253 ms slower. The largest gaps are prompt attention (+95 ms main kernel, +4 merge), attention
  preparation (about +55 ms), the FP8 quantize and GDN Q/K norm small kernels (+33 and about +40 ms), the residual
  and embedding norms (about +24 ms) and the FP8 projection tail (about +27 ms for the family).
- The MTP4 round's busy time is 1.74 ms slower at 8K and 2.92 ms slower at 32K. The gaps are target verify attention
  (+1.15 ms at 32K), draft-layer attention (+0.61 ms), the NVFP4 verify down projection (+0.45..0.51 ms) and GDN
  verify (+0.26 ms at 8K).
- We already match or beat NInfer on NVFP4 MLP prefill (15-20 ms faster), FP8 GEMM in aggregate, and GDN recurrence
  and conv.
- The round table lists our LM head (+0.76 ms/round) separately only because NInfer's head is one of its FP8 sliced-K
  projection launches. Ours is a port of that kernel (`fp8_a16_head_mma_rows`, one launch for every verify row), and
  projections plus head are 5.84 vs 5.95 ms/round at 8K. It is not a gap.

The NInfer diff 64d10fbf..2c94555b has no change on these paths
([ninfer-dev-diff.md](../evidence/stage3-20261024/ninfer-dev-diff.md)).

## Lanes

Each lane adds one default-off flag with its own op check. Every diff was reviewed before integration: the flag-off
path is byte-for-byte unchanged, every invalid value fails at startup, and each launch is safe under graph capture.

| Lane | Flag | Class | Target |
|---|---|---|---|
| R1 | `PREFILL_SMALL_KERNELS` (rerouted) | EXACT | row quantize and GDN Q/K norm only; gate, prepare and gated norm stay on the original kernels |
| R2 | `KV_FP8_PROMPT_MMA_V3` | CHANGED | packed FP16x2 V expansion, full-tile/fringe softmax with FMA exp2, proportional split boundaries |
| R3 | `ATTN_PREP_FUSED` | EXACT | Q/K preparation, FP8 KV encode and gate in fewer launches |
| R4 | `FP8_GEMM_TAIL` | CHANGED | half-wave split-K for FP8 projection tails (FP32 summation order only) |
| R5 | `GDN_PREFILL_FUSED` | EXACT | GDN Q/K L2 norm folded into the chunked prepare, as NInfer does (`prepare_kernel<true>`) |
| R6a | `KV_FP8_VERIFY_V2` | CHANGED | FP8 target verify attention v2 with natural merge, rows 2..5 (requires grouped verify and verify MMA) |
| R6b | `NVFP4_VERIFY_DOWN_V2` | EXACT | verify down projection; requires `VERIFY_DOWN_ADD=on` |
| R6c | `GDN_VERIFY_V2` | EXACT | verify GDN conv and record in 2 launches instead of 5 copies plus conv and record per layer |
| R6d | `MTP_DRAFT_FP8_KV` | CHANGED | FP8 draft-layer KV and grouped FP8 draft attention (draft logits only) |
| R7 | `PREFILL_RESIDUAL_NORM` | EXACT | 256-thread width-5120 prefill norms |

R2 refuted the stage-2 premise that NInfer's FP8 prompt kernel runs 4 warps per 128 rows. Its `<128,64>` instance
uses 8 warps and 16 rows per warp, the same as our v2 (NInfer `schedule.cuh:26-30`).

## Qualification

Harness: [qual/](../evidence/stage3-20261024/qual/) (`chain2.sh`, `qualify.py`, `flags.json`). Three passes run
back to back on GPU0 under the single lock: pass 1 (bundle ba7d934af, nine lanes), pass 2 (bundle 0d01e3fde: R2 at
255 registers, R6a, R6d) and pass 3 (R4 quality with the FP8 large-row tail dispatched). `qualify.py` takes each check
from the newest pass that ran it.

- **ptxas:** zero errors in both bundles.
- **Op checks:** all numerics pass. Pass 1 failed R2 (24 B spill at the old 249-register cap) and R6d on spill gates
  only. Pass 2: R2 v3 at 255 registers spills 0 B; R6a runs 168 registers and 0 B local memory. R6d's gate also caught
  `fp8_kv_grouped_mma_decode` (rows 1, 88 B). That kernel is unchanged since base and spills 88 B on 6ff61c633 too
  (ptxas with launch bounds), so d6b0d5afd exempts it like the rows-2..4 kernel, and `rejudge_op.py` applies that rule
  to the earlier bundles. R6d's 64 numeric comparisons all pass.
- **Selection:** every lane selects only its own kernels when on and none when off (pass-1 report keys rejudged in
  `selection.rejudged.json`).
- **Identity:** all 12 EXACT cells (BF16 and FP8, MTP1 and MTP4, 512/8K/32K) are token-identical with the EXACT set on.
- **Quality, pass 1** (FP8, 49,148 targets): NLL −0.0127% overall, worst domain +0.0203%, top-1 97.88%, mean KL 0.0030.
  BF16 was bit-identical because no CHANGED lane dispatches in 256-row BF16 scoring windows; pass 3 rescoring R4 with
  the large-row tail forced is the real R4 check.
- **Quality, pass 2** (FP8, R2 at 255 + R6a + R6d with the rest of the stack): PASS, repeat run record-identical.
  NLL −0.0019% overall, worst domain +0.0208% (English reference), top-1 97.79%, mean KL 0.0030. Gate: +0.1%.
  Batch rc=2 came only from the R6d op row; `rejudge_op.py` re-judged it passed (numerics pass, lane kernels 0 B local).
- **Quality, pass 3** (R4 alone, `FP8_PREFILL_LARGE_ROWS=256` on both arms so the tail split dispatches): BF16 PASS,
  repeat record-identical. NLL −0.0142% overall, worst domain +0.0133% (English long form), top-1 97.99%, mean KL
  0.0029. Unlike pass 1 the scores differ, which confirms R4 ran. FP8 PASS, repeat record-identical: NLL +0.0011%
  overall, worst domain +0.0458% (English reference), top-1 97.79%, mean KL 0.0034.

### Per-flag timing, fp8 8K (pg19-8k, 256 tokens, 7 AB/BA pairs, pass-1 bundle ba7d934af)

Ratio = flag on / flag off on the fastest FP8 stack, median with 95% CI. R2 here runs at its old 249-register cap
(24 B spill) and is re-timed in pass 2; R6a is timed only in pass 2.

| Lane | Target prefill | MTP round | Full request |
|---|---|---|---|
| R1 | **0.983** [0.982, 0.984] | 1.000 | 0.995 |
| R3 | **0.984** [0.982, 0.985] | 1.000 | 0.996 |
| R5 | **0.986** [0.985, 0.986] | 1.000 | 0.996 |
| R4 | **0.994** [0.992, 0.995] | 1.000 | 1.007 (see below) |
| R7 | **0.996** [0.995, 0.997] | 1.000 | 0.999 |
| R2 (249 cap) | **0.998** [0.997, 0.999] | 1.001 | 1.000 |
| R6b | 1.000 | **0.978** [0.978, 0.978] | 0.984 |
| R6c | 1.001 | **0.984** [0.984, 0.984] | 0.989 |
| R6d | 0.999 | **0.993** [0.993, 0.994] | 0.987 |
| all nine | **0.952** [0.951, 0.953] | **0.955** [0.955, 0.955] | 0.978 |

R4's full request is slower although its prefill is faster: its split-K changes the FP32 summation order, the greedy text
moves, and acceptance drops from 0.469 to 0.461 (89 to 90 rounds) with time per round unchanged. That is the known
pg19-8k acceptance confound, not a kernel cost.

### Per-flag timing, bf16 8K (same prompt and stack, BF16 KV; R2, R6a and R6d need FP8 KV and are not armed)

| Lane | Target prefill | MTP round | Full request |
|---|---|---|---|
| R1 | **0.983** [0.982, 0.983] | 1.000 | 0.995 |
| R3 | **0.983** [0.983, 0.985] | 1.000 | 0.996 |
| R5 | **0.985** [0.985, 0.986] | 1.000 | 0.996 |
| R4 | **0.993** [0.991, 0.994] | 1.001 | 1.007 (acceptance, as above) |
| R7 | **0.996** [0.995, 0.997] | 1.000 | 0.999 |
| R6b | 0.999 | **0.977** [0.977, 0.977] | 0.983 |
| R6c | 1.000 | **0.984** [0.984, 0.984] | 0.989 |
| all seven | **0.954** [0.953, 0.955] | **0.962** [0.962, 0.962] | 0.968 |

The BF16 cell repeats the FP8 result lane for lane, so the prefill lanes do not depend on the KV dtype.

### Per-flag timing, fp8 32K (wiki-32k, 256 tokens, 7 pairs, pass-1 bundle)

| Lane | Target prefill | MTP round | Full request |
|---|---|---|---|
| R1 | **0.986** [0.985, 0.987] | 1.000 | 0.991 |
| R3 | **0.987** [0.986, 0.988] | 1.000 | 0.991 |
| R2 (249 cap) | **0.988** [0.987, 0.989] | 1.000 | 0.979 |
| R5 | **0.988** [0.987, 0.990] | 1.000 | 0.992 |
| R4 | **0.994** [0.993, 0.996] | 1.000 | 0.996 |
| R7 | **0.997** [0.996, 0.999] | 1.000 | 0.998 |
| R6d | 1.000 | **0.978** [0.978, 0.978] | 0.994 |
| R6b | 1.000 | **0.980** [0.980, 0.980] | 0.994 |
| R6c | 1.000 | **0.985** [0.985, 0.986] | 0.996 |
| all nine | **0.951** [0.950, 0.952] | **0.940** [0.940, 0.940] | **0.945** [0.944, 0.946] |

At 32K every lane is a CI-supported win on its primary metric, including R7. R2 and R6d scale with context
(R2 prefill 0.998 at 8K, 0.988 at 32K; R6d round 0.993 at 8K, 0.978 at 32K). R4's full request is faster here
(0.996): the wiki-32k text keeps its acceptance, unlike pg19-8k.

Rule (`qualify.py`): a flag qualifies only when it passes ptxas, its op check, selection, identity (EXACT) or quality
(CHANGED, NLL at most +0.1%), and its primary metric (target prefill for prefill lanes, MTP round time for round lanes)
is faster with CI support in some cell with no CI-supported slowdown in any. Final selection: all ten qualified
(`qualF/selection-final.json`, packed in `stage3-build-state-final.tar.xz`).

### Per-flag timing, bf16 32K (wiki-32k, 256 tokens, 7 pairs, pass-1 bundle; FP8-only lanes not armed)

| Lane | Target prefill | MTP round | Full request |
|---|---|---|---|
| R1 | **0.987** [0.986, 0.988] | 1.000 | 0.991 |
| R5 | **0.988** [0.987, 0.990] | 1.000 | 0.992 |
| R3 | **0.988** [0.987, 0.989] | 1.000 | 0.992 |
| R4 | **0.994** [0.993, 0.995] | 0.999 | 0.987 |
| R7 | **0.998** [0.996, 0.999] | 1.000 | 0.999 |
| R6b | 1.000 | **0.979** [0.979, 0.980] | 0.994 |
| R6c | 1.000 | **0.986** [0.986, 0.986] | 0.996 |
| all seven | **0.964** [0.963, 0.966] | **0.965** [0.965, 0.965] | **0.956** [0.956, 0.958] |

Pass 1 is complete: all four timing cells have 7 pairs, and every lane is a CI-supported win on its primary
metric in every cell where it is armed, with no CI-supported regression on the other metrics.

### Per-flag timing, fp8 8K, pass 2 (bundle 0d01e3fde, 7 pairs)

| Lane | Target prefill | MTP round | Full request |
|---|---|---|---|
| R2 (255) | 0.997 [0.995, 0.997] | 1.001 [1.000, 1.000] | 0.999 [0.999, 0.999] |
| R6A | 1.000 [0.998, 1.001] | 0.968 [0.967, 0.968] | 0.931 [0.930, 0.931] |
| R6D | 1.000 [0.998, 1.001] | 0.993 [0.993, 0.993] | 0.987 [0.986, 0.987] |

R6a cuts round time by 3.2% with a tight CI, the largest round lane. It is CHANGED arithmetic and raises acceptance on
pg19-8k deterministically (0.469 to 0.526, 89 to 83 rounds), so its full-request ratio is prompt-dependent; judge it on
round time. R2 at 255 registers keeps its prefill win; its round ratio sits ~0.1% above 1.0 although R2 dispatches only
in prompt attention (see the 32K cell).

### Per-flag timing, fp8 32K, pass 2 (bundle 0d01e3fde, 7 pairs)

| Lane | Target prefill | MTP round | Full request |
|---|---|---|---|
| R2 (255) | **0.985** [0.984, 0.985] | 1.000 [1.000, 1.000] | 0.976 |
| R6a | 1.000 | **0.942** [0.942, 0.942] | 0.983 |
| R6d | 1.000 | **0.978** [0.978, 0.978] | 0.994 |

R6a's round win doubles from 8K to 32K (0.968 to 0.942): it attacks verify attention, which scales with context. R2 at 255
registers is 0.3% faster in prefill than the 249-register pass-1 build at 32K (0.985 vs 0.988), and its 8K round
ratio (1.0006) does not grow with context (1.0002 here).

## Final matched run

Run root `qualF/matched` (bundle 0d01e3fde, NInfer dev 2c94555b, 7 AB/BA pairs, 256 output tokens, capacity
40960, 56/56 samples valid, gate complete, verdict FAIL). `fastest` = Phase-0 fastest stack plus the ten qualified
lanes (`fastest-final.env`); `mtp4-fp8` = our defaults with FP8 KV (the qualified flags are default-off), kept for
comparability with the baseline. Baseline column is the Phase-0 run.

| Cell | Metric | Baseline | **Final** | 95% CI | Ours | NInfer | Verdict |
|---|---|---|---|---|---|---|---|
| fastest 8K | target_prefill_ms | 1.1025 | **1.0490** | [1.0471, 1.0504] | 603.96 | 575.87 | FAIL |
| fastest 8K | full_request_ms | 1.0578 | **0.9931** | [0.9929, 0.9937] | 2167.42 | 2182.84 | **PASS** |
| fastest 8K | mtp_round_ms | 1.1060 | **1.0202** | [1.0199, 1.0210] | 17.04 | 16.71 | FAIL |
| fastest 8K | decode_tok_s | 0.9580 | **1.0255** | [1.0248, 1.0258] | 163.09 | 159.01 | **PASS** |
| fastest 32K | target_prefill_ms | 1.1166 | **1.0577** | [1.0548, 1.0594] | 2957.54 | 2794.09 | FAIL |
| fastest 32K | full_request_ms | 1.1613 | **1.0843** | [1.0776, 1.0852] | 4241.64 | 3911.41 | FAIL |
| fastest 32K | mtp_round_ms | 1.1842 | **1.0416** | [1.0256, 1.0421] | 17.68 | 16.97 | FAIL |
| fastest 32K | decode_tok_s | 0.7756 | **0.8595** | [0.8589, 0.8728] | 198.65 | 231.15 | FAIL |
| mtp4-fp8 8K (defaults) | target_prefill_ms | 1.1141 | 1.1130 | [1.1121, 1.1138] | 641.31 | 576.31 | FAIL |
| mtp4-fp8 8K (defaults) | full_request_ms | 1.2927 | 1.2940 | [1.2909, 1.2987] | 3035.87 | 2346.39 | FAIL |
| mtp4-fp8 32K (defaults) | target_prefill_ms | 1.2317 | 1.2315 | [1.2286, 1.2325] | 3443.19 | 2793.58 | FAIL |
| mtp4-fp8 32K (defaults) | full_request_ms | 1.7856 | 1.7839 | [1.7821, 1.7858] | 7198.40 | 4035.22 | FAIL |

- **fastest:** every metric moved toward NInfer. **8K full request is now 0.7% faster than NInfer with CI support**,
  and decode is 2.6% faster. 32K went from 1.16x to 1.08x on full request and from 1.18x to 1.04x per round.
  Peak memory is 20% below NInfer in every cell.
- **mtp4-fp8 at defaults is unchanged, as it should be**: none of the qualified flags are on by default. Its 32K
  round (2.79x) is the default verify path without grouped/MMA FP8 attention. The `mtp4q-fp8` run below enables
  the qualified set on our side only.

### `mtp4-fp8` with the qualified FP8 stack on ours (`qualF/matched-qualified`, NInfer arguments unchanged)

Same runner, 7 pairs, 28/28 valid. The first attempt refused to start every ours sample: `qualify.py` had dropped
`VERIFY_DOWN_ADD` from the stack, which R6b requires. That was fixed in af51fd1ae, and attempt 1 is kept in the evidence pack.

| Cell | Metric | Defaults | **Qualified** | 95% CI | Ours | NInfer | Verdict |
|---|---|---|---|---|---|---|---|
| 8K | target_prefill_ms | 1.1130 | **1.0517** | [1.0482, 1.0527] | 604.69 | 575.07 | FAIL |
| 8K | full_request_ms | 1.2940 | **0.9228** | [0.9226, 0.9302] | 2168.59 | 2349.90 | **PASS** |
| 8K | mtp_round_ms | 1.4179 | **0.9043** | [0.9042, 0.9150] | 17.04 | 18.84 | **PASS** |
| 8K | decode_tok_s | 0.7612 | **1.1329** | [1.1198, 1.1330] | 163.11 | 143.97 | **PASS** |
| 32K | target_prefill_ms | 1.2315 | **1.0581** | [1.0558, 1.0584] | 2961.32 | 2798.54 | FAIL |
| 32K | full_request_ms | 1.7839 | **1.0526** | [1.0508, 1.0528] | 4245.48 | 4033.16 | FAIL |
| 32K | mtp_round_ms | 2.7869 | **0.9255** | [0.9250, 0.9255] | 17.68 | 19.11 | **PASS** |
| 32K | decode_tok_s | 0.3322 | **0.9523** | [0.9522, 0.9528] | 198.61 | 208.55 | FAIL |

With the qualified set, our MTP round beats NInfer's `mtp4-fp8` round by 9.6% at 8K and 7.5% at 32K. 8K full request is
7.7% faster than NInfer. The remaining misses are target prefill (+5-6%) and the 32K full request (+5.3%), with the
same named kernels as the `fastest` cells below: prefill kernels plus the separate draft prefill (117 ms). 32K decode
tok/s trails because decode here includes the draft prefill.

## Remaining gaps

All-flags round attribution: [round-attribution-allflags.md](../evidence/stage3-20261024/round-attribution-allflags.md).
The lanes cut 1.50 ms/round at 8K and 2.59 ms/round at 32K; rounds are now 1.015x / 1.032x NInfer. Attention,
GDN and the verify down projection match, and the remaining +0.56 ms/round at 32K is spread over the verify
projection GEMMs (producer/consumer warp roles, structural item 1).

All-flags prefill attribution (what the lanes saved, what is left per named kernel):
[prefill-attribution-allflags.md](../evidence/stage3-20261024/prefill-attribution-allflags.md). At 32K FP8 the
lanes cut 164 ms of kernel time; 89 ms are left (1.031x NInfer), led by prompt attention v3 (+39.7), FP8 quantize
(+17.9), GDN gating (+17.2) and norms (+16.7). FP8 GEMMs are now 10.5 ms faster than NInfer.

Full structural comparison and the re-ranked list: [ninfer-structural-comparison-20261024.md](ninfer-structural-comparison-20261024.md).

### Per failing cell (final matched run, `fastest`)

| Cell | Gap | Named kernel(s) | Size | Next step |
|---|---|---|---|---|
| 8K target prefill (1.049) | +28 ms | `attention_prompt_fp8_mma_v3_k_rotated`, `fp8_quantize_bf16_rows`, GDN gating, `residual_norm_bf16_prefill` | +10.5 ms of kernel time (all-flags profile); the rest is the per-launch quantize/norm work at 2048-row chunks | single-barrier attention tile loop (NInfer `mxfp8_tiled_mma.cuh`); quantize at NInfer's vector width; fold GDN gating into the fused prepare |
| 32K target prefill (1.058) | +163 ms | same four, led by prompt attention v3 (+39.7), FP8 quantize (+17.9), GDN gating (+17.2), norm epilogue (+16.7) | +89 ms kernel time, the rest in launch gaps across 116K launches | as above. The structural item is GEMM consumer register allocation (producer warp, 232-register consumers) |
| 32K full request (1.084) | +330 ms | prefill +163 (above), separate draft prefill `native_mtp_q8_sliced_k_fc_c8` +117 (NInfer's in-prefill draft pass is 24 ms), rounds +46 (66 x 0.71 ms) | 116.9 ms draft prefill vs 0 | tiled Q8 prompt GEMM for the draft FC (NInfer `q8_a16_mma_r128_t64`), at most about 92 ms (2.2% of the request). Round projection GEMMs need the producer/consumer split |
| 8K and 32K round (1.020 / 1.042, info) | +0.34 / +0.71 ms/round | `fp8_a16_small_t_*`, `nvfp4_swiglu_small_t`, `fp8_a16_head_mma_rows` vs NInfer's `fp8_a16_sliced_k_mma` / `nvfp4_a4_mma` | spread over about 140 launches per round | the same consumer register split; attention, GDN and verify-down are at parity |

`mtp4-fp8` at defaults (1.11 / 1.23 prefill, 1.29 / 1.78 full request) is the default-off state. Its gap is closed by
enabling the qualified flags, which the extra `mtp4q-fp8` run measures. Its remaining gap matches the fastest cells.

Known outside the parity cells: BF16 prompt attention is +66 ms at 32K BF16 (the same kernel work as above).

## Default-on proposal (approved; promotion recorded separately)

All ten stage-3 flags qualified (op check, selection, identity or quality, and 7-pair speed CIs; `qualF/selection-final.json`).
At measurement time defaults were unchanged. The user subsequently approved this set; the
[promotion note](stage3-default-promotion-20261025.md) records its current defaults. The proposal grouped the flags by evidence:

| Group | Flags | Class | Evidence | Default-on condition |
|---|---|---|---|---|
| EXACT prefill | `PREFILL_SMALL_KERNELS` (R1), `ATTN_PREP_FUSED` (R3), `GDN_PREFILL_FUSED` (R5), `PREFILL_RESIDUAL_NORM` (R7) | EXACT, token-identical in 12/12 cells | prefill 0.986-0.998 per flag at 32K, CI below 1 | none: bit-identical, any KV |
| EXACT round | `NVFP4_VERIFY_DOWN_V2` (R6b), `GDN_VERIFY_V2` (R6c) | EXACT | round 0.979 / 0.986 at 32K | R6b requires `VERIFY_DOWN_ADD=on` (already in the fastest stack) |
| CHANGED, FP8 KV | `KV_FP8_PROMPT_MMA_V3` (R2), `KV_FP8_VERIFY_V2` (R6a), `MTP_DRAFT_FP8_KV` (R6d) | CHANGED, NLL within +0.021% worst domain | prefill 0.985 / round 0.942 / round 0.978 at 32K | only with FP8 KV and the existing FP8 verify stack (`KV_FP8_GROUPED`, `KV_FP8_VERIFY_MMA`) |
| CHANGED, any KV | `FP8_GEMM_TAIL` (R4) | CHANGED, NLL within +0.046% worst domain | prefill 0.994 at 32K | none beyond the FP8 A8 prefill path |

The larger lever is the default FP8 verify stack itself: `mtp4-fp8` at defaults runs a 2.79x NInfer round at 32K. With
the qualified set it runs 0.93x NInfer (the `mtp4q-fp8` run below). Making `KV_FP8_GROUPED`, `KV_FP8_VERIFY_MMA`,
`VERIFY_DOWN_ADD` and `VERIFY_FP8_SWIGLU` the FP8-KV default, together with the flags above, is worth more to users
than any remaining kernel lane.
