# FP8 prefill split-K / wave-tail candidate (2026-10-30)

Deliverables: `.omo/notes/splitk.patch` (against HEAD `2094d80696`), `splitk-run.sh` (parent-only,
GPU0), `splitk-gates.sh` and `splitk-applycheck.sh` (CPU-only, run), gate logs on Carrack in
`RT/helper-splitk-gates/`. Source tree for the gates: `RT/helper-splitk` = fresh `git archive` of
`2094d80696` plus `splitk.patch` (see `SOURCE_REVISION`).

Arithmetic class: **CHANGED**. Final-wave CTAs write FP32 K-slice partials, and the reduce adds
them in fixed part order 0..parts-1 before scaling and BF16 rounding. The order depends only on
the plan, so the result is the same run to run, but it differs from the unsplit tile's single
K chain.

HEAD moved during the task: the parent committed vattn (`88e269f4eb`) and mtpfc
(`2094d80696`). The first patch, built against `f001625a15`, was regenerated on the new HEAD.
Only the KNOWLEDGE/README.md context changed.

## 1. Where the tail cost actually is

The premise ("`fp8_gemm_tail_partial` 0.52 ms/call vs 0.26 ms/call for `_t128r256`, a slow
tail") compares different grids. Per-request grids from the existing 8192-token Nsight traces
(`/data/parity4-evidence-20261025/ours-prefill-nsys-20261029/bf16.sqlite` and the NInfer
counterpart; FP8 KV agrees):

| Projection (2048-row chunk, K=5120 unless noted) | Tiles (128x256) | Waves of 170 | Ours: grid / calls / ms | NInfer: grid / calls / ms |
| --- | --- | --- | --- | --- |
| GDN qkv+z pair, 10240+6144 | 1024 | 6 + 4 | `fp8_gemm_tail_partial` 1036 (1020 + 16 split) / 192 / 99.17 | 1036 / 192 / 89.35 |
| Attention Q\|gate 12288 | 768 | 4 + 88 | `t128r256` 768 / 64 / 25.75 | fused Q\|K\|V 14336: 1020 (850 + 170 split) / 64 / 26.78 + reduce 0.44 |
| Attention K+V, 2 x 1024 | 128 | 0.75 | `t128r256_pair` 128 / 64 / 4.72 | (inside the fused launch) |
| N=5120 outputs (K=6144/17408) | 320 | 1 + 150 | `t128r256` 320 / 288 / 65.0 | 320 / 288 / 63.6 |

- **qkv+z is already split exactly like NInfer.** `MESH_SPECIALIZE_FP8_GEMM_TAIL` (default on)
  applies the same half-wave rule: 4 tail tiles x 4 parts = 16 split CTAs, grid 1036. The
  +9.8 ms is per-CTA mainloop speed (516.5 vs 465.4 us per launch, same grid). Split-K cannot
  close it.
- **N=5120 outputs**: tail 150 > 85, so neither engine splits. Same grid, +1.4 ms.
- **Attention Q|K|V is the only wave-quantization gap.** Q alone has an 88-tile tail (> 85, so
  no split): its last wave runs 88 full-K CTAs on 170 SMs. K+V runs as a separate 0.75-wave
  launch. NInfer fuses all three (`split/fp8/shapes/n14336_k5120/a8.cu:11`) into 896 tiles =
  5 waves + 46. It splits those 46 tail tiles into 170 K-slice CTAs (about 3.7 parts each,
  40 K128 tiles per tile), then reduces with 46 x 8 = 368 blocks. Ours costs 30.47 ms against
  NInfer's 27.22 ms per 8K request: **about 3.3 ms of the 13.7 ms family delta**.

NInfer split-K (2c94555b, `src/ops/linear/kernels/fp8/`):
- `fp8_schedule.cuh:197-208` `Fp8A8TmaSplitKSchedule<Tma,170,4,8>`: wave 170, up to 4 parts,
  8 reduce blocks per tail tile, workspace `170*BT*BR*4` B. The caller owns it (16-byte
  aligned, `partial_capacity_bytes`, 0 below 385 tokens).
- `fp8_a8_tma_mma.cuh:40-49` plan: `tail = tiles % 170`. It splits when `0 < tail <= 85` and
  `min(4, K/128) >= 2`. Then `split_ctas = min(170, tail*parts)`, and the extra parts go to
  the first tiles (`parts`, `first_part`).
- `:100-115` K-slice mapping. `:178-204` stores raw FP32 accumulators into
  `partials[partial][BT][BR]`. `:209-262` reduces with `sum += partials[first+part]`, part
  ascending, then the activation and weight scales, the epilogue and BF16. That order is fixed,
  so the result is deterministic. `:287-310` launches grid `full + split_ctas`, then reduce
  grid `tail*8`.

## 2. Candidate (`MESH_SPECIALIZE_FP8_PREFILL_SPLITK=off|on`, default off)

- Device: `fp8_gemm_tail_triple_partial` / `_triple_reduce` reuse the existing
  `fp8_gemm_tail::{run,reduce}` bodies. Those bodies are now generic over a block-uniform
  matrix selector (`Select` for `[Matrix;2]` and `[Matrix;3]`), and the triple entries have
  no raw planes. The existing pair/single tail entries go through the same selector.
- Host: `stream_forward/fp8_prefill_splitk.rs`, called first in
  `attention_projections::enqueue`. It launches Q|gate, K and V as one grid only when all of
  these hold:
  - every width is a multiple of 256;
  - the chunk takes the Bulk 128x256 tile;
  - the raw plane is off;
  - every matrix is A8-admitted;
  - the fused tile count passes the existing half-wave `Plan`.

  Otherwise it enqueues nothing and the old path runs. At 2048 rows: 850 full + 170 split
  CTAs, reduce 46 x 32 blocks. At 512 rows: 170 + 170 (54 tail tiles). The workspace grows on
  demand to at most 170 x 128 KiB = 21.25 MiB.
- Flag: `on` selects the triple. The legacy `2..=8` values keep the old all-CTA N=5120 split
  (negative since 2026-10-10). Junk values fail startup.
- Execution report: `stream_forward.fp8_prefill_splitk` gives mode, enabled, kernels, host
  selection count, `last_plan` and the arithmetic class.
- Check: `xtask specialize fp8-prefill-splitk-check` at rows 1, 2047, 2048 and 2049, in two
  operand modes:
  - *exact*: the established tail fixture. Every output is compared against host FP64 and the
    current `t128r256` tile at the established tail tolerance, max(1 BF16 ulp, 2e-3 relative).
  - *dense*: full-range E4M3 with non-unit scales. FP64 on rows {0, 127, 128, 2047, 2048,
    m-1}, bound `2^-10*|scale|*sum|a*w| + 2^-8*|ref|`.

  Each case launches the candidate twice into fresh poisoned outputs. It requires zero byte
  differences between the two runs (repeat determinism), intact guards, finite values and zero
  local bytes. Rows 1, 2047 and 2048 use the half-wave plan. 2049 (102-tail) is forced to a
  two-part tail so the split path is still exercised; production chunks are capped at 2048.
- KNOWLEDGE: `findings/fp8-prefill-splitk-qkv-20261030.md`, a README row and an
  asm-inventory entry (no new inline asm).

## 3. Gates (CPU, Carrack, own tree/target, under the build lock)

`splitk-gates.sh` ran on Carrack (console `RT/helper-splitk-gates/console.log`, `EXIT=0`,
`SPLITK_GATES_PASS`; per-gate status in `status.txt`, all 0):

| Gate | Result | Log |
| --- | --- | --- |
| `cargo fmt --all --check` | pass | `fmt.log` (empty) |
| `just with-lld cargo test -p mesh-specialize --lib` | pass, 1836 passed / 0 failed / 1 ignored, including the 4 new tests | `test.log` |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | pass; only pre-existing Cargo manifest warnings | `clippy.log` |
| `just with-lld cargo build --release -p xtask` | pass | `build.log` |
| NVPTX build per `RT/inputs/headbundle2.sh` (+ maxnreg caps) | pass; 7 pre-existing warnings in untouched files | `ptx.log`, `probes.ptx` |
| `xtask specialize parity-ptx` + `ptxas -arch=sm_120a -v` | pass | `ptx-export.log`, `ptxas.log`, `probes.cubin` |

ptxas for the changed and new entries (`candidate-resources.txt`), all with 0 B stack, 0 B spill
stores and 0 B spill loads:

| Entry | Registers | Barriers |
| --- | --- | --- |
| `fp8_gemm_tail_triple_partial` (new) | 210 | 1 |
| `fp8_gemm_tail_triple_reduce` (new) | 40 | 0 |
| `fp8_gemm_tail_partial` (refactored selector) | 206 (unchanged; mtpops2 build: 206) | 1 |
| `fp8_gemm_tail_reduce` | 40 | 0 |

The whole module has 9 other entries with nonzero spill (`attention_prompt_bf16_tiled`,
`attention_prompt_fp8_mma_k_rotated`, `fp8_a16_shared_tokens_r80`, six
`fp8_kv_grouped_mma_*`). The control build `splitk-control-ptxas.sh` (plain HEAD nvptx, same
recipe; `control-head/`) reports `CONTROL_SPILLS_IDENTICAL`, so splitk introduces no spill.
Some earlier helper builds show the kv-grouped spills flipping between runs; that is
pre-existing and outside this change.

Final `splitk.patch` sha256 `acde561a...` differs from the gated `d27b00f0...` only by the
local-gate section of the KNOWLEDGE finding (markdown; `PATCH_NOTE.txt`). The apply check
was re-run with the final patch against a clean HEAD archive (`SRC=RT/tmp/splitk-headclean`).

Bundle (`SHA256SUMS`): xtask `bbfc7bac...`, probes.ptx `e60cbfda...`, transformed.ptx
`ef4af630...`, cubin `300b202f...`. `SOURCE_REVISION`: `2094d80696 + splitk.patch sha256
d27b00f0...`.

## 4. Applicability

`splitk-applycheck.sh` (log `apply-check.log`):
- HEAD alone: applies.
- Stack: `gdn` applies, `pdl` applies only with KNOWLEDGE/asm-inventory.md excluded (its own
  conflict, not splitk's), and `fquant` applies. On top of them, `splitk.patch` applies cleanly
  with no exclusion.
- `vattn-fixed.patch` and `mtpfc.patch` no longer apply on HEAD. Their content was committed
  as `88e269f4eb` / `2094d80696` in a slightly different form, so they neither apply nor
  reverse-apply. Their remaining failures are in their own files (verify_attention_mma.rs,
  mtp_q8_prefill_schedule.rs, .omo notes) that splitk does not touch. The splitk patch
  applies on top of the committed versions, because that is HEAD.

## 5. GPU (not run; parent queues `splitk-run.sh`)

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/splitk-<date> bash .omo/notes/splitk-run.sh`.
It runs under flock `/tmp/mesh-specialize-gpu0.lock`:
1. The operator check plus the existing `fp8-gemm-tail-check`, for the shared selector
   refactor.
2. Seven alternating off/on pairs: pg19-8k at 8192 tokens and at its first 2048 tokens, BF16
   and FP8 KV, 2 output tokens, `prefill_seconds`. The selector admission requires on mode to
   report `selections >= 16 x chunks` and the 2048-row plan 850/46/170. IDs are recorded but
   not required to match, because the arithmetic is CHANGED.
3. After releasing the lock, `quality-candidate.sh` with
   `ENVSPEC="MESH_SPECIALIZE_FP8_PREFILL_SPLITK=on"`, `KVS="bf16 fp8"`,
   `WINDOWS="512 4096 8192"`. Pass means every `QCAND_CMP` has `ok:true` (NLL +0.1% or less,
   repeatable).

Expectation: at most about 3.3 ms per 8K prefill (around 0.5% of ~660 ms), possibly inside
noise. Closing the rest of the FP8 projection family gap needs a faster 128x256 mainloop
(qkv+z +9.8 ms, N=5120 +1.4 ms at identical grids), not split-K.
