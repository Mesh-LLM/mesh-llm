# Five-row projection gap: per-call explanation, EXACT change, offline gates

Date 2026-10-30. Base HEAD `f001625a15851426fe10176d58c9947f4cede576`. I ran no GPU
work, did not take the GPU0 lock, ran no index operations, and made no commit. Cargo
ran only in `RT/helper-fiverow`, a fresh `git archive` of HEAD, under
`/tmp/mesh-specialize-build.lock` with `CARGO_TARGET_DIR=RT/tmp/target-fiverow`.

**Status:** the change is implemented and every offline gate passes. The operator
bitwise check and the seven-pair model A/B are written but not run, because both need
GPU0. The parent runs them with `fiverow-run.sh`.

## Why our GDN pair is 1.0 us per call slower

Launch columns come from the immutable nsys sqlite files. Query:
`fiverow-gates/launchcfg.sh`; output: `launchcfg.txt`.

| | Ours `fp8_a16_small_t_w16s1_pair` | NInfer `fp8_a16_sliced_k_mma_kernel<4,16,7,ca,cg,PaddedZero,1>` |
| --- | --- | --- |
| Grid / block | 1024 / 512 | 1024 / 128 |
| Registers / static shared | 40 / 32,768 B | 64 / 12,288 B |
| K slicing | 16 warps x 64, K group 1024, 5 groups | 4 warps x 64, K group 256, 20 groups |
| Stages | 1 | 1. The `7` is `MinBlocksPerSm` in `__launch_bounds__(128, 7)`; see `fp8_schedule.cuh:212-214`. |
| Rows / tokens per CTA | 16 / 8 | 16 / 16. The second n8 MMA is all zero at T5. |
| Per-output order | 16 chains of 20 MMAs, then 16-way pairwise reduce | 4 chains of 80 MMAs, then 4-way reduce |
| Bytes per CTA | 80 KiB codes + 50 KiB activations | same |
| Resident CTAs per SM (5090: 170 SMs, 48 warps) | 3, thread-bound | 7 |
| Waves for 1024 tiles | 2 full waves plus 4 CTAs | 1 |

Bytes and arithmetic are the same in both kernels. Both stream 80 MiB of codes, which
takes 46.8 us at 1.79 TB/s, so each runs at roughly 87-89% of DRAM bandwidth. NInfer's
one-wave residency avoids two wave-boundary drains, and that is where the 1.0 us goes.

Attention has the same cause. Our `w16s1` launch at 768 CTAs needs 1.5 waves, and the
separate 128-CTA k+v launch adds another drain and a launch boundary. NInfer runs all
896 CTAs in a single wave.

NInfer's per-output order is W4, so a literal port would be CHANGED. That literal port
is the rejected `fp8_a16_gdn_t16_w4s7`, and I did not repeat it.

## The change (EXACT)

The selector is `MESH_SPECIALIZE_FIVEROW_PROJ=off|on`. It defaults to off and is listed
in the execution report as `verify_schedule.fiverow_projection`.

The new kernel is `fp8_a16_small_t_w4v16_segments` in
`kernels/nvptx/a16_verify/fp8_w4v16.rs`:

- It uses NInfer's CTA shape: 128 threads, 16 rows, one 256-wide K stage, and up to 3
  output segments in one grid.
- Each warp keeps four accumulators. Step `4g+q`, warp `w` computes exactly W16 warp
  `4q+w`'s slice of group `g`.
- The 16 partial sums are reduced in `common::reduce::<16>` order:
  `(s0+s1)+(s2+s3)+...`.
- Outputs are therefore bit-identical to `fp8_a16_small_t_w16s1`, so this is the same
  per-output reduction order.
- ptxas sm_120a reports 64 registers, 0 stack, 0 spill and 8 KiB shared. Register limits
  allow 8 CTAs per SM, so both 1024 and 896 tiles fit in one wave.

Dispatch:

- **GDN:** `[qkv 10240, z 6144]` becomes one launch, replacing the pair launch.
- **Attention:** `[q+gate 12288, k 1024, v 1024]` becomes one launch, replacing the
  single launch plus the pair launch. Both sites are EXACT.
- **Admission:** non-canonical `ninfer` verify, FP8, T5, K5120, and only those two
  segment sets. Every segment must be the `Fp8W16S1` selection it replaces. If the GDN
  T16 or attention W4 CHANGED override is selected, the new launch is declined.
- **Plan:** later segments' output lifetimes start at the first segment's step. Tests
  check that this creates no aliasing.

Nothing was CHANGED, so there is no separate CHANGED variant.

The full mechanics are in
`crates/mesh-specialize/KNOWLEDGE/findings/fiverow-projection-20261030.md`, which the
patch adds along with an asm-inventory row and a README row.

## Deliverables

- **`fiverow.patch`** (16 files, about 1,200 lines). Against HEAD, `git apply --check`
  passes. After applying `mtpops`, `mtpfc`, `gdn` and `pdl` in that order, it also
  passes with nothing excluded. Separately, `pdl.patch` does not apply to
  `asm-inventory.md` on that stack (`mtpops` already edited the same lines). I applied it
  with `--exclude=crates/mesh-specialize/KNOWLEDGE/asm-inventory.md`; that is a
  pre-existing conflict between the inputs, not something fiverow causes. Evidence:
  `fiverow-gates/applycheck.txt`.
- **`fiverow-gates/`**: `run.log`/`status.log` (all PASS), `fmt.log`, `device-fmt.log`,
  `test.log` (1832 passed, 1 ignored, 4 new tests), `clippy.log`, `build.log`,
  `ptx.log`, `parity-ptx.log`, `ptxas.log`, `candidate-resources.txt`, `SHA256SUMS`,
  `prepared/manifest.json`, and `gates.sh`.
- **Bundle:** `RT/helper-fiverow-gates/{xtask,probes.ptx}`. `probes.ptx` is
  `1382f561f396...`; full hashes are in `SHA256SUMS`.
- **`fiverow-run.sh`** (parent only). It takes `flock /tmp/mesh-specialize-gpu0.lock`
  and requires a new absolute `EVIDENCE_ROOT`. Steps:
  1. Verifies the bundle hashes.
  2. Runs the operator check, `xtask specialize fiverow-projection-check`. That is 48
     cases, each requiring 0 BF16 and 0 FP32 word mismatches against `w16s1` and
     `w16s1_pair` and against a repeat, plus the FP64 bound, RNE and guards. It also
     records synthetic standalone event timing.
  3. Runs 7 alternating off/on pairs for each KV dtype, BF16 then FP8: MTP4, pg19-8k,
     256 outputs, capacity 40960.
  4. On every `on` run, checks that both sites actually dispatched; on every `off` run,
     checks that neither did.
  5. Requires identical IDs, rounds and `accepted_per_round` within each pair.
  6. Writes `*-summary.json` per run and a per-KV median summary.

## Not done, and why

The operator check (step 3 of the task) and the model pairs were not executed, because
GPU0 is off limits to helpers. The bitwise claim currently rests on the construction
argument and the code review in the finding. Speed is still unmeasured. The kernel runs
20 sequential single-stage steps on 4 warps, and that longer per-CTA latency could
offset the one-wave gain. The operator timing and the seven pairs will settle it.

## manualQa

### surfaceEvidence

| Scenario | Criterion | Surface | Exact invocation | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) per-call explanation | nsys sqlite, read-only | `bash fiverow-gates/launchcfg.sh` on Carrack | PASS | A1, A2 |
| S2 | (4) fmt | CLI | `cargo fmt --all --check`, plus device rustfmt, in `RT/helper-fiverow` | PASS | A3 |
| S3 | (4) lib tests | CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS | A4 |
| S4 | (4) clippy | CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS | A5 |
| S5 | (4) PTX build | CLI | headbundle2 NVPTX recipe and perl constraints, then `xtask specialize parity-ptx` | PASS | A6, A7 |
| S6 | (4) ptxas, no spills | CLI | `ptxas -arch=sm_120a -v prepared/transformed.ptx` | PASS | A8 |
| S7 | (4) applies on HEAD and on the 4-patch stack | CLI | `git apply --check fiverow.patch` in both trees | PASS | A9 |
| S8 | (3) operator bitwise check | GPU CLI | `fiverow-run.sh` operator step | NOT RUN: helpers may not use GPU0; queued for the parent | A10 |
| S9 | (5) seven alternating pairs | GPU CLI | `EVIDENCE_ROOT=/data/... bash fiverow-run.sh` | NOT RUN: helpers may not use GPU0; queued for the parent | A10 |

### adversarialCases

| Scenario | Criterion | Class | Expected | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | default off | invalid or unset selector | unset/off: no resolve, no dispatch. Junk values are rejected. | PASS (unit test `strict_default_off_selection`) | A4 |
| X2 | scope | off-scope shapes | only `[10240,6144]` and `[12288,1024,1024]` at T5/K5120 admitted | PASS (unit test `admission_is_only_...`) | A4 |
| X3 | memory safety | arena aliasing of early-written outputs | early segment outputs disjoint from everything live at the write step, for rows 2/5/16/512 | PASS (unit test) | A4 |
| X4 | plan robustness | missing plan buffer | error raised before any mutation | PASS (unit test) | A4 |
| X5 | resources | register pressure and spills | 0 stack, 0 spill | PASS | A8 |
| X6 | EXACT | a reduction-order change hidden behind matching tolerances | 0 word mismatches against w16s1 and the pair | NOT RUN: GPU (S8) | A10 |
| X7 | concurrency | two arms sharing GPU state | not applicable: the arms are separate processes serialized by the GPU lock | not_applicable | A10 |

### artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | script | sqlite launch-config query | `.omo/notes/fiverow-gates/launchcfg.sh` |
| A2 | data | grid/block/registers/shared and GPU info | `.omo/notes/fiverow-gates/launchcfg.txt` |
| A3 | log | fmt and status logs | `.omo/notes/fiverow-gates/{fmt,device-fmt,status}.log` |
| A4 | log | lib tests | `.omo/notes/fiverow-gates/test.log` |
| A5 | log | clippy | `.omo/notes/fiverow-gates/clippy.log` |
| A6 | log | PTX build | `.omo/notes/fiverow-gates/ptx.log` |
| A7 | data | prepared-PTX manifest | `.omo/notes/fiverow-gates/prepared/manifest.json` |
| A8 | log | ptxas output and candidate resources | `.omo/notes/fiverow-gates/{ptxas.log,candidate-resources.txt}` |
| A9 | log | apply checks | `.omo/notes/fiverow-gates/applycheck.txt` |
| A10 | script | parent GPU runner | `.omo/notes/fiverow-run.sh` |
