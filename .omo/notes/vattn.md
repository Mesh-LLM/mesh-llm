# BF16 verify attention candidate

Base: `e69375f63c3866d512578454e209220294c3e86f`. Reference source:
Carrack `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, revision
`2c94555b8a74c3feff25df8a50b767c22961e559`.

## NInfer geometry

All source paths below are relative to NInfer's `src/ops/softmax_attention/`.
`dense/causal_cache/bf16/instances.h:24` selects
`Bf16KvGroupedMmaSchedule<32,32,1,2,0>` for five rows.
`kernels/causal/bf16/schedule.cuh:10-29` defines two query warps,
one KV warp, 64 actual threads, launch-bound width 128 and minimum two blocks.
`CausalGeometry<256,24,4>` has head dimension 256 and GQA group size six.
The 30 packed rows are `query_row * 6 + head_in_group`; rows 30 and 31
are padding. Each warp owns 16 packed rows and all 256 output channels.
QK uses sixteen BF16 m16n8k16 steps across D and four eight-key fragments.
PV uses two FP16 m16n8k16 steps across the 32 keys and 32 eight-channel
fragments. Q fragments are loaded once into registers. K and V share a
single-buffer 32 KiB staging allocation. V is stored as FP16 in NInfer's
BF16 cache, unlike this runtime's BF16 V plane.

`kernels/causal/bf16/grouped_mma.cuh:145-289` keeps raw QK maxima,
uses `exp2(fma(score, scale * log2(e), -scaled_max))`, rounds P to FP16,
accumulates PV in FP32, and exports log2 maxima. NInfer's paged cache and
fused append are storage contracts, not assumptions to import into our
contiguous BF16 cache.

`dense/causal_cache/bf16/plan.cpp:30-52` chooses four independent CTAs
per split for this single-batch five-row geometry. Both normal and long
targets are `floor(2 * SM_count / 4)`, clamped to 1..256; the long-context
extra-CTA rule does not apply to one packed query tile. On RTX 5090 this
target is 85. `kernels/causal/bf16/partition.h:22-26` chooses
`keys_per_split = max(64, ceil(ceil(visible / target) / 32) * 32)` and
`active = ceil(visible / keys_per_split)`. For 512/8192/32767 visible keys:
64/128/416 keys per split and 8/64/79 active splits. A captured graph
reserves an envelope capacity and derives live partitions on device.

`kernels/causal/bf16/merge.cuh:15-48,112-132` reduces maxima and
denominators once per 256-thread block, publishes split weights, and
sums weighted numerators per channel. It avoids a serial online-softmax
rescale for every split in every output thread.

## Existing candidate and targeted repair

`MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=on` already selected a BF16 MMA
candidate, default off. The 2026-10-17 qualification passed its operator
checks and measured 0.664x partial-plus-reduce time at 8K. It was not
promoted: generated IDs diverged, verify-path NLL was never measured,
and graph synccheck exited 11. Decode NLL was the wrong quality gate for
verify attention and does not qualify this candidate.

The old kernel duplicated QK in two channel-half warps, loaded Q during
every key tile, and retained the expensive serial online merge. This
repair uses two QK producer warps and four channel-half PV consumers,
shared-resident Q, NInfer's live
split partition and a parallel natural merge. It retains BF16 high+low
probabilities and BF16 V rather than silently changing the cache or
weakening the independent oracle's component tolerance. That precision
choice doubles PV MMAs relative to NInfer's FP16 PV; this is not a claim
of instruction-for-instruction parity.

The initial register-resident Q attempt reached 255 registers and spilled
316 bytes of stores / 344 bytes of loads (288-byte stack). It is retained
in `vattn-gates/ptxas-resident-q-spilled.log`. The revision uses shared Q
and single-buffer K/V, still 48 KiB, avoiding the extra live Q registers
while retaining high+low PV precision. NInfer uses FP16 P/V and can retain
Q in registers with lower PV operand pressure.

Shared Q alone still spilled 100 bytes each way. Channel-major PV and
bounded load/rescale/store assembly attempts did not change that result.
The retained candidate shares QK scores through the retired K tile, with
two CTA barriers, instead of duplicating QK or retaining all 256 channels
per warp. Those attempted assembly helpers are not in the delivered patch.

Arithmetic class: **CHANGED** versus the default split path and the old
MMA candidate, due to split boundaries, reduction ordering and merge.
Default remains off. Promotion requires verify-path NLL <= +0.1% and
determinism, plus parent GPU/operator and model qualification.

## Host validation

Run in the fresh HEAD archive at
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-vattn`, with
`CARGO_TARGET_DIR=.../tmp/target-vattn`, holding
`flock /tmp/mesh-specialize-build.lock`. No Git index operations or commits.

- `cargo fmt --all --check`: PASS.
- `just with-lld cargo test -p mesh-specialize --lib`: PASS, 1830 passed,
  zero failed, one pre-existing ignored test.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`:
  PASS.
- `just with-lld cargo check -p mesh-specialize`: PASS.
- `just with-lld cargo build --release -p xtask`: PASS.
- `bash -n` on build/run scripts and `patch --dry-run -p1` against the
  pinned HEAD archive: PASS.

Supplemental `just no-console-print`: FAIL on existing archived evidence
`KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs`
at lines 78 and 266. No changed source introduces console output. The
failure log is retained. Existing Cargo manifest warnings and the linker
fallback notice are retained, not suppressed. LSP requests were cancelled;
the successful Carrack compiler and Clippy runs are the host diagnostics.

Compiler: `rustc 1.100.0-nightly (f7575a9da 2026-09-24)`, toolchain
`nightly-2026-09-25`; ptxas CUDA 13.4 V13.4.92, SM120a. The normal Just
PTX recipe could not find `rustup` on Carrack, so the supplied
`RT/inputs/headbundle2.sh` absolute-toolchain recipe was used, including
its existing generated-PTX max-register caps. That failed recipe log is
retained as `vattn-gates/ptx-recipe-failure.log`.

GPU0 was not accessed and its lock was not acquired by this helper.
GPU operator, sanitizers, graph replay, NLL, model determinism and timing
remain unrun. Miri cannot execute NVPTX inline assembly. The existing
FP64 oracle check adds five rows at exactly 512/8192/32767 visible keys,
keeps the established tolerance, and compares repeated eager outputs.

## Parent run

Final ptxas resources:

| Entry | Registers | Shared bytes | Stack | Spill stores / loads |
| --- | ---: | ---: | ---: | ---: |
| `attention_split_fine_bf16_mma` | 207 | 49152 | 0 | 0 / 0 |
| `attention_split_fine_bf16_mma_position` | 207 | 49152 | 0 | 0 / 0 |
| `fp8_kv_verify_v2_merge` | 40 | 2048 | 0 | 0 / 0 |

PTX build and ptxas both exited zero. Existing unrelated NVPTX warnings
and other kernels' spills remain in the full logs. The retained candidate
has no compiler warnings or spills. The four-warp shared-score choice
trades two barriers per tile for half the QK work; performance remains
unmeasured. All changed source files remain below 1000 lines.

`bash /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/vattn-run.sh`
acquires the GPU0 lock first, creates a new evidence directory, runs the
operator gate, then seven alternating off/on BF16 pairs with MTP4,
pg19-8k, 256 outputs, default stack and raw-ids-v2 timing. It records all
IDs, host verify-phase ms/round and total decode wall ms/round, and gates
within-arm repeated ID determinism. These host phase timings are not
node-level nsys kernel timings. FP8 is not covered by this BF16 selector.
`EVIDENCE_ROOT` and `RUNTIME_BUNDLE` may select fresh output and a rebuilt
bundle. The default bundle is `.../helper-vattn-gates/{xtask,probes.ptx}`.
Verify-path NLL <= +0.1% is still a separate mandatory promotion gate.

Apply `.omo/notes/vattn.patch` with `patch -p1`; it contains only the nine
owned candidate files, not unrelated live-workspace changes. Gate logs,
including rejected resource attempts, are in `.omo/notes/vattn-gates/`.
