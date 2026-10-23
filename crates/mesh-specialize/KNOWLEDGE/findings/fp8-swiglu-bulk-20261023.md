# Bulk TMA FP8 SwiGLU prefill

Branch `prefill/p3-swiglu`, 2026-10-23. Reference design is NInfer 64d10fbf,
`ops/linear/swiglu/fp8/shapes/n34816_k5120/a8.cu`. Measured baseline is
`evidence/rematch-20261023/prefill-attribution.md`, not a measurement of this change.

## Design

The existing host weights are two separate row-major [17408,5120] E4M3 tensors,
each with its own BF16 channel scales. They are not an interleaved allocation.
The new entry `fp8_a8_swiglu_prefill_tma_t128r256` gathers four pairs of
32-row gate/up boxes into each shared stage. Each consumer warp sees 32 gate
then 32 up rows for its channels. The tile covers 128 tokens and 256 total
weight rows, producing 128 channels. It reuses the projection Bulk tile's
fragment loader and fully expanded MMA compute. Two stages use 99,392 dynamic
shared bytes including alignment slack and mbarriers. Eight consumer warps,
256 threads, thread zero produces TMA. There is no separate producer warp.

Grid is `ceil(rows/128) * 136`, giving 272, 544, and 2176 CTAs at 193, 512,
and 2048 rows. Each thread has 128 FP32 accumulators; register count and spills
require CUDA JIT/ptxas evidence. The fused epilogue uses the existing FP32
scaling, SiLU, multiplication, and BF16 rounding, with scalar output stores.
There is no intermediate gate/up output or separate activation kernel.

`MESH_SPECIALIZE_FP8_SWIGLU_TMA=off|on` remains process-fixed and defaults off.
Unknown values fail parsing. On now selects the Bulk mxf8 entry only above
192 rows in the existing admitted Qwen FP8 prefill path. Decode/verify and
smaller rows retain their existing kernels. Off leaves launch arguments,
kernel selection, and launch order untouched. This flag already existed for
the older 64-token TMA experiment; it is reused rather than introducing a
second flag with the same name. The Bulk path always uses mxf8, even if the
separate legacy MMA experiment is selected.

Existing split-K cannot be reused directly. It splits every tile, uses a
128x128 legacy-MMA projection kernel, and reduces dense FP32 slices with a
plain linear epilogue. It is not NInfer's 170-SM wave-tail scheduler and cannot
apply SwiGLU after combining gate and up. This candidate therefore leaves
split-K disabled, as allowed by the conditional reuse requirement.

## Numerical qualification

`xtask specialize fp8-swiglu-tma-check --ptx PATH --device 0 --output NEW_FILE`
compares all outputs with `fp8_a8_swiglu_prefill_mxf8` at rows 193, 512, 2048,
N=34816 total gate/up rows, K=5120. Deterministic independent random code
streams include both signs and subnormals, with varying row and weight scales.
The report includes max absolute difference, bit mismatch count, count outside
one reference BF16 ULP, output count, finite checks, guards, and `all_passed`.
The gate requires at least 99.9% within one BF16 ULP and all outputs finite.

The unsplit accumulator chain visits the same ascending K128 tiles and K32
steps as the reference, and uses the same scalar epilogue, so exact equality
is expected. The acceptance bound is one BF16 ULP for at least 99.9%; no
absolute numeric error or universal FP32 relative-error bound is claimed near
cancellation or SiLU zeros. No split-K accumulation-order change is introduced.

## Expected effect and limits

This reduces the 2048-row grid from 8704 to 2176 CTAs and replaces cooperative
copies with TMA. It targets the measured 189.3 ms gate/up total versus NInfer's
137.0 ms. No speedup is measured or promised. Separate weight maps need eight
weight transfers per K tile rather than one interleaved weight transfer.
GPU checks, ptxas registers/spills, sanitizers, and full-model timing are
unverified because the lane contract prohibits local GPU execution.

## Local validation

All commands ran from this lane through the root `cargo-slot.sh`, with
`RUSTFLAGS` unset except for the NVPTX build. Final sequence exited 0:

| Command after `cargo-slot.sh` | Exit |
| --- | --- |
| `fmt --all -- --check` | 0 |
| `clippy -p mesh-specialize --all-targets -- -D warnings` | 0 |
| `clippy -p mesh-specialize --all-targets --target x86_64-unknown-linux-gnu -- -D warnings` | 0 |
| `clippy -p xtask --all-targets -- -D warnings` | 0 |
| `test -p mesh-specialize --lib` | 0, 933 passed |
| `+nightly-2026-09-25 build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release` | 0 |

The NVPTX build used `RUSTFLAGS=-Ctarget-cpu=sm_120a` and the isolated
`targets/nvptx-p3-swiglu` directory under the lane root. It reports seven
preexisting warnings: two unnecessary unsafe blocks in the reused projection
tile loader and five unused helpers in `native_mtp_q8_projection/instructions.rs`.
An earlier Linux Clippy run exited 101 on old TMA symbol helpers made unused
by this change; those helpers are now test-only and the final gate passed.

The compiled candidate entry contains 128 expanded MMA instruction sites and
no `.local` declaration or local load/store. The shared module declares
`nvfp4_a4_tma_shared` exactly once; the candidate adds no shared declaration.
This is PTX codegen evidence, not ptxas register allocation or spill evidence.
Literal epilogue accumulator indices avoid a 512-byte local depot seen during
development with a dynamically indexed output loop. No GPU comparison was run,
so measured max abs difference and mismatch count remain unavailable.
