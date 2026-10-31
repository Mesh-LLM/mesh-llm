// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' small-token A16 sliced-K Tensor Core mainloops at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d: src/ops/linear/fp8/fp8_a16_sliced_k_mma.cuh,
// src/ops/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh, and the Fp8SlicedInstance /
// Nvfp4SlicedInstance schedules chosen by src/ops/linear/{fp8,nvfp4}/shapes/*.cu,
// src/ops/gdn_input_proj/fp8/fp8_gdn_input_matrix.cu, and
// src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_small_t.cu.
// Modification notice: Rust NVPTX port with a runtime token count (1..=8, one m16n8k16
// token MMA, inactive columns zero-filled), runtime N and K, our row-major NVFP4 scale
// plane (no M128x4 swizzle), separate gate/up matrices for the fused SwiGLU entry, and a
// BF16 plus FP32 pre-rounding output pair for the plain entries. The BF16 MMA wrappers are
// the FP8 head port's (`fp8_a16_head_mma/ptx.rs`, compiled a second time here); each entry
// declares its own exactly sized static shared tile (`extra_ptx.rs`) instead of that
// file's fixed 32 KiB head tile.
#[allow(dead_code)]
#[path = "fp8_a16_head_mma/ptx.rs"]
mod ptx;

mod common;
mod down_add;
mod down_add_v2;
mod extra_ptx;
mod fp8;
mod fp8_swiglu;
mod fp8_t16;
mod fp8_w4v16;
mod gap_attention;
mod nvfp4;
mod simt;
