// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' chunked Gated DeltaNet prefill at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/linear_attention/gated_delta_net/chunked/{launch.h,prepare.cu,recurrence.cu}.
// Modification notice: Rust NVPTX inline-PTX port of `prepare_kernel<false>` and
// `chunk_recurrence_kernel<64>` (NT >= kWarps branch only) for state dim 128 and
// chunk size 16. Q/K arrive as pre-normalized FP32 with Q already scaled by
// 1/sqrt(128) (no normalization, output scale 1); V is read from this crate's BF16
// conv-output row; beta is BF16; state is FP32 `[value_head][key][value]` (transposed
// against NInfer's `[value][key]`) and may be updated in place; runtime head and token
// extents; dynamic shared memory is declared with `.extern .shared`.
//
// Two launches per layer cover the whole prompt (not one per chunk):
//
// 1. `gdn_chunk_ninfer_prepare`: grid `value_heads * chunks`, block 256, static shared
//    `PREPARE_SHARED_BYTES`. CTA `b` handles `head = b % value_heads`,
//    `chunk = b / value_heads`.
// 2. `gdn_chunk_ninfer_recurrence`: grid `value_heads * 2`, block 256, dynamic shared
//    `RECURRENCE_SHARED_BYTES` (needs the 48 KiB opt-in). CTA `b` handles
//    `head = b / 2`, value columns `(b % 2) * 64 .. + 64`; it loops over all chunks
//    with the 128x64 FP32 state slice resident in registers.
//
// Workspace (one 256-byte-aligned allocation, two regions):
//   qk:      `qk_heads * chunks` QkChunk, 8192 B each, at `(qh * chunks + chunk) * 8192`:
//            bf16 q[16 * 128] at byte 0, bf16 k[16 * 128] at byte 4096, both indexed by
//            `vector_index(row, col)`.
//   control: `value_heads * chunks` ControlChunk, 2304 B each, at
//            `(head * chunks + chunk) * 2304`: f32 solve[16 * 16] at 0 and mqk[16 * 16] at
//            1024 (both `square_index`), f32 prefix[16] = exp(G_i) at 2048, f32 suffix[16]
//            = exp(G_last - G_i) at 2112, 128 B zero padding at 2176.
// Sizes: qk = `qk_heads * chunks * 8192`, control = `value_heads * chunks * 2304`; both
// are multiples of 256, so the control region starts at byte `qk` of one 256-aligned
// allocation of `qk + control` bytes (the host owns the allocation).
#![allow(dead_code)]

/// Build a literal-indexed expansion `body` for `i = 0..8` (`i` is a `const u32`).
/// Keeps register arrays off the local stack; mirrors NInfer's `#pragma unroll`.
macro_rules! unroll8 {
    ($i:ident, $body:block) => {{
        { const $i: u32 = 0; $body }
        { const $i: u32 = 1; $body }
        { const $i: u32 = 2; $body }
        { const $i: u32 = 3; $body }
        { const $i: u32 = 4; $body }
        { const $i: u32 = 5; $body }
        { const $i: u32 = 6; $body }
        { const $i: u32 = 7; $body }
    }};
}

#[path = "gdn_chunked_ninfer/instructions.rs"]
mod instructions;
#[path = "gdn_chunked_ninfer/prepare.rs"]
mod prepare;
#[path = "gdn_chunked_ninfer/prepare_fused.rs"]
mod prepare_fused;
#[path = "gdn_chunked_ninfer/recurrence.rs"]
mod recurrence;

/// NInfer `kChunkSize`.
const CHUNK_SIZE: u32 = 16;
/// NInfer `kStateDim`.
const STATE_DIM: u32 = 128;
/// NInfer `kLog2E`.
const LOG2E: f32 = 1.442_695_040_888_963_4;

/// `sizeof(QkChunk)`.
pub const QK_CHUNK_BYTES: u32 = 8192;
/// `sizeof(ControlChunk)`.
pub const CONTROL_CHUNK_BYTES: u32 = 2304;
/// Byte offset of `QkChunk::q` and `QkChunk::k`.
const QK_Q: u32 = 0;
const QK_K: u32 = 4096;
/// Byte offsets inside `ControlChunk`.
const CONTROL_SOLVE: u32 = 0;
const CONTROL_MQK: u32 = 1024;
const CONTROL_PREFIX: u32 = 2048;
const CONTROL_SUFFIX: u32 = 2112;
const CONTROL_PADDING: u32 = 2176;

/// Static shared bytes of prepare: qk 8192 + control 2304 + prefix 64 + beta 64 + lower 1024.
/// NInfer's `sizeof(PrepareShared)` is 11776 because the struct is padded to its 256-byte
/// alignment; the padding is never accessed, so this port declares only the members.
pub const PREPARE_SHARED_BYTES: u32 = 11648;

/// Recurrence `Stage` bytes (`alignas(256)`): QkChunk 8192, ControlChunk 2304, bf16 value[16*64].
const STAGE_BYTES: u32 = 12544;
/// Offset of the bf16 `value[16 * 64]` tile inside a stage.
const STAGE_VALUE: u32 = QK_CHUNK_BYTES + CONTROL_CHUNK_BYTES;
/// Offset of `float snapshot[128 * 64]` (after two stages).
const SNAPSHOT: u32 = 2 * STAGE_BYTES;
const SNAPSHOT_BYTES: u32 = STATE_DIM * 64 * 4;
/// Offset of `float delta[16 * 64]`.
const DELTA: u32 = SNAPSHOT + SNAPSHOT_BYTES;
const DELTA_BYTES: u32 = CHUNK_SIZE * 64 * 4;
/// `sizeof(RecurrenceShared<64>)`: the dynamic shared bytes for `gdn_chunk_ninfer_recurrence`.
pub const RECURRENCE_SHARED_BYTES: u32 = 61952;

const _: () = {
    assert!(STAGE_VALUE + CHUNK_SIZE * 64 * 2 == STAGE_BYTES);
    assert!(STAGE_BYTES % 256 == 0);
    assert!(DELTA + DELTA_BYTES == RECURRENCE_SHARED_BYTES);
    assert!(QK_K * 2 == QK_CHUNK_BYTES);
    assert!(CONTROL_PADDING + 128 == CONTROL_CHUNK_BYTES);
    assert!(8192 + 2304 + 64 + 64 + 1024 == PREPARE_SHARED_BYTES);
};

/// NInfer `vector_index`: `[16][128]` bf16 tile, 8-element groups XOR-swizzled by row.
#[inline(always)]
const fn vector_index(row: u32, col: u32) -> u32 {
    row * STATE_DIM + (col ^ (row * 8))
}

/// NInfer `square_index`: `[16][16]` f32 tile.
#[inline(always)]
const fn square_index(row: u32, col: u32) -> u32 {
    row * CHUNK_SIZE + (col ^ (((row >> 1) & 3) * 4))
}

/// NInfer `value_index<64>`: `[rows][64]` f32 tile, `row * 64 + (col ^ ((row & 3) * 8))`.
#[inline(always)]
const fn value_index(row: u32, col: u32) -> u32 {
    row * 64 + (col ^ ((row & 3) * 8))
}
