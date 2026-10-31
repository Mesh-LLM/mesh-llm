// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' FP8 A16 sliced-K Tensor Core mainloop at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d, src/ops/linear/fp8/fp8_a16_sliced_k_mma.cuh,
// selected by src/ops/linear/fp8/shapes/n248320_k5120.cu (`launch_tile<8>`).
// Modification notice: Rust NVPTX port restricted to N248320/K5120 and 1..=8 tokens:
// Fp8ScheduleInstance<Fp8A16SlicedKMmaSchedule<16, 8, 1>, 5120, 8> with the default
// ca activation / cg weight caches, ActiveOnly activation staging, one stage and
// LinearIdentityEpilogue. Explicit PTX conversion, reduction and rounding; an extra
// FP32 pre-rounding output is written next to the BF16 logits.
#[path = "fp8_a16_head_mma/ptx.rs"]
mod ptx;

/// Output rows (`Fp8N248320K5120::kOutputRows`).
const N: u32 = 248_320;
/// Static K (`Fp8ScheduleInstance<..., 5120, ...>::kStaticK`).
const K: u32 = 5120;
/// `kKWarps`: sixteen warps split each K group.
const K_WARPS: u32 = 16;
/// `kTileKPerWarp`.
const TILE_K: u32 = 64;
/// `kBlockK = kKWarps * kTileKPerWarp`.
const BLOCK_K: u32 = K_WARPS * TILE_K;
/// `kBlockRows`.
const BLOCK_ROWS: u32 = 16;
/// `kGroups = K / kBlockK`.
const GROUPS: u32 = K / BLOCK_K;
/// `kBlockTokens = kTokenCapacity = 8`: one m16n8k16 token MMA per k-step.
const BLOCK_TOKENS: u32 = 8;
/// Largest `live_columns` the 8-token B fragment serves in one CTA.
const MAX_TOKENS: u32 = BLOCK_TOKENS;
/// `codes[kStages][kBlockRows][kBlockK]` sits at byte zero of the staging union.
const CODE_BYTES: u32 = BLOCK_ROWS * BLOCK_K;
/// `activations[kStages][kWarps][kBlockTokens * kTileK]` BF16 after the codes.
const ACTIVATION_BASE: u32 = CODE_BYTES;
const ACTIVATION_WARP_BYTES: u32 = BLOCK_TOKENS * TILE_K * 2;

const _: () = assert!(K % BLOCK_K == 0 && N % BLOCK_ROWS == 0);
const _: () = assert!(ACTIVATION_BASE + K_WARPS * ACTIVATION_WARP_BYTES == ptx::SHARED_BYTES);
const _: () = assert!(K_WARPS * 32 * 16 <= ptx::SHARED_BYTES);

struct Tile {
    input: *const u16,
    weight: *const u8,
    shared: u32,
    row0: u32,
    warp: u32,
    lane: u32,
    /// `live_columns`, 1..=8.
    tokens: u32,
}

/// `fp8_a16_shared_col_64(row, col)`.
#[inline(always)]
fn shared_col(row: u32, col: u32) -> u32 {
    (((col >> 3) ^ (row & 7)) << 3) | (col & 7)
}

/// `stage_codes`: one loader row per warp (`kRowsPerLoaderWarp = 1`), two 16-byte
/// chunks per lane, chunk index XOR-swizzled by `row & 7`.
#[inline(always)]
unsafe fn stage_codes(tile: &Tile, group_k0: u32) {
    let row = tile.warp;
    let source_row = u64::from(tile.row0 + row) * u64::from(K) + u64::from(group_k0);
    for pass in 0..2 {
        let chunk = tile.lane + pass * 32;
        let destination = tile.shared + row * BLOCK_K + (chunk ^ (row & 7)) * 16;
        // SAFETY: row0 + row < N and group_k0 + chunk * 16 + 16 <= K.
        unsafe { ptx::copy_cg(destination, tile.weight, source_row + u64::from(chunk * 16)) };
    }
}

/// `stage_activation`, masked-column branch: 8 tokens x 8 K8 items over 32 lanes.
/// Inactive tokens copy zero bytes from token 0, zero-filling their slots.
#[inline(always)]
unsafe fn stage_activation(tile: &Tile, group_k0: u32) {
    let warp_base = tile.shared + ACTIVATION_BASE + tile.warp * ACTIVATION_WARP_BYTES;
    for pass in 0..2 {
        let item = tile.lane + pass * 32;
        let token = item / (TILE_K / 8);
        let k8 = item - token * (TILE_K / 8);
        let destination = warp_base + (token * TILE_K + shared_col(token, k8 * 8)) * 2;
        let live = token < tile.tokens;
        let source_token = if live { token } else { 0 };
        let element = u64::from(source_token) * u64::from(K)
            + u64::from(group_k0 + tile.warp * TILE_K + k8 * 8);
        // SAFETY: The source element lies in the live input row and is 16-byte aligned.
        unsafe {
            ptx::copy_ca_fill(
                destination,
                tile.input,
                element * 2,
                if live { 16 } else { 0 },
            );
        }
    }
}

#[inline(always)]
unsafe fn stage(tile: &Tile, group: u32) {
    // SAFETY: Forward the caller's in-range group.
    unsafe {
        stage_codes(tile, group * BLOCK_K);
        stage_activation(tile, group * BLOCK_K);
    }
    ptx::commit();
}

/// `load_code_pair(row, col)` widened to a BF16x2 A-fragment register.
#[inline(always)]
fn code_operand(tile: &Tile, row: u32, col: u32) -> u32 {
    let chunk = (tile.warp * TILE_K + col) >> 4;
    let offset = (chunk ^ (row & 7)) * 16 + (col & 15);
    ptx::widen_pair(ptx::code_pair(tile.shared + row * BLOCK_K + offset))
}

/// Four k16 MMAs over this warp's 64-value K slice of the staged group.
#[inline(always)]
fn consume(tile: &Tile, acc: [f32; 4]) -> [f32; 4] {
    let gid = tile.lane >> 2;
    let lid = tile.lane & 3;
    let b_row = tile.lane & 7;
    let b_k_offset = ((tile.lane >> 3) & 1) << 3;
    let warp_base = tile.shared + ACTIVATION_BASE + tile.warp * ACTIVATION_WARP_BYTES;
    let mut accumulator = acc;
    for k_step in 0..TILE_K / 16 {
        let code_col = k_step * 16 + lid * 2;
        let a = [
            code_operand(tile, gid, code_col),
            code_operand(tile, gid + 8, code_col),
            code_operand(tile, gid, code_col + 8),
            code_operand(tile, gid + 8, code_col + 8),
        ];
        let column = shared_col(b_row, k_step * 16 + b_k_offset);
        let b = ptx::matrix(warp_base + (b_row * TILE_K + column) * 2);
        accumulator = ptx::mma(a, b, accumulator);
    }
    accumulator
}

/// Byte address of `partial[((split * kTokenMmas) * 32 + lane) * 4]`.
#[inline(always)]
fn partial_slot(tile: &Tile, split: u32) -> u32 {
    tile.shared + (split * 32 + tile.lane) * 16
}

/// Row scales and the two output planes.
struct Outputs {
    scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
}

/// Pairwise split-K reduction in shared memory (odd warp -> even warp), then warp
/// zero adds the even slots 2, 4, ..., 14 in order, applies the BF16 row scale once,
/// and stores `bf16_rn(sum * scale)` plus the FP32 product.
#[inline(always)]
unsafe fn reduce_store(tile: &Tile, acc: [f32; 4], outputs: &Outputs) {
    let own = partial_slot(tile, tile.warp);
    ptx::barrier();
    ptx::store_odd_partial_barrier(own, tile.warp, acc);
    let mut sum = acc;
    if tile.warp & 1 == 0 {
        sum = ptx::add4(sum, ptx::partial(partial_slot(tile, tile.warp + 1)));
        if tile.warp != 0 {
            ptx::store_partial(own, sum);
        }
    }
    ptx::barrier();
    if tile.warp != 0 {
        // Warp-uniform exit after the final CTA barrier.
        return;
    }
    let gid = tile.lane >> 2;
    let lid = tile.lane & 3;
    let mut lane_scale = 0;
    if lid < 2 {
        let row = tile.row0 + gid + lid * 8;
        // SAFETY: row < N; one aligned BF16 scale per output row.
        lane_scale = unsafe { ptx::scale_bits(outputs.scales, u64::from(row) * 2) };
    }
    let top = f32::from_bits(ptx::shuffle(lane_scale, tile.lane & !3) << 16);
    let bottom = f32::from_bits(ptx::shuffle(lane_scale, (tile.lane & !3) + 1) << 16);
    let mut split = 2;
    while split < K_WARPS {
        sum = ptx::add4(sum, ptx::partial(partial_slot(tile, split)));
        split += 2;
    }
    // `local_token = 2 * lid`: `sum.x`/`sum.z` are token 2*lid at row_a/row_b and
    // `sum.y`/`sum.w` are token 2*lid+1. Each live token writes its own N-row plane.
    let row_a = tile.row0 + gid;
    let row_b = row_a + 8;
    for (pair, (a, b)) in [(sum[0], sum[2]), (sum[1], sum[3])].into_iter().enumerate() {
        let token = 2 * lid + pair as u32;
        if token < tile.tokens {
            let base = u64::from(token) * u64::from(N);
            let value_a = ptx::mul(a, top);
            let value_b = ptx::mul(b, bottom);
            // SAFETY: Warp zero lane `gid * 4 + lid` exclusively owns token `token`
            // at rows row_a and row_b < N; token < tokens keeps the plane in range.
            unsafe {
                ptx::store_bf16(outputs.out, (base + u64::from(row_a)) * 2, value_a);
                ptx::store_bf16(outputs.out, (base + u64::from(row_b)) * 2, value_b);
                ptx::store_f32(outputs.unrounded, (base + u64::from(row_a)) * 4, value_a);
                ptx::store_f32(outputs.unrounded, (base + u64::from(row_b)) * 4, value_b);
            }
        }
    }
}

/// Shared body of both entries; `tokens` is 1..=8.
///
/// # Safety
/// The caller's launch contract covers `tokens` input rows and output planes.
#[inline(always)]
unsafe fn run(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    tokens: u32,
) {
    let (thread, block) = ptx::coordinates();
    let tile = Tile {
        input,
        weight,
        shared: ptx::shared_base(),
        row0: block * BLOCK_ROWS,
        warp: thread >> 5,
        lane: thread & 31,
        tokens,
    };
    // SAFETY: Group zero is in range; the launch contract covers every copy.
    unsafe { stage(&tile, 0) };
    let mut acc = [0.0; 4];
    for group in 0..GROUPS {
        ptx::wait_all();
        ptx::barrier();
        acc = consume(&tile, acc);
        ptx::barrier();
        if group + 1 < GROUPS {
            // SAFETY: Every consumer passed the barrier before the single stage is reused.
            unsafe { stage(&tile, group + 1) };
        }
    }
    let outputs = Outputs {
        scales: weight_scale,
        out,
        unrounded,
    };
    // SAFETY: The launch contract covers the scale and output planes.
    unsafe { reduce_store(&tile, acc, &outputs) };
}

/// Single-row FP8 A16 sliced-K head: `out[n] = bf16_rn(dot(input, W[n]) * scale[n])`.
///
/// Ninfer's `Fp8A16SlicedKMmaSchedule<16, 8, 1>` instance for [248320, 5120] at T=1:
/// one CTA per 16 output rows, sixteen warps splitting every 1,024-value K group into
/// 64-value slices, E4M3 codes widened exactly to BF16 A fragments, the activation
/// zero-padded to an 8-token B fragment, FP32 m16n8k16 accumulation, then an in-CTA
/// pairwise shared-memory split-K reduction and one row-scale multiply.
///
/// # Safety
/// Launch `grid = [15520, 1, 1]`, `block = [512, 1, 1]`, zero dynamic shared bytes,
/// on an SM89+ device. `input` covers 5,120 readable BF16 values; `weight` covers
/// 248,320 x 5,120 readable finite E4M3FN codes in row-major order; `weight_scale`
/// covers 248,320 readable BF16 values; `out` and `unrounded` cover 248,320 writable
/// BF16 and FP32 values. `input` and `weight` are 16-byte aligned, all pointers are
/// aligned for their element types, outputs are disjoint from every input and from
/// each other, inputs stay unmodified, and all allocations live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_head_mma(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
) {
    // SAFETY: Forwards the single-token launch contract.
    unsafe { run(input, weight, weight_scale, out, unrounded, 1) };
}

/// Multi-row FP8 A16 sliced-K head over `tokens` input rows in one pass
/// (`live_columns = tokens` of the same `<16, 8, 1>` schedule). Each token's
/// arithmetic matches [`fp8_a16_head_mma`] for that row: B columns are independent
/// in the MMA and the split-K reduction order is unchanged.
///
/// # Safety
/// As [`fp8_a16_head_mma`], with `1 <= tokens <= 8`, `input` covering `tokens x 5120`
/// BF16 values (row stride 5,120) and `out`/`unrounded` covering `tokens x 248320`
/// values (row stride 248,320).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_head_mma_rows(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    tokens: u32,
) {
    crate::grid_dependency::wait();
    let tokens = if tokens > MAX_TOKENS { MAX_TOKENS } else { tokens };
    // SAFETY: Forwards the multi-token launch contract with tokens clamped to 8.
    unsafe { run(input, weight, weight_scale, out, unrounded, tokens) };
    crate::grid_dependency::launch_dependents();
}
