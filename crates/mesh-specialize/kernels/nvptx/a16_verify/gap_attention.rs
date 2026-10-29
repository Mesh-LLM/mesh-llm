// SPDX-License-Identifier: Apache-2.0
// See `../a16_verify.rs` for the NInfer source pin and modification notice.
// Ports `fp8_a16_sliced_k_mma_kernel` (src/ops/linear/fp8/fp8_a16_sliced_k_mma.cuh) for
// `Fp8A16SlicedKMmaSchedule<W, 8, S>` (`Fp8SlicedInstance` of fp8_instances.cuh) with ca
// activation / cg weight copies and masked, zero-filled inactive token columns.
use super::{
    common::{self, ACTIVATION_WARP_BYTES, Planes, ROWS, TILE_K, Warp},
    extra_ptx, ptx,
};

struct Tile<'a> {
    w: &'a Warp,
    input: *const u16,
    weight: *const u8,
    k: u32,
    row0: u32,
}

/// Bytes of one code stage: `codes[kStages][16][kBlockK]`.
const fn code_stage_bytes(warps: u32) -> u32 {
    ROWS * warps * TILE_K
}

/// `activations[stage][warp]` slot: they follow the `S` code stages.
#[inline(always)]
fn activation_slot<const W: u32, const S: u32>(t: &Tile<'_>, stage: u32) -> u32 {
    t.w.shared + S * code_stage_bytes(W) + (stage * W + t.w.warp) * ACTIVATION_WARP_BYTES
}

/// `stage_codes`: `kRowsPerLoaderWarp = 16 / W` rows per warp, 16-byte chunks
/// XOR-swizzled by `row & 7`.
///
/// # Safety
/// `row0 + 16 <= N` and `group_k0 + W * 64 <= K`.
#[inline(always)]
unsafe fn stage_codes<const W: u32>(t: &Tile<'_>, stage: u32, group_k0: u32) {
    let block_k = W * TILE_K;
    let chunks = block_k / 16;
    for item in 0..ROWS / W {
        let row = t.w.warp * (ROWS / W) + item;
        let source = u64::from(t.row0 + row) * u64::from(t.k) + u64::from(group_k0);
        let base = t.w.shared + stage * code_stage_bytes(W) + row * block_k;
        for pass in 0..chunks.div_ceil(32) {
            let chunk = t.w.lane + pass * 32;
            if chunk < chunks {
                // SAFETY: Forwarded range contract; 16-byte aligned source and slot.
                unsafe {
                    ptx::copy_cg(
                        base + (chunk ^ (row & 7)) * 16,
                        t.weight,
                        source + u64::from(chunk * 16),
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn stage_group<const W: u32, const S: u32>(t: &Tile<'_>, stage: u32, group: u32) {
    let group_k0 = group * W * TILE_K;
    // SAFETY: The caller passes an in-range group.
    unsafe {
        stage_codes::<W>(t, stage, group_k0);
        common::stage_activation(
            t.w,
            t.input,
            t.k,
            activation_slot::<W, S>(t, stage),
            group_k0,
        );
    }
    ptx::commit();
}

/// Four k16 MMAs over this warp's 64-value K slice of the staged group.
#[inline(always)]
fn consume<const W: u32, const S: u32>(t: &Tile<'_>, stage: u32, acc: [f32; 4]) -> [f32; 4] {
    let block_k = W * TILE_K;
    let gid = t.w.lane >> 2;
    let lid = t.w.lane & 3;
    let codes = t.w.shared + stage * code_stage_bytes(W);
    let slot = activation_slot::<W, S>(t, stage);
    let operand = |row: u32, col: u32| {
        let chunk = (t.w.warp * TILE_K + col) >> 4;
        let offset = (chunk ^ (row & 7)) * 16 + (col & 15);
        ptx::widen_pair(ptx::code_pair(codes + row * block_k + offset))
    };
    let mut accumulator = acc;
    for k_step in 0..TILE_K / 16 {
        let col = k_step * 16 + lid * 2;
        let a = [
            operand(gid, col),
            operand(gid + 8, col),
            operand(gid, col + 8),
            operand(gid + 8, col + 8),
        ];
        accumulator = ptx::mma(a, common::b_operand(t.w, slot, k_step), accumulator);
    }
    accumulator
}

#[inline(always)]
unsafe fn mainloop<const W: u32, const S: u32>(t: &Tile<'_>) -> [f32; 4] {
    let groups = t.k / (W * TILE_K);
    let mut acc = [0.0; 4];
    let mut stage = 0;
    while stage < S && stage < groups {
        // SAFETY: stage < groups.
        unsafe { stage_group::<W, S>(t, stage, stage) };
        stage += 1;
    }
    let mut group = 0;
    while group < groups {
        let stage = group % S;
        if S > 1 && group + S - 1 < groups {
            extra_ptx::wait_one();
        } else {
            ptx::wait_all();
        }
        ptx::barrier();
        acc = consume::<W, S>(t, stage, acc);
        ptx::barrier();
        if group + S < groups {
            // SAFETY: Every consumer passed the barrier before this stage is reused.
            unsafe { stage_group::<W, S>(t, stage, group + S) };
        }
        group += 1;
    }
    acc
}

struct Operands {
    input: u64,
    weight: u64,
    scales: u64,
    out: u64,
    unrounded: u64,
    n: u32,
    k: u32,
    tokens: u32,
}

#[inline(always)]
unsafe fn run<const W: u32, const S: u32>(o: &Operands, shared: u32) {
    let (_, block) = ptx::coordinates();
    // SAFETY: Forward the caller's contract with the launch block index.
    unsafe { run_block::<W, S>(o, shared, block) };
}

/// `run` for an explicit 16-row block index of `o`.
#[inline(always)]
unsafe fn run_block<const W: u32, const S: u32>(o: &Operands, shared: u32, block: u32) {
    let (thread, _) = ptx::coordinates();
    let warp = Warp::new(thread, shared, o.tokens);
    let tile = Tile {
        w: &warp,
        input: o.input as *const u16,
        weight: o.weight as *const u8,
        k: o.k,
        row0: block * ROWS,
    };
    // SAFETY: The entry contract covers every copy.
    let acc = unsafe { mainloop::<W, S>(&tile) };
    let Some(sum) = common::reduce::<W>(&warp, acc) else {
        return;
    };
    let gid = warp.lane >> 2;
    let lid = warp.lane & 3;
    let mut lane_scale = 0;
    if lid < 2 {
        // SAFETY: row < N; one aligned BF16 scale per output row.
        lane_scale = unsafe {
            ptx::scale_bits(
                o.scales as *const u16,
                u64::from(tile.row0 + gid + lid * 8) * 2,
            )
        };
    }
    let top = f32::from_bits(ptx::shuffle(lane_scale, warp.lane & !3) << 16);
    let bottom = f32::from_bits(ptx::shuffle(lane_scale, (warp.lane & !3) + 1) << 16);
    let planes = Planes {
        out: o.out as *mut u16,
        unrounded: o.unrounded as *mut f32,
        n: o.n,
    };
    let (row_a, row_b) = (tile.row0 + gid, tile.row0 + gid + 8);
    let [first, second] = common::token_pair(&warp);
    // SAFETY: Warp zero lane `gid * 4 + lid` exclusively owns these elements.
    unsafe {
        if first < warp.live {
            planes.store(row_a, first, ptx::mul(sum[0], top));
            planes.store(row_b, first, ptx::mul(sum[2], bottom));
        }
        if second < warp.live {
            planes.store(row_a, second, ptx::mul(sum[1], top));
            planes.store(row_b, second, ptx::mul(sum[3], bottom));
        }
    }
}

/// Five-row attention projection, W4/S1, capacity eight.
///
/// # Safety
/// Contract of fp8_a16_small_t_w16s1 with block 128 and K divisible by 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_gap_attn_t5_w4s1(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
) {
    let operands = Operands {
        input: input as u64,
        weight: weight as u64,
        scales: weight_scale as u64,
        out: out as u64,
        unrounded: unrounded as u64,
        n,
        k,
        tokens,
    };
    // SAFETY: Forward the entry contract.
    unsafe { run::<4, 1>(&operands, shared()) };
}

#[inline(always)]
fn shared() -> u32 {
    let base;
    // SAFETY: One CTA-local 8192-byte staging/reduction union.
    unsafe {
        core::arch::asm!("{{ .shared .align 16 .b8 gap_attn_tile[8192];", "mov.u32 {base}, gap_attn_tile; }}", base=out(reg32) base, options(nostack))
    };
    base
}
