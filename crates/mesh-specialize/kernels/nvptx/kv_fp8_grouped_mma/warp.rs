// Warp-per-row query transform and rolled-QK decode body (MESH_SPECIALIZE_MTP_FP8_WARP_QUERY).
// Included into `decode` after tile.rs; reuses its staging, softmax, PV and record helpers.
// NInfer 2c94555b causal/fp8/grouped_mma.cuh:189-219 assigns one warp per packed query row.

// Shuffle stages and warp maximum are the established `kv_fp8_verify_v2::query` helpers.
use crate::kv_fp8_verify_v2::query::{lane_stage, register_stage, warp_max};

/// Quantize packed rows `m < rows * 6` of this KV head, one warp per row. Lane `l` holds
/// channels `l + 32 r`; strides 1..=16 are shuffles and 32/64/128 register pairs, in the stride
/// order of `prepare_queries` with the same operands, 1/16 scale, maximum, `div.rn` and FP8
/// conversion, so every Q code and scale is bit-identical to that CTA transform.
///
/// # Safety
/// Q is the validated BF16 `[rows, 24, 256]` matrix. Writes only the Q code and scale planes;
/// the caller publishes them with a later CTA barrier.
#[inline(always)]
unsafe fn prepare_rows(input: Inputs, head: usize, thread: usize, base: u32) {
    let (warp, lane) = (thread / 32, (thread % 32) as u32);
    for m in (warp..input.rows * GROUP).step_by(THREADS / 32) {
        let row = ((m / GROUP) * 24 + head * GROUP + m % GROUP) * WIDTH;
        let mut v = [0.0_f32; 8];
        unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] {
            // SAFETY: One channel per lane and register inside the validated 256-element row.
            v[R] = unsafe { f32::from_bits(u32::from(input.q.add(row + R * 32 + lane as usize).read()) << 16) };
        });
        lane_stage(&mut v, 1, lane);
        lane_stage(&mut v, 2, lane);
        lane_stage(&mut v, 4, lane);
        lane_stage(&mut v, 8, lane);
        lane_stage(&mut v, 16, lane);
        register_stage::<1>(&mut v);
        register_stage::<2>(&mut v);
        register_stage::<4>(&mut v);
        let mut local = 0.0_f32;
        unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] {
            v[R] *= 0.0625;
            local = ops::max(local, v[R].abs());
        });
        let maximum = warp_max(local);
        let scale = if maximum == 0.0 {
            1.0
        } else {
            math::divide(maximum, 448.0)
        };
        if lane == 0 {
            rotation::store(base + Q_SCALE + m as u32 * 4, scale.to_bits());
        }
        unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] {
            let code = rotation::quantize(math::divide(v[R], scale));
            rotation::store_byte(base + (m * WIDTH + R * 32) as u32 + lane, code);
        });
    }
}

/// `value` through a register move LLVM cannot see through, so the QK k-loop bounded by it
/// stays rolled and its 64 K-fragment addresses are not hoisted live across the key loop
/// (the `kv_fp8_verify_v2/tile.rs::opaque` repair, 292 B spill to 0 B).
#[inline(always)]
fn opaque(value: usize) -> usize {
    let out: u32;
    // SAFETY: Register-only move.
    unsafe {
        asm!("mov.u32 {o}, {i};", o=out(reg32)out, i=in(reg32)value as u32, options(pure, nomem, nostack));
    }
    out as usize
}

/// `scores` with a rolled k-loop; every accumulator sees the same MMAs in the same k order.
#[inline(always)]
fn scores_rolled(
    input: Inputs,
    base: u32,
    start: usize,
    total: usize,
    g: Geometry,
) -> [[f32; 4]; KEY_TILES] {
    let mut s = [[0.0_f32; 4]; KEY_TILES];
    for ks in 0..opaque(WIDTH / 32) {
        let k = ks * 32 + g.tid4 as usize * 4;
        let a = [
            qword(base, g.packed_row(0), k, input.rows),
            qword(base, g.packed_row(1), k, input.rows),
            qword(base, g.packed_row(0), k + 16, input.rows),
            qword(base, g.packed_row(1), k + 16, input.rows),
        ];
        unroll!(nt in [0,1,2,3,4,5,6,7] { if nt < KEY_TILES {
            let row = nt * 8 + g.gid as usize;
            let b = [
                rotation::load(code_address(base + K_CODES, row, k)),
                rotation::load(code_address(base + K_CODES, row, k + 16)),
            ];
            s[nt] = mma_mxf8(a, b, s[nt]);
        } });
    }
    unroll!(nt in [0,1,2,3,4,5,6,7] { if nt < KEY_TILES {
        unroll!(c in [0,1,2,3] {
            let m = g.packed_row((c >> 1) as u32);
            let key = start + nt * 8 + 2 * g.tid4 as usize + (c & 1);
            if m < input.rows * GROUP && key < total {
                let qs = f32::from_bits(rotation::load(base + Q_SCALE + m as u32 * 4));
                let scale =
                    f32::from_bits(rotation::load(base + K_SCALES + (key - start) as u32 * 4));
                s[nt][c] *= qs * scale;
            }
        });
    } });
    s
}

/// `compute` with the warp query transform issued behind the first tile's copies and the rolled
/// QK loop. Partition, staging, online softmax, two-part P, PV and records are unchanged.
#[inline(always)]
pub(super) unsafe fn compute_warp(
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    active: usize,
    base: u32,
) {
    let g = Geometry::new(thread);
    let bound = [0, 1].map(|which| {
        let m = g.packed_row(which);
        if m < input.rows * GROUP {
            input.past + m / GROUP + 1
        } else {
            0
        }
    });
    let tiles = (input.past + input.rows).div_ceil(KEYS);
    let begin = tiles * split / active * KEYS;
    let end = tiles * (split + 1) / active * KEYS;
    let total = (input.past + input.rows).min(end);
    let bound = bound.map(|limit| limit.min(total));
    let mut state = State::new();
    // SAFETY: The first copies write only code, scale and zero-fill tiles; the transform writes
    // only the disjoint Q code/scale planes. The wait and barrier below publish both.
    unsafe {
        issue_tile(input, base, begin, total, head, thread);
        prepare_rows(input, head, thread, base);
    }
    ops::wait_all();
    ops::barrier();
    for start in (begin..end).step_by(KEYS) {
        if thread < PRODUCERS {
            let mut s = scores_rolled(input, base, start, total, g);
            state.update(bound, input.scale, start, g, &mut s, base);
        } else {
            stage_values(base, thread - PRODUCERS);
        }
        // Both code tiles and scales are dead after this barrier. P and FP16 V remain live.
        ops::barrier();
        if start + KEYS < end {
            // SAFETY: All current code reads finished; next codes cannot alias P or FP16 V.
            unsafe {
                issue_tile(input, base, start + KEYS, total, head, thread);
            }
        }
        state.consume(base, g);
        if start + KEYS < end {
            ops::wait_all();
        }
        // Publishes next codes and completes all PV reads before the next V conversion.
        ops::barrier();
    }
    // SAFETY: This CTA owns exactly (head,split).
    unsafe {
        state.store(input, head, split, g);
    }
}
