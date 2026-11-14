//! Default-off exact shared-cache form of `attention_split_canonical_bf16_v2[_position]`.
//!
//! The canonical lift launches one CTA per (KV head, split, token) and each runs
//! ordinary M1 v2 (`compute::<1>`) at `past + z`, so every token stages the whole
//! K/V range again. Here one CTA per (KV head, split) stages each K/V tile once and
//! applies it to every token that M1 would have processed in that split:
//!
//! - token `z` keeps its own M1 partition: `tiles_z = ceil((past+z+1)/32)`,
//!   `active_z = min(tiles_z, slots)`, tiles `[tiles_z*s/active_z, tiles_z*(s+1)/active_z)`;
//! - for a tile in that range it calls the unchanged `State::<1>` `scores`, `update`
//!   and `accumulate` with token `z`'s own `Inputs` (Q row, `past + z`) and key count
//!   `min(32, total_z - start)`; outside its range it does nothing at all;
//! - a split at or past `active_z` writes token `z`'s neutral record via the unchanged
//!   `clear_inactive`, and `store` writes the record at token `z`'s M1 address.
//!
//! The tile is zero-filled from `past + T`, not `past + z + 1`. Keys in
//! `[past+z+1, past+T)` reach token `z` only as masked scores (`update` replaces them
//! with -inf before use) and are never read by its PV loop (`count_z`), so every
//! token's FP32 operation sequence and operands equal M1's. Merge the partials with
//! the unchanged `attention_split_reduce_bf16` over T rows and the frozen slots.
use super::{
    Inputs, KEYS, STRIDE, State, TILE_BYTES, V_OFFSET, WIDTH, clear_inactive, math, ops,
    shared_base, stage_tile,
};

/// Token `z`'s ordinary M1 launch inputs and its partition of this split.
#[derive(Clone, Copy)]
struct Token {
    input: Inputs,
    total: usize,
    begin: usize,
    end: usize,
    active: bool,
}

impl Token {
    /// The exact `canonical_dispatch` rebase, then `dispatch`/`compute` partition.
    #[inline(always)]
    fn new(base: Inputs, z: usize, split: usize) -> Self {
        let input = Inputs {
            q: base.q.wrapping_add(z * 24 * WIDTH),
            partial: base.partial.wrapping_add(z * 24 * base.slots * STRIDE),
            past: base.past + z,
            rows: 1,
            ..base
        };
        let total = input.past + input.rows;
        let tiles = total.div_ceil(KEYS);
        let active = tiles.min(input.slots);
        Self {
            input,
            total,
            begin: tiles * split / active,
            end: tiles * (split + 1) / active,
            active: split < active,
        }
    }

    #[inline(always)]
    fn owns(self, tile: usize) -> bool {
        self.active && self.begin <= tile && tile < self.end
    }
}

/// Calls `body(z)` for z = 0..M with a literal index after inlining, so the
/// per-token arrays are register-promoted instead of placed in local memory.
#[inline(always)]
fn each_token<const M: usize>(mut body: impl FnMut(usize)) {
    if M > 0 {
        body(0);
    }
    if M > 1 {
        body(1);
    }
    if M > 2 {
        body(2);
    }
    if M > 3 {
        body(3);
    }
    if M > 4 {
        body(4);
    }
}

#[inline(always)]
unsafe fn compute_shared<const M: usize>(
    base: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    base_address: u32,
) {
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let tokens: [Token; M] = core::array::from_fn(|z| Token::new(base, z, split));
    let mut first = usize::MAX;
    let mut last = 0;
    each_token::<M>(|z| {
        let token = tokens[z];
        if token.active {
            first = first.min(token.begin);
            last = last.max(token.end);
        } else {
            // SAFETY: Token z's own neutral records for this (head, split), as M1.
            unsafe { clear_inactive(token.input, head, split, thread) };
        }
    });
    // CTA-uniform: no token of this split has a tile.
    if first >= last {
        return;
    }
    let total = base.past + M;
    let vbuf = base_address + V_OFFSET;
    let mut states: [State<1>; M] = core::array::from_fn(|_| State::<1>::new());
    // SAFETY: K0 is this CTA's tile; positions at or past `past + T` zero-fill.
    unsafe {
        stage_tile(
            base.k,
            total,
            base_address,
            first * KEYS,
            head,
            thread,
            true,
        )
    };
    ops::commit();
    ops::wait_all();
    math::barrier();
    for tile in first..last {
        let step = tile - first;
        let start = tile * KEYS;
        // SAFETY: Same double-buffer protocol as `compute`: V and the other K buffer
        // were last read before the previous step's final barrier.
        unsafe {
            stage_tile(base.v, total, vbuf, start, head, thread, false);
            if tile + 1 < last {
                let next = base_address + ((step + 1) & 1) as u32 * TILE_BYTES;
                stage_tile(base.k, total, next, start + KEYS, head, thread, true);
            }
        }
        ops::commit();
        let kbuf = base_address + (step & 1) as u32 * TILE_BYTES;
        let mut weights = [([0.0_f32; 1], [1.0_f32; 1]); M];
        each_token::<M>(|z| {
            if tokens[z].owns(tile) {
                // SAFETY: K(tile) was published by the previous barrier; token z's Q row.
                let s = unsafe { State::<1>::scores(tokens[z].input, qhead, kbuf, lane) };
                weights[z] = states[z].update(tokens[z].input, start + lane, s);
            }
        });
        ops::wait_all();
        math::barrier();
        each_token::<M>(|z| {
            if tokens[z].owns(tile) {
                let count = KEYS.min(tokens[z].total - start);
                let (p, alpha) = weights[z];
                states[z].accumulate::<false>(vbuf, lane, count, &p, &alpha);
            }
        });
        math::barrier();
    }
    each_token::<M>(|z| {
        if tokens[z].active {
            // SAFETY: This CTA owns (head, split) of token z's M1 workspace row.
            unsafe { states[z].store(tokens[z].input, qhead, split, lane) };
        }
    });
}

/// `canonical_dispatch` plus `dispatch` admission for all T tokens at once.
#[inline(always)]
unsafe fn shared_dispatch(input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    let (thread, head, split) = math::coordinates();
    let z: u32;
    // SAFETY: Reading the CTA z coordinate has no memory effects.
    unsafe {
        core::arch::asm!("mov.u32 {z}, %ctaid.z;", z = out(reg32) z, options(nomem, nostack));
    }
    if z != 0
        || !(1..=5).contains(&input.rows)
        || qheads != 24
        || kvheads != 4
        || width != 256
        || input.capacity == 0
        || input.capacity > 262144
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > 85
        || !(input.scale > 0.0 && input.scale <= f32::MAX)
        || (input.q as usize | input.k as usize | input.v as usize) & 15 != 0
    {
        return;
    }
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= 4 || split >= input.slots {
        return;
    }
    let base = shared_base();
    // SAFETY: Every CTA takes the same specialization uniformly.
    unsafe {
        match input.rows {
            1 => compute_shared::<1>(input, head, split, thread, base),
            2 => compute_shared::<2>(input, head, split, thread, base),
            3 => compute_shared::<3>(input, head, split, thread, base),
            4 => compute_shared::<4>(input, head, split, thread, base),
            5 => compute_shared::<5>(input, head, split, thread, base),
            _ => {}
        }
    }
}

/// Exact shared-cache canonical BF16 partials: per token bit-identical to
/// `attention_split_canonical_bf16_v2` (and so to M1 v2 at `past + z`).
///
/// # Safety
/// The `attention_split_canonical_bf16_v2` contract, except the grid is
/// [4,slots,1]. Extra Z CTAs exit before any memory access.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_shared_bf16_v2(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    partial: *mut f32,
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    past: u32,
    capacity: u32,
    split_slots: u32,
    scale: f32,
) {
    // SAFETY: Caller provides the allocations and exact launch contract above.
    unsafe {
        shared_dispatch(
            Inputs {
                q,
                k,
                v,
                partial,
                rows: rows as usize,
                past: past as usize,
                capacity: capacity as usize,
                slots: split_slots as usize,
                scale,
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}

/// Device-position form of `attention_split_shared_bf16_v2`.
///
/// # Safety
/// The `attention_split_canonical_bf16_v2_position` contract with grid [4,slots,1].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_shared_bf16_v2_position(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    partial: *mut f32,
    position: *const u32,
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    capacity: u32,
    split_slots: u32,
    scale: f32,
) {
    // SAFETY: Position is a live device scalar initialized earlier on this stream.
    let past = unsafe { position.read_volatile() };
    // SAFETY: Caller provides all rows and exact launch geometry as above.
    unsafe {
        shared_dispatch(
            Inputs {
                q,
                k,
                v,
                partial,
                rows: rows as usize,
                past: past as usize,
                capacity: capacity as usize,
                slots: split_slots as usize,
                scale,
            },
            query_heads,
            kv_heads,
            width,
        );
    }
}
