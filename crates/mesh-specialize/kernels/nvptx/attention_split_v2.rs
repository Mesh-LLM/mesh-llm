//! Lane-parallel-key BF16 split-sequence D256 verify attention (opt-in `v2`).
//!
//! Same ABI, grid `[4,slots,1]`, block 192 and workspace/reduce contract as
//! `attention_split_fine_bf16[_position]`. One CTA owns a (KV head, split); six
//! warps, one per query head. Differences from v1:
//! - A step is a 32-key tile and lane `j` owns key `j` of the tile. It computes the
//!   full 256-dim dot for every row from its own K row, so there is no per-key
//!   shuffle reduction. Scores for 32 keys come out at once.
//! - One warp-max and one exp2 per (row, tile) replace the per-key online-softmax
//!   update. The softmax denominator stays lane-local and is reduced once at the end.
//! - PV: lane `l` owns output channels `8l..8l+8`; `p_j` is broadcast by `shfl.idx`.
//! - K is double-buffered with `cp.async`, V is single-buffered and issued together
//!   with the next K tile, so both loads overlap the QK/softmax of the current tile.
//!   Two CTA barriers per 32 keys (v1: two per 16).
//! - Q is read straight from global (uniform address per warp, L1 resident) because
//!   the 48 KiB static shared budget is fully used by K0/K1/V.
//!
//! Shared layout (49,152 B static): K0 [32,256] BF16, K1, V, each 16 KiB. K rows are
//! stored with their 16-byte chunk index XOR `row & 7`, so lane-per-row 16-byte reads
//! are bank-conflict free. V rows are linear (lanes read consecutive chunks).
use super::{
    attention_prompt_ops as ops, attention_split::MAX_SLOTS, attention_split_math as math,
};
use core::arch::asm;

#[path = "attention_split_v2/shared.rs"]
mod shared;
#[path = "attention_split_v2/vf16.rs"]
mod vf16;

const THREADS: usize = 192;
const KEYS: usize = 32;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
/// Bytes of one unpadded 256-element BF16 row.
const ROW_BYTES: u32 = 512;
const TILE_BYTES: u32 = KEYS as u32 * ROW_BYTES;
const V_OFFSET: u32 = 2 * TILE_BYTES;
/// 16-byte chunks in one K or V tile.
const CHUNKS: usize = KEYS * WIDTH / 8;
const LOG2_E: f32 = core::f32::consts::LOG2_E;

#[derive(Clone, Copy)]
struct Inputs {
    q: *const u16,
    k: *const u16,
    v: *const u16,
    partial: *mut f32,
    rows: usize,
    past: usize,
    capacity: usize,
    slots: usize,
    scale: f32,
}

#[repr(align(16))]
struct Aligned([u32; 4]);

#[inline(always)]
fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Statically allocates K0, K1 and V (three BF16 [32,256] tiles) per CTA.
    unsafe {
        asm!(".shared .align 16 .b8 attention_split_v2_tiles[49152];",
        "mov.u32 {base}, attention_split_v2_tiles;", base=out(reg32)base, options(nostack));
    }
    base
}

#[inline(always)]
fn load_shared_v4(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Callers pass a 16-byte-aligned chunk inside a tile published by a barrier.
    unsafe {
        asm!("ld.shared.v4.b32 {{{a}, {b}, {c}, {d}}}, [{address}];",
        a=out(reg32)a, b=out(reg32)b, c=out(reg32)c, d=out(reg32)d,
        address=in(reg32)address, options(nostack));
    }
    [a, b, c, d]
}

#[inline(always)]
fn shuffle_xor(value: f32, mask: u32) -> f32 {
    let other: f32;
    // SAFETY: All 32 lanes of the warp execute every call (uniform control flow).
    unsafe {
        asm!("shfl.sync.bfly.b32 {other}, {value}, {mask}, 31, -1;",
        other=out(reg32)other, value=in(reg32)value, mask=in(reg32)mask,
        options(nomem, nostack));
    }
    other
}

#[inline(always)]
fn shuffle_index(value: f32, lane: u32) -> f32 {
    let other: f32;
    // SAFETY: All 32 lanes execute the call with the same warp-uniform source lane.
    unsafe {
        asm!("shfl.sync.idx.b32 {other}, {value}, {lane}, 31, -1;",
        other=out(reg32)other, value=in(reg32)value, lane=in(reg32)lane,
        options(nomem, nostack));
    }
    other
}

#[inline(always)]
fn warp_max(mut value: f32) -> f32 {
    let mut mask = 16;
    while mask != 0 {
        value = ops::max(value, shuffle_xor(value, mask));
        mask >>= 1;
    }
    value
}

#[inline(always)]
fn low(word: u32) -> f32 {
    f32::from_bits(word << 16)
}

#[inline(always)]
fn high(word: u32) -> f32 {
    f32::from_bits(word & 0xffff_0000)
}

#[inline(always)]
fn unpack(w: [u32; 4]) -> [f32; 8] {
    [
        low(w[0]),
        high(w[0]),
        low(w[1]),
        high(w[1]),
        low(w[2]),
        high(w[2]),
        low(w[3]),
        high(w[3]),
    ]
}

/// Copy one 32-key K or V tile (`swizzled` for K) into shared; positions at or past
/// `total` are zero-filled so masked keys never feed poison into PV.
///
/// # Safety
/// `source` is K or V `[capacity,4,256]` BF16, 16-byte aligned, initialized for
/// positions below `total`; `destination` is a 16 KiB tile in this CTA's shared window.
#[inline(always)]
unsafe fn stage_tile(
    source: *const u16,
    total: usize,
    destination: u32,
    start: usize,
    head: usize,
    thread: usize,
    swizzled: bool,
) {
    let mut chunk = thread;
    while chunk < CHUNKS {
        let row = chunk / (WIDTH / 8);
        let column = chunk % (WIDTH / 8);
        let physical = if swizzled { column ^ (row & 7) } else { column };
        let address = destination + row as u32 * ROW_BYTES + (physical as u32) * 16;
        let position = start + row;
        if position < total {
            // SAFETY: position < past+rows <= capacity; the 16-byte chunk is in-row.
            unsafe {
                ops::copy_16(
                    address,
                    source.add((position * 4 + head) * WIDTH + column * 8),
                );
            }
        } else {
            ops::store_zero_16(address);
        }
        chunk += THREADS;
    }
}

#[inline(always)]
unsafe fn clear_inactive(input: Inputs, head: usize, split: usize, thread: usize) {
    let mut index = thread;
    while index < input.rows * 6 * STRIDE {
        let row = index / (6 * STRIDE);
        let qhead = head * 6 + (index / STRIDE) % 6;
        let item = index % STRIDE;
        let output = ((row * 24 + qhead) * input.slots + split) * STRIDE + item;
        let value = if item == 0 { f32::NEG_INFINITY } else { 0.0 };
        // SAFETY: Every lane owns distinct workspace elements in this inactive split.
        unsafe {
            input.partial.add(output).write(value);
        }
        index += THREADS;
    }
}

struct State<const M: usize> {
    acc: [[f32; 8]; M],
    maximum: [f32; M],
    /// Lane-local partial denominator; reduced across the warp once in `store`.
    sum: [f32; M],
}

impl<const M: usize> State<M> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            acc: [[0.0; 8]; M],
            maximum: [f32::NEG_INFINITY; M],
            sum: [0.0; M],
        }
    }

    /// Lane `j` computes the 256-dim dot of every row with its own K row `j`.
    ///
    /// # Safety
    /// `input.q` is 16-byte-aligned BF16 `[rows,24,256]`; `kbuf` is a published tile.
    #[inline(always)]
    unsafe fn scores(input: Inputs, qhead: usize, kbuf: u32, lane: usize) -> [f32; M] {
        let mut s = [0.0_f32; M];
        let row = kbuf + lane as u32 * ROW_BYTES;
        let swizzle = (lane & 7) as u32;
        for chunk in 0..(WIDTH / 8) as u32 {
            let k = unpack(load_shared_v4(row + ((chunk ^ swizzle) << 4)));
            for r in 0..M {
                let index = (r * 24 + qhead) * WIDTH + chunk as usize * 8;
                // SAFETY: Dispatch validated rows<=8 and alignment; index is in Q.
                let q = unpack(unsafe { input.q.add(index).cast::<Aligned>().read().0 });
                for i in 0..8 {
                    s[r] = ops::fma(q[i], k[i], s[r]);
                }
            }
        }
        s
    }

    /// One max/exp update per row for the whole tile. Returns lane probabilities and
    /// the accumulator rescale (1 and 0 for rows with no visible key in the tile).
    #[inline(always)]
    fn update(&mut self, input: Inputs, position: usize, s: [f32; M]) -> ([f32; M], [f32; M]) {
        let mut p = [0.0_f32; M];
        let mut alpha = [1.0_f32; M];
        for r in 0..M {
            let score = if position <= input.past + r {
                s[r] * input.scale
            } else {
                f32::NEG_INFINITY
            };
            let tile_max = warp_max(score);
            // Warp-uniform: skips tiles entirely above this row's causal limit.
            if tile_max > f32::NEG_INFINITY {
                let next = self.maximum[r].max(tile_max);
                alpha[r] = if self.maximum[r] == f32::NEG_INFINITY {
                    0.0
                } else {
                    ops::exp2((self.maximum[r] - next) * LOG2_E)
                };
                p[r] = ops::exp2((score - next) * LOG2_E);
                self.sum[r] = self.sum[r] * alpha[r] + p[r];
                self.maximum[r] = next;
            }
        }
        (p, alpha)
    }

    /// Lane `l` owns channels `8l..8l+8`; `p` of key `j` is broadcast from lane `j`.
    /// `VF16` reads FP16 V words (`cvt.f32.f16`) instead of BF16 (`vf16.rs`).
    #[inline(always)]
    fn accumulate<const VF16: bool>(
        &mut self,
        vbuf: u32,
        lane: usize,
        count: usize,
        p: &[f32; M],
        alpha: &[f32; M],
    ) {
        for r in 0..M {
            for i in 0..8 {
                self.acc[r][i] *= alpha[r];
            }
        }
        for key in 0..count {
            let words = load_shared_v4(vbuf + key as u32 * ROW_BYTES + lane as u32 * 16);
            let v = if VF16 {
                vf16::unpack(words)
            } else {
                unpack(words)
            };
            for r in 0..M {
                let weight = shuffle_index(p[r], key as u32);
                for i in 0..8 {
                    self.acc[r][i] = ops::fma(weight, v[i], self.acc[r][i]);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn store(&self, input: Inputs, qhead: usize, split: usize, lane: usize) {
        for row in 0..M {
            let offset = ((row * 24 + qhead) * input.slots + split) * STRIDE;
            let sum = math::warp_sum(self.sum[row]);
            // SAFETY: One warp/head owns this workspace row; lane zero owns its metadata.
            unsafe {
                if lane == 0 {
                    input.partial.add(offset).write(self.maximum[row]);
                    input.partial.add(offset + 1).write(sum);
                }
                for i in 0..8 {
                    input
                        .partial
                        .add(offset + 2 + lane * 8 + i)
                        .write(self.acc[row][i]);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn compute<const M: usize, const VF16: bool>(
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    active: usize,
    base: u32,
) {
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let total = input.past + input.rows;
    let tiles = total.div_ceil(KEYS);
    let begin = tiles * split / active;
    let end = tiles * (split + 1) / active;
    let vbuf = base + V_OFFSET;
    let mut state = State::<M>::new();
    // SAFETY: K0 is this CTA's tile; tails zero-fill without reading poison.
    unsafe {
        stage_tile(input.k, total, base, begin * KEYS, head, thread, true);
    }
    ops::commit();
    ops::wait_all();
    math::barrier();
    for tile in begin..end {
        let step = tile - begin;
        let start = tile * KEYS;
        // SAFETY: V is free (all PV of the previous tile precedes the last barrier);
        // K[(step+1)&1] was last read by the previous tile's QK, before its barrier.
        unsafe {
            stage_tile(input.v, total, vbuf, start, head, thread, false);
            if tile + 1 < end {
                let next = base + ((step + 1) & 1) as u32 * TILE_BYTES;
                stage_tile(input.k, total, next, start + KEYS, head, thread, true);
            }
        }
        ops::commit();
        let kbuf = base + (step & 1) as u32 * TILE_BYTES;
        // SAFETY: K(tile) was published by the barrier that ended the previous step.
        let s = unsafe { State::<M>::scores(input, qhead, kbuf, lane) };
        let (p, alpha) = state.update(input, start + lane, s);
        // V(tile) and K(tile+1) must be complete and visible to all warps.
        ops::wait_all();
        math::barrier();
        state.accumulate::<VF16>(vbuf, lane, KEYS.min(total - start), &p, &alpha);
        // No producer may replace V before all six consumer warps finish PV.
        math::barrier();
    }
    // SAFETY: This CTA owns exactly (head,split); every query/channel is unique.
    unsafe {
        state.store(input, qhead, split, lane);
    }
}

#[inline(always)]
unsafe fn dispatch<const VF16: bool>(input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    if !(1..=8).contains(&input.rows)
        || qheads != 24
        || kvheads != 4
        || width != 256
        || input.capacity == 0
        || input.capacity > 262144
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > MAX_SLOTS
        || !(input.scale > 0.0 && input.scale <= f32::MAX)
        || (input.q as usize | input.k as usize | input.v as usize) & 15 != 0
    {
        return;
    }
    let active = (input.past + input.rows).div_ceil(KEYS).min(input.slots);
    let (thread, head, split) = math::coordinates();
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= 4 || split >= input.slots {
        return;
    }
    let base = shared_base();
    // SAFETY: Every CTA takes the same specialization or inactive branch uniformly.
    unsafe {
        if split >= active {
            clear_inactive(input, head, split, thread);
            return;
        }
        match input.rows {
            1 => compute::<1, VF16>(input, head, split, thread, active, base),
            2 => compute::<2, VF16>(input, head, split, thread, active, base),
            3 => compute::<3, VF16>(input, head, split, thread, active, base),
            4 => compute::<4, VF16>(input, head, split, thread, active, base),
            5 => compute::<5, VF16>(input, head, split, thread, active, base),
            6 => compute::<6, VF16>(input, head, split, thread, active, base),
            7 => compute::<7, VF16>(input, head, split, thread, active, base),
            8 => compute::<8, VF16>(input, head, split, thread, active, base),
            _ => {}
        }
    }
}

/// Lane-parallel-key verify partial: FP32 (maximum, sum, unnormalized accumulator[256])
/// per split, same record layout as `attention_split_fine_bf16`.
///
/// # Safety
/// Grid [4,slots,1], block [192,1,1], dynamic shared 0 (48 KiB static). Same data
/// contract as attention_split_bf16 with slots>=min(85,ceil((past+rows)/16)); splits
/// cover 32-key tiles, active=min(ceil((past+rows)/32),slots), inactive splits write
/// neutral records. Additionally Q, K and V must be 16-byte aligned (checked; a
/// misaligned launch returns without writing, so the host must reject it first).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_bf16_v2(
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
    // SAFETY: Caller upholds the allocation, launch, and finite-input contracts above.
    unsafe {
        dispatch::<false>(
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

/// Device-position form of attention_split_fine_bf16_v2.
///
/// # Safety
/// Same contract as attention_split_fine_bf16_v2 with `past` read from `position`
/// (one initialized aligned device u32 updated earlier on the same stream), and the
/// argument order of attention_split_bf16_position. Slots must cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_bf16_v2_position(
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
    // SAFETY: Position is a live initialized device scalar, stream-ordered before this launch.
    let past = unsafe { position.read_volatile() };
    // SAFETY: Caller upholds the same data/launch contract as the by-value variant.
    unsafe {
        dispatch::<false>(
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

// Inactive per-query lift. Ordinary entries and their arithmetic above stay intact.
#[inline(always)]
unsafe fn canonical_dispatch(mut input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    let token: u32;
    // SAFETY: Reading the CTA z coordinate has no memory effects.
    unsafe {
        asm!("mov.u32 {token}, %ctaid.z;", token=out(reg32)token, options(nomem, nostack));
    }
    let token = token as usize;
    if !(1..=5).contains(&input.rows)
        || token >= input.rows
        || input.capacity == 0
        || input.capacity > 262144
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > 85
    {
        return;
    }
    // SAFETY: Caller allocates all T compact Q/workspace rows; each z CTA selects
    // one disjoint row. The unchanged dispatch validates geometry and alignment.
    unsafe {
        input.q = input.q.add(token * 24 * WIDTH);
        input.partial = input.partial.add(token * 24 * input.slots * STRIDE);
        input.past += token;
        input.rows = 1;
        dispatch::<false>(input, qheads, kvheads, width);
    }
}

/// Inactive canonical BF16 per-query ordinary M1 v2 partials.
///
/// # Safety
/// Grid [4,slots,T], block [192,1,1], dynamic shared 0, static shared 49152.
/// Q is aligned BF16 [T,24,256], K/V aligned BF16 [capacity,4,256], partial
/// FP32 [T,24,slots,258]. T=1..5, slots=1..85 frozen by the ordinary session.
/// Inputs are finite through past+T; past+T<=capacity<=262144. Every z executes
/// unchanged M1 v2 at past+z with active=min(ceil((past+z+1)/32),slots).
/// Merge with unchanged attention_split_reduce_bf16 over T rows and frozen slots.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_canonical_bf16_v2(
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
        canonical_dispatch(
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

/// Device-position form of attention_split_canonical_bf16_v2.
///
/// # Safety
/// Same allocation/launch contract as the value-past entry. Position is one live
/// aligned initialized device u32, stream-ordered before launch; it stores base
/// past, not past+z. Its replay interval must fit the frozen allocation and slots.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_canonical_bf16_v2_position(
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
        canonical_dispatch(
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
