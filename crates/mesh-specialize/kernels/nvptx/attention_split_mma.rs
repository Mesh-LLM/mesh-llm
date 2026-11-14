//! Grouped tensor-core BF16 split-sequence D256 verify attention (opt-in `v2_mma`).
//!
//! Same ABI, grid `[4,slots,1]` and 258-float partial record as the v2 path.
//! Four warps own one (KV head, split). The `rows x 6` GQA query heads of the group
//! are packed into the M dimension of `mma.sync.m16n8k16`: `m = row * 6 + head_in_group`,
//! so `rows <= 5` fits two 16-row M-tiles (rows 2..=5 are host-dispatched).
//!
//! Warp `w` owns M-tile `w & 1` and channel half `w >> 1`.
//! - QK: BF16 `mma` over 16 k-steps and four 8-key n-tiles. Q fragments come straight
//!   from a shared cache loaded once; K B-fragments come from swizzled shared.
//!   Only the first two warps compute QK; the other two read their shared scores.
//!   The live partition uses NInfer's
//!   minimum 64 keys, 32-key rounding and 85-split target for the RTX 5090.
//! - Softmax: v2 arithmetic (`exp2((s*scale - m) * log2 e)`), row max/sum reduced across
//!   the four lanes that share a row; per-row causal mask `key <= past + row`.
//! - PV: probabilities are split `p = hi + lo` into two BF16 values (`hi = RNE(p)`,
//!   `lo = RNE(p - hi)`) and each feeds one BF16 `mma` against the unconverted BF16 V
//!   (`ldmatrix.trans`), FP32 accumulate, so P keeps ~16 mantissa bits.
//!   The softmax denominator sums the unrounded FP32 `p`.
//!
//! Shared layout (49,152 B static): K, V, Q, each BF16 [32,256] = 16 KiB, all rows with
//! the 16-byte chunk index XOR `row & 7`. Q remains resident in shared instead of
//! registers: the high+low PV accuracy contract otherwise spills the two-warp tile.
//! The retired K tile holds 4096 bytes of shared scores between QK and PV.
use super::{
    attention_prompt_ops as ops, attention_prompt_pipelined::unroll, attention_split::MAX_SLOTS,
};
use core::arch::asm;

#[path = "attention_split_mma/vf16.rs"]
mod vf16;

const THREADS: usize = 128;
const KEYS: usize = 32;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const GROUP: usize = 6;
const MAX_ROWS: usize = 5;
/// Bytes of one unpadded 256-element BF16 row.
const ROW_BYTES: u32 = 512;
const TILE_BYTES: u32 = KEYS as u32 * ROW_BYTES;
const V_OFFSET: u32 = TILE_BYTES;
const Q_OFFSET: u32 = 2 * TILE_BYTES;
/// 16-byte chunks in one K or V tile.
const CHUNKS: usize = KEYS * WIDTH / 8;
/// Channel n-tiles (8 channels) owned by one warp.
const CHANNEL_TILES: usize = 16;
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

#[inline(always)]
fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Statically allocates K, V and Q (three BF16 [32,256] tiles) per CTA.
    unsafe {
        asm!(".shared .align 16 .b8 attention_split_mma_tiles[49152];",
        "mov.u32 {base}, attention_split_mma_tiles;", base=out(reg32)base, options(nostack));
    }
    base
}

/// Byte address of the 16-byte chunk `chunk` of tile row `row` (XOR-swizzled).
#[inline(always)]
fn swizzled(tile: u32, row: u32, chunk: u32) -> u32 {
    tile + row * ROW_BYTES + ((chunk ^ (row & 7)) << 4)
}

/// Copy one 32-key K or V tile into shared; positions at or past `total` are
/// zero-filled so masked keys never feed poison into QK or PV.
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
) {
    let mut chunk = thread;
    while chunk < CHUNKS {
        let row = chunk / (WIDTH / 8);
        let column = chunk % (WIDTH / 8);
        let address = swizzled(destination, row as u32, column as u32);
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

/// Neutral records for splits past the last active tile.
#[inline(always)]
unsafe fn clear_inactive(input: Inputs, head: usize, split: usize, thread: usize) {
    let mut index = thread;
    while index < input.rows * GROUP * STRIDE {
        let row = index / (GROUP * STRIDE);
        let qhead = head * GROUP + (index / STRIDE) % GROUP;
        let item = index % STRIDE;
        let output = ((row * 24 + qhead) * input.slots + split) * STRIDE + item;
        let value = if item == 0 { f32::NEG_INFINITY } else { 0.0 };
        // SAFETY: Every thread owns distinct workspace elements in this inactive split.
        unsafe {
            input.partial.add(output).write(value);
        }
        index += THREADS;
    }
}

/// Fragment geometry of one thread. `gid` selects A/C rows `gid` and `gid + 8`; `tid4`
/// selects the column pair `2 * tid4, 2 * tid4 + 1` of A/B/C fragments.
#[derive(Clone, Copy)]
struct Geometry {
    lane: u32,
    gid: u32,
    tid4: u32,
    mtile: u32,
    half: u32,
}

impl Geometry {
    #[inline(always)]
    fn new(thread: usize) -> Self {
        let (warp, lane) = ((thread / 32) as u32, (thread % 32) as u32);
        Self {
            lane,
            gid: lane >> 2,
            tid4: lane & 3,
            mtile: warp & 1,
            half: warp >> 1,
        }
    }

    /// Packed row `m = row * 6 + head_in_group` of fragment row `0` or `1` (`gid`, `gid+8`).
    #[inline(always)]
    fn packed_row(self, which: u32) -> usize {
        (self.mtile * 16 + self.gid + which * 8) as usize
    }
}

/// S = Q K^T for this warp's M-tile over the 32 keys of `kbuf`: one `[4][4]` C fragment
/// per 8-key n-tile.
///
/// # Safety
/// `kbuf` and `qbuf` are swizzled 16 KiB tiles published by a CTA barrier.
#[inline(always)]
fn scores(qbuf: u32, kbuf: u32, g: Geometry) -> [[f32; 4]; 4] {
    let (matrix, row) = (g.lane >> 3, g.lane & 7);
    let mut s = [[0.0_f32; 4]; 4];
    unroll!(PAIR in [0, 1] {
        unroll!(KS in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            let qrow = g.mtile * 16 + (g.lane & 7) + ((g.lane >> 3) & 1) * 8;
            let a = ops::load_matrix_x4(swizzled(qbuf, qrow, KS as u32 * 2 + (g.lane >> 4)));
            let chunk = KS as u32 * 2 + (matrix & 1);
            // Matrices: (n-tile 2p, chunk), (2p, chunk+1), (2p+1, chunk), (2p+1, chunk+1).
            let key = (PAIR as u32 * 2 + (matrix >> 1)) * 8 + row;
            let b = ops::load_matrix_x4(swizzled(kbuf, key, chunk));
            ops::mma_bf16(&mut s[PAIR * 2], a, b[0], b[1]);
            ops::mma_bf16(&mut s[PAIR * 2 + 1], a, b[2], b[3]);
        });
    });
    s
}

/// Share producer scores with the channel-half consumer after retiring the K tile.
///
/// No branch may surround a barrier: LLVM tail-duplicated the publishing barrier into
/// both `half` arms, which synccheck reports as divergent. Every warp therefore stores
/// (consumers into a disjoint scratch 4 KiB of the retired tile) and every warp reloads
/// the producer words, so producer scores round-trip bit-exactly through shared.
#[inline(always)]
fn shared_scores(qbuf: u32, kbuf: u32, g: Geometry) -> [[f32; 4]; 4] {
    let mut result = [[0.0; 4]; 4];
    if g.half == 0 {
        result = scores(qbuf, kbuf, g);
    }
    // Every QK reader must finish before the K tile becomes score storage.
    ops::barrier();
    let offset = kbuf + (g.mtile * 32 + g.lane) * 64;
    let store = offset + g.half * 4096;
    unroll!(N in [0, 1, 2, 3] {
        unroll!(C in [0, 1, 2, 3] {
            super::attention_split_math::store_word(store + (N * 4 + C) as u32 * 4,
                result[N][C].to_bits());
        });
    });
    ops::barrier();
    unroll!(N in [0, 1, 2, 3] {
        unroll!(C in [0, 1, 2, 3] {
            result[N][C] = f32::from_bits(super::kv_fp8_hadamard::load(
                offset + (N * 4 + C) as u32 * 4));
        });
    });
    result
}

/// Split probabilities into high and residual BF16 pairs.
#[inline(always)]
fn split_pair(a: f32, b: f32) -> (u32, u32) {
    let hi = ops::pack_bf16x2(a, b);
    let lo = ops::pack_bf16x2(
        a - f32::from_bits(hi << 16),
        b - f32::from_bits(hi & 0xffff_0000),
    );
    (hi, lo)
}

/// Probability A fragments (high and low BF16 parts) for the two 16-key k-steps.
type PFragments = [[u32; 4]; 2];

struct State {
    /// C fragments of this warp's 16 channel n-tiles.
    acc: [[f32; 4]; CHANNEL_TILES],
    maximum: [f32; 2],
    /// Lane-local partial denominator; reduced across the quad once in `store`.
    sum: [f32; 2],
}

impl State {
    #[inline(always)]
    fn new() -> Self {
        Self {
            acc: [[0.0; 4]; CHANNEL_TILES],
            maximum: [f32::NEG_INFINITY; 2],
            sum: [0.0; 2],
        }
    }

    /// One max/exp update per fragment row for the whole tile. `bound` is the exclusive
    /// visible key limit (`past + row + 1`, or 0 for padding rows).
    #[inline(always)]
    fn update(
        &mut self,
        bound: [usize; 2],
        scale: f32,
        start: usize,
        g: Geometry,
        s: &[[f32; 4]; 4],
    ) -> (PFragments, PFragments) {
        let mut score = [[f32::NEG_INFINITY; 4]; 4];
        unroll!(NT in [0, 1, 2, 3] {
            unroll!(C in [0, 1, 2, 3] {
                let key = start + NT * 8 + 2 * g.tid4 as usize + (C & 1);
                if key < bound[C >> 1] {
                    score[NT][C] = s[NT][C] * scale;
                }
            });
        });
        let mut p = [[0.0_f32; 4]; 4];
        let mut alpha = [1.0_f32; 2];
        unroll!(R in [0, 1] {
            let mut local = f32::NEG_INFINITY;
            unroll!(NT in [0, 1, 2, 3] {
                local = ops::max(local, ops::max(score[NT][R * 2], score[NT][R * 2 + 1]));
            });
            let tile_max = ops::quad_max(local);
            // Quad-uniform: skips tiles entirely above this row's causal limit.
            if tile_max > f32::NEG_INFINITY {
                let next = ops::max(self.maximum[R], tile_max);
                alpha[R] = if self.maximum[R] == f32::NEG_INFINITY {
                    0.0
                } else {
                    ops::exp2((self.maximum[R] - next) * LOG2_E)
                };
                let mut total = 0.0_f32;
                unroll!(NT in [0, 1, 2, 3] {
                    p[NT][R * 2] = ops::exp2((score[NT][R * 2] - next) * LOG2_E);
                    p[NT][R * 2 + 1] = ops::exp2((score[NT][R * 2 + 1] - next) * LOG2_E);
                    total += p[NT][R * 2] + p[NT][R * 2 + 1];
                });
                self.sum[R] = self.sum[R] * alpha[R] + total;
                self.maximum[R] = next;
            }
        });
        unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            self.acc[N][0] *= alpha[0];
            self.acc[N][1] *= alpha[0];
            self.acc[N][2] *= alpha[1];
            self.acc[N][3] *= alpha[1];
        });
        let mut hi = [[0_u32; 4]; 2];
        let mut lo = [[0_u32; 4]; 2];
        unroll!(KSTEP in [0, 1] {
            // C fragments of n-tiles 2s, 2s+1 are exactly the A fragment of k-step s.
            let parts = [
                split_pair(p[KSTEP * 2][0], p[KSTEP * 2][1]),
                split_pair(p[KSTEP * 2][2], p[KSTEP * 2][3]),
                split_pair(p[KSTEP * 2 + 1][0], p[KSTEP * 2 + 1][1]),
                split_pair(p[KSTEP * 2 + 1][2], p[KSTEP * 2 + 1][3]),
            ];
            unroll!(I in [0, 1, 2, 3] {
                hi[KSTEP][I] = parts[I].0;
                lo[KSTEP][I] = parts[I].1;
            });
        });
        (hi, lo)
    }

    /// O += P V over the 32 keys of `vbuf` for this warp's M-tile and channel half.
    #[inline(always)]
    fn accumulate(&mut self, vbuf: u32, g: Geometry, hi: &PFragments, lo: &PFragments) {
        let (matrix, row) = (g.lane >> 3, g.lane & 7);
        unroll!(PAIR in [0, 1, 2, 3, 4, 5, 6, 7] {
            unroll!(KSTEP in [0, 1] {
                // Finish each channel pair before loading the next V fragment.
                let key = KSTEP as u32 * 16 + (matrix & 1) * 8 + row;
                let chunk = g.half * CHANNEL_TILES as u32 + PAIR as u32 * 2 + (matrix >> 1);
                let b = ops::load_matrix_x4_trans(swizzled(vbuf, key, chunk));
                ops::mma_bf16(&mut self.acc[PAIR * 2], hi[KSTEP], b[0], b[1]);
                ops::mma_bf16(&mut self.acc[PAIR * 2], lo[KSTEP], b[0], b[1]);
                ops::mma_bf16(&mut self.acc[PAIR * 2 + 1], hi[KSTEP], b[2], b[3]);
                ops::mma_bf16(&mut self.acc[PAIR * 2 + 1], lo[KSTEP], b[2], b[3]);
            });
        });
    }

    /// # Safety
    /// This CTA owns exactly (head, split); every valid row/channel record is unique.
    #[inline(always)]
    unsafe fn store(&self, input: Inputs, head: usize, split: usize, g: Geometry) {
        unroll!(R in [0, 1] {
            let sum = ops::quad_sum(self.sum[R]);
            let m = g.packed_row(R as u32);
            if m < input.rows * GROUP {
                let qhead = head * GROUP + m % GROUP;
                let offset = (((m / GROUP) * 24 + qhead) * input.slots + split) * STRIDE;
                // SAFETY: Valid rows only; channel-half-zero owns the metadata and
                // each warp owns its disjoint 128 channels.
                unsafe {
                    if g.half == 0 && g.tid4 == 0 {
                        input.partial.add(offset).write(self.maximum[R]);
                        input.partial.add(offset + 1).write(sum);
                    }
                    unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
                        let channel = (g.half as usize * CHANNEL_TILES + N) * 8 + 2 * g.tid4 as usize;
                        input.partial.add(offset + 2 + channel).write(self.acc[N][R * 2]);
                        input.partial.add(offset + 3 + channel).write(self.acc[N][R * 2 + 1]);
                    });
                }
            }
        });
    }
}

#[inline(always)]
unsafe fn compute<const VF16: bool>(
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    keys_per_split: usize,
    base: u32,
) {
    let g = Geometry::new(thread);
    let qbuf = base + Q_OFFSET;
    let mut chunk = thread;
    while chunk < CHUNKS {
        let packed = chunk / (WIDTH / 8);
        let column = chunk % (WIDTH / 8);
        let address = swizzled(qbuf, packed as u32, column as u32);
        if packed < input.rows * GROUP {
            let offset = ((packed / GROUP) * 24 + head * GROUP + packed % GROUP) * WIDTH;
            // SAFETY: Packed rows below rows*GROUP map to initialized aligned Q chunks.
            unsafe {
                ops::copy_16(address, input.q.add(offset + column * 8));
            }
        } else {
            ops::store_zero_16(address);
        }
        chunk += THREADS;
    }
    // Exclusive causal key limit of each fragment row; padding rows see no key.
    let bound = [0, 1].map(|which| {
        if g.packed_row(which as u32) < input.rows * GROUP {
            input.past + g.packed_row(which as u32) / GROUP + 1
        } else {
            0
        }
    });
    let total = input.past + input.rows;
    let tiles = total.div_ceil(KEYS);
    let begin = split * (keys_per_split / KEYS);
    let end = ((split + 1) * (keys_per_split / KEYS)).min(tiles);
    let vbuf = base + V_OFFSET;
    let mut state = State::new();
    ops::commit();
    ops::wait_all();
    ops::barrier();
    for tile in begin..end {
        let start = tile * KEYS;
        // SAFETY: The previous tile's consumers finish before the loop-ending barrier.
        unsafe {
            stage_tile(input.k, total, base, start, head, thread);
            stage_tile(input.v, total, vbuf, start, head, thread);
        }
        ops::commit();
        ops::wait_all();
        if VF16 {
            // FP16 V words back to the BF16 words the MMA reads (`vf16.rs`); own chunks only.
            vf16::convert_own_chunks(vbuf, thread);
        }
        ops::barrier();
        let s = shared_scores(qbuf, base, g);
        let (hi, lo) = state.update(bound, input.scale, start, g, &s);
        state.accumulate(vbuf, g, &hi, &lo);
        // No producer may replace K/V before all four consumer warps finish PV.
        ops::barrier();
    }
    // SAFETY: This CTA owns exactly (head,split).
    unsafe {
        state.store(input, head, split, g);
    }
}

#[inline(always)]
unsafe fn dispatch<const VF16: bool>(input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    if !(1..=MAX_ROWS).contains(&input.rows)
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
    let total = input.past + input.rows;
    let keys_per_split = (total.div_ceil(85).div_ceil(KEYS) * KEYS).max(64);
    let active = total.div_ceil(keys_per_split);
    if input.slots < active {
        return;
    }
    let (thread, head, split) = super::attention_split_math::coordinates();
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= 4 || split >= input.slots {
        return;
    }
    let base = shared_base();
    // SAFETY: Every CTA takes the same inactive or active branch uniformly.
    unsafe {
        if split >= active {
            clear_inactive(input, head, split, thread);
            return;
        }
        compute::<VF16>(input, head, split, thread, keys_per_split, base);
    }
}

/// Grouped tensor-core verify partial: FP32 (maximum, sum, unnormalized accumulator[256])
/// per split, same record layout as `attention_split_fine_bf16_v2`.
///
/// # Safety
/// Grid [4,slots,1], block [128,1,1], dynamic shared 0 (48 KiB static). Same data
/// contract as attention_split_fine_bf16_v2 with rows 1..=5 and slots>=min(85,
/// ceil(capacity/64)); splits use the live 85-target partition documented above.
/// Inactive splits write neutral records. Q, K and V must be 16-byte aligned
/// (checked; a misaligned or out-of-range launch returns without writing, so the host
/// must reject it first). Use fp8_kv_verify_v2_merge (natural-unit maxima) afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_bf16_mma(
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
    crate::grid_dependency::wait();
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
    crate::grid_dependency::launch_dependents();
}

/// Device-position form of attention_split_fine_bf16_mma.
///
/// # Safety
/// Same contract as attention_split_fine_bf16_mma with `past` read from `position`
/// (one initialized aligned device u32 updated earlier on the same stream), and the
/// argument order of attention_split_bf16_position. Slots must cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_bf16_mma_position(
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
    crate::grid_dependency::wait();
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
    crate::grid_dependency::launch_dependents();
}
