//! FP8 verify MMA. Private fragment mapping duplicated from attention_split_mma.
//! Codes times FP16 scale round to BF16 before QK/PV. Fine 16-key partitions
//! are retained; each MMA tile covers up to 32 keys within its own partition.
use super::{
    attention_prompt_ops as ops, attention_prompt_pipelined::unroll, attention_split::MAX_SLOTS,
    attention_split_math as math, kv_fp8 as codec,
};
use core::arch::asm;

const THREADS: usize = 128;
const KEYS: usize = 32;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const GROUP: usize = 6;
const MAX_ROWS: usize = 5;
/// Bytes of one unpadded 256-element BF16 row.
const ROW_BYTES: u32 = 512;
const TILE_BYTES: u32 = KEYS as u32 * ROW_BYTES;
const V_OFFSET: u32 = 2 * TILE_BYTES;
/// 16-byte chunks in one K or V tile.
const CHUNKS: usize = KEYS * WIDTH / 2;
/// Channel n-tiles (8 channels) owned by one warp.
const CHANNEL_TILES: usize = 16;
const LOG2_E: f32 = core::f32::consts::LOG2_E;

#[derive(Clone, Copy)]
struct Inputs {
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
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
    // SAFETY: Statically allocates K0, K1 and V (three BF16 [32,256] tiles) per CTA.
    unsafe {
        asm!(".shared .align 16 .b8 attention_split_fp8_mma_tiles[49152];",
        "mov.u32 {base}, attention_split_fp8_mma_tiles;", base=out(reg32)base, options(nostack));
    }
    base
}

/// Byte address of the 16-byte chunk `chunk` of tile row `row` (XOR-swizzled).
#[inline(always)]
fn swizzled(tile: u32, row: u32, chunk: u32) -> u32 {
    tile + row * ROW_BYTES + ((chunk ^ (row & 7)) << 4)
}

/// Decode one tile into the BF16 MMA swizzle, zero-filling partition tails.
/// # Safety
/// Source/scales cover initialized rows below total; destination is a 16 KiB tile.
#[inline(always)]
unsafe fn stage_tile<const HW: bool>(
    source: (*const u8, *const u16),
    total: usize,
    destination: u32,
    start: usize,
    head: usize,
    thread: usize,
) {
    let mut word = thread;
    while word < CHUNKS {
        let row = word / (WIDTH / 2);
        let channel = (word % (WIDTH / 2)) * 2;
        let position = start + row;
        let packed = if position < total {
            let index = position * 4 + head;
            // SAFETY: The entry bounds total by capacity; channel is an aligned in-row pair.
            unsafe {
                let scale = codec::f16_to_fp32(source.1.add(index).read());
                let codes = source.0.add(index * WIDTH + channel).cast::<u16>().read();
                codec::dequant_pair::<HW>(codes, scale)
            }
        } else {
            0
        };
        let address =
            swizzled(destination, row as u32, (channel / 8) as u32) + (channel % 8) as u32 * 2;
        math::store_word(address, packed);
        word += THREADS;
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

/// Q rows of this thread's two fragment rows, read straight from global.
#[derive(Clone, Copy)]
struct QRows {
    q: *const u16,
    /// Element offset of `[row, qhead, 0]`.
    offset: [usize; 2],
    valid: [bool; 2],
    pair: usize,
}

impl QRows {
    #[inline(always)]
    fn new(input: Inputs, head: usize, g: Geometry) -> Self {
        let m = [g.packed_row(0), g.packed_row(1)];
        let valid = [m[0] < input.rows * GROUP, m[1] < input.rows * GROUP];
        let offset = m.map(|m| ((m / GROUP) * 24 + head * GROUP + m % GROUP) * WIDTH);
        Self {
            q: input.q,
            offset,
            valid,
            pair: 2 * g.tid4 as usize,
        }
    }

    /// Two consecutive BF16 of fragment row `which` starting at element `element`.
    ///
    /// # Safety
    /// `q` is 4-byte aligned BF16 `[rows,24,256]`; `element + pair + 1 < 256`.
    #[inline(always)]
    unsafe fn word(&self, which: usize, element: usize) -> u32 {
        if self.valid[which] {
            // SAFETY: Valid rows address inside Q; offset, element and pair are even.
            unsafe {
                self.q
                    .add(self.offset[which] + element + self.pair)
                    .cast::<u32>()
                    .read()
            }
        } else {
            0
        }
    }

    /// A fragment of k-step `ks`: (row, k), (row+8, k), (row, k+8), (row+8, k+8).
    #[inline(always)]
    unsafe fn fragment(&self, ks: usize) -> [u32; 4] {
        // SAFETY: Forwarded contract of `word`.
        unsafe {
            [
                self.word(0, ks * 16),
                self.word(1, ks * 16),
                self.word(0, ks * 16 + 8),
                self.word(1, ks * 16 + 8),
            ]
        }
    }
}

/// S = Q K^T for this warp's M-tile over the 32 keys of `kbuf`: one `[4][4]` C fragment
/// per 8-key n-tile.
///
/// # Safety
/// `kbuf` is a K tile published by a barrier; `q` obeys `QRows::word`.
#[inline(always)]
unsafe fn scores(q: &QRows, kbuf: u32, g: Geometry) -> [[f32; 4]; 4] {
    let (matrix, row) = (g.lane >> 3, g.lane & 7);
    let mut s = [[0.0_f32; 4]; 4];
    unroll!(KS in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
        // SAFETY: Forwarded contract of `fragment`.
        let a = unsafe { q.fragment(KS) };
        let chunk = KS as u32 * 2 + (matrix & 1);
        unroll!(PAIR in [0, 1] {
            // Matrices: (n-tile 2p, chunk), (2p, chunk+1), (2p+1, chunk), (2p+1, chunk+1).
            let key = (PAIR as u32 * 2 + (matrix >> 1)) * 8 + row;
            let b = ops::load_matrix_x4(swizzled(kbuf, key, chunk));
            ops::mma_bf16(&mut s[PAIR * 2], a, b[0], b[1]);
            ops::mma_bf16(&mut s[PAIR * 2 + 1], a, b[2], b[3]);
        });
    });
    s
}

/// Split `a`, `b` into two BF16 pairs with `hi + lo ~= value` to about 16 mantissa bits.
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
        unroll!(KSTEP in [0, 1] {
            // Matrices: (keys 16s..+8, chunk n), (keys +8, chunk n), (.., chunk n+1), (.., n+1).
            let key = KSTEP as u32 * 16 + (matrix & 1) * 8 + row;
            unroll!(PAIR in [0, 1, 2, 3, 4, 5, 6, 7] {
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
                // SAFETY: Valid rows only; the channel-half-zero warp owns the metadata and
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
unsafe fn compute<const HW: bool>(
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    active: usize,
    base: u32,
) {
    let g = Geometry::new(thread);
    let q = QRows::new(input, head, g);
    // Exclusive causal key limit of each fragment row; padding rows see no key.
    let bound = [0, 1].map(|which| {
        if q.valid[which] {
            input.past + g.packed_row(which as u32) / GROUP + 1
        } else {
            0
        }
    });
    let tiles = (input.past + input.rows).div_ceil(16);
    let begin = (tiles * split / active) * 16;
    let end = (tiles * (split + 1) / active) * 16;
    let total = (input.past + input.rows).min(end);
    let bound = bound.map(|limit| limit.min(total));
    let vbuf = base + V_OFFSET;
    let mut state = State::new();
    // SAFETY: K0 is this CTA's tile; tails zero-fill without reading poison.
    unsafe {
        stage_tile::<HW>((input.k, input.k_scale), total, base, begin, head, thread);
    }
    ops::barrier();
    for start in (begin..end).step_by(KEYS) {
        let step = (start - begin) / KEYS;
        // SAFETY: V is free (all PV of the previous tile precedes the last barrier);
        // K[(step+1)&1] was last read by the previous tile's QK, before its barrier.
        unsafe {
            stage_tile::<HW>((input.v, input.v_scale), total, vbuf, start, head, thread);
            if start + KEYS < end {
                let next = base + ((step + 1) & 1) as u32 * TILE_BYTES;
                stage_tile::<HW>(
                    (input.k, input.k_scale),
                    total,
                    next,
                    start + KEYS,
                    head,
                    thread,
                );
            }
        }
        let kbuf = base + (step & 1) as u32 * TILE_BYTES;
        // SAFETY: K(tile) was published by the barrier that ended the previous step.
        let s = unsafe { scores(&q, kbuf, g) };
        let (hi, lo) = state.update(bound, input.scale, start, g, &s);
        // V(tile) and K(tile+1) must be complete and visible to all warps.
        ops::barrier();
        state.accumulate(vbuf, g, &hi, &lo);
        // No producer may replace V before all four consumer warps finish PV.
        ops::barrier();
    }
    // SAFETY: This CTA owns exactly (head,split).
    unsafe {
        state.store(input, head, split, g);
    }
}

#[inline(always)]
unsafe fn dispatch<const HW: bool>(input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    if !(2..=MAX_ROWS).contains(&input.rows)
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
    let active = (input.past + input.rows).div_ceil(16).min(input.slots);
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
        compute::<HW>(input, head, split, thread, active, base);
    }
}

/// Grouped tensor-core verify partial: FP32 (maximum, sum, unnormalized accumulator[256])
/// per split, same record layout as `attention_split_fine_bf16_v2`.
///
/// # Safety
/// Grid [4,slots,1], block [128,1,1], dynamic shared 0 (48 KiB static). Same data
/// contract as attention_split_fine_fp8 with rows 2..=5 and slots>=min(85,
/// ceil((past+rows)/16)); splits cover 16-key tiles, active=min(ceil((past+rows)/16),
/// slots), inactive splits write neutral records. Q, K and V must be 16-byte aligned
/// (checked; a misaligned or out-of-range launch returns without writing, so the host
/// must reject it first). Use the unchanged attention_split_reduce_bf16 afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_mma(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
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
                k_scale,
                v_scale,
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

/// Device-position form of attention_split_fine_fp8_mma.
///
/// # Safety
/// Same contract as attention_split_fine_fp8_mma with `past` read from `position`
/// (one initialized aligned device u32 updated earlier on the same stream), and the
/// argument order of attention_split_fine_fp8_position. Slots must cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_mma_position(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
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
                k_scale,
                v_scale,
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

/// Hardware-decode twin of `attention_split_fine_fp8_mma` (`MESH_SPECIALIZE_KV_FP8_HW_DECODE`):
/// code pairs convert with `cvt.rn.f16x2.e4m3x2`; output bits are identical.
///
/// # Safety
/// As `attention_split_fine_fp8_mma`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_mma_hw(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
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
    let input = Inputs {
        q,
        k,
        v,
        k_scale,
        v_scale,
        partial,
        rows: rows as usize,
        past: past as usize,
        capacity: capacity as usize,
        slots: split_slots as usize,
        scale,
    };
    // SAFETY: Caller upholds the software entry's contract.
    unsafe { dispatch::<true>(input, query_heads, kv_heads, width) };
}

/// Hardware-decode twin of `attention_split_fine_fp8_mma_position`.
///
/// # Safety
/// As `attention_split_fine_fp8_mma_position`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_mma_hw_position(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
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
    let input = Inputs {
        q,
        k,
        v,
        k_scale,
        v_scale,
        partial,
        rows: rows as usize,
        past: past as usize,
        capacity: capacity as usize,
        slots: split_slots as usize,
        scale,
    };
    // SAFETY: Caller upholds the software entry's contract.
    unsafe { dispatch::<true>(input, query_heads, kv_heads, width) };
}
