//! Hadamard query FP8 QK and FP16 PV grouped attention partials.
use super::{
    attention_prompt_ops as ops, attention_prompt_pipelined::unroll, attention_split::MAX_SLOTS,
    attention_split_math as math, fp8_a8_prefill::instructions::mma_mxf8, kv_fp8 as codec,
    kv_fp8_hadamard as rotation,
};
use core::arch::{asm, global_asm};

const THREADS: usize = 128;
const KEYS: usize = 32;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const GROUP: usize = 6;
const MAX_ROWS: usize = 5;
/// Bytes of one unpadded 256-element BF16 row.
const ROW_BYTES: u32 = 512;

const Q_SCALE: u32 = 8192;
const TEMP: u32 = 8320;
const V_OFFSET: u32 = 9344;
const K_CODES: u32 = 25728;
const V_CODES: u32 = 33920;
const K_SCALES: u32 = 42112;
const V_SCALES: u32 = 42240;
const PROBABILITIES: u32 = 42368;
const ALPHA: u32 = 46464;
const PRODUCERS: usize = 64;
// One definition for both entries, never repeated by an inlined accessor.
global_asm!(".shared .align 16 .b8 kv_fp8_grouped_tiles[46592];");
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
    // SAFETY: Address of the module-scope CTA allocation declared above.
    unsafe {
        asm!("mov.u32 {base}, kv_fp8_grouped_tiles;", base=out(reg32)base, options(nostack));
    }
    base
}

/// Byte address of the 16-byte chunk `chunk` of tile row `row` (XOR-swizzled).
#[inline(always)]
fn swizzled(tile: u32, row: u32, chunk: u32) -> u32 {
    tile + row * ROW_BYTES + ((chunk ^ (row & 7)) << 4)
}

/// FP8 code address with the same 16-byte XOR swizzle as the copy destination.
#[inline(always)]
fn code_address(tile: u32, row: usize, channel: usize) -> u32 {
    tile + (row * WIDTH + (((channel / 16) ^ (row & 7)) * 16) + channel % 16) as u32
}

/// Stage codes asynchronously; scale loads are gathered once per key into FP32 shared words.
/// # Safety
/// The previous code consumers have reached a CTA barrier; live cache rows are initialized.
#[inline(always)]
unsafe fn issue_tile(
    input: Inputs,
    base: u32,
    start: usize,
    total: usize,
    head: usize,
    thread: usize,
) {
    if thread < KEYS {
        let key = start + thread;
        let (ks, vs) = if key < total {
            // SAFETY: Only live rows are addressed; each scale is an aligned FP16 element.
            unsafe {
                (
                    codec::f16_to_fp32(input.k_scale.add(key * 4 + head).read()),
                    codec::f16_to_fp32(input.v_scale.add(key * 4 + head).read()),
                )
            }
        } else {
            (0.0, 0.0)
        };
        rotation::store(base + K_SCALES + thread as u32 * 4, ks.to_bits());
        rotation::store(base + V_SCALES + thread as u32 * 4, vs.to_bits());
    }
    for chunk in (thread..KEYS * WIDTH / 16).step_by(THREADS) {
        let row = chunk / (WIDTH / 16);
        let channel = chunk % (WIDTH / 16) * 16;
        let kd = code_address(base + K_CODES, row, channel);
        let vd = code_address(base + V_CODES, row, channel);
        if start + row < total {
            let offset = ((start + row) * 4 + head) * WIDTH + channel;
            // SAFETY: Live rows only, aligned 16-byte chunks in disjoint 8 KiB shared tiles.
            unsafe {
                ops::copy_16(kd, input.k.add(offset).cast());
                ops::copy_16(vd, input.v.add(offset).cast());
            }
        } else {
            ops::store_zero_16(kd);
            ops::store_zero_16(vd);
        }
    }
    ops::commit();
}

/// Loader warps decode the published V codes while producer warps compute QK.
#[inline(always)]
fn stage_values(base: u32, loader: usize) {
    let mut word = loader;
    while word < KEYS * WIDTH / 2 {
        let row = word / (WIDTH / 2);
        let channel = (word % (WIDTH / 2)) * 2;
        let scale = f32::from_bits(rotation::load(base + V_SCALES + row as u32 * 4));
        let codes = rotation::load(code_address(base + V_CODES, row, channel & !3));
        let packed = rotation::dequant_pair((codes >> ((channel & 2) * 8)) as u16, scale);
        let address =
            swizzled(base + V_OFFSET, row as u32, (channel / 8) as u32) + (channel % 8) as u32 * 2;
        math::store_word(address, packed);
        word += THREADS - PRODUCERS;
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

/// Prepare all packed rows into FP8 codes; each transform is CTA-uniform.
#[inline(always)]
unsafe fn prepare_queries(input: Inputs, head: usize, thread: usize, base: u32) {
    for m in 0..input.rows * GROUP {
        let row = ((m / GROUP) * 24 + head * GROUP + m % GROUP) * WIDTH;
        let mut values = [0.0_f32; 2];
        for i in 0..2 {
            let channel = thread + i * THREADS;
            // SAFETY: Valid query row, two disjoint channels per thread.
            values[i] =
                unsafe { f32::from_bits(u32::from(input.q.add(row + channel).read()) << 16) };
        }
        rotation::transform(&mut values, thread, base + TEMP);
        let maximum = rotation::maximum(values, thread, base + TEMP);
        let scale = if maximum == 0.0 {
            1.0
        } else {
            math::divide(maximum, 448.0)
        };
        if thread == 0 {
            rotation::store(base + Q_SCALE + m as u32 * 4, scale.to_bits());
        }
        for i in 0..2 {
            let channel = thread + i * THREADS;
            let code = rotation::quantize(math::divide(values[i], scale));
            rotation::store_byte(base + (m * WIDTH + channel) as u32, code);
        }
        ops::barrier();
    }
}

/// FP8 row.col fragment: four adjacent codes per lane, two row halves and K halves.
#[inline(always)]
fn qword(base: u32, m: usize, k: usize, rows: usize) -> u32 {
    if m < rows * GROUP {
        rotation::load(base + (m * WIDTH + k) as u32)
    } else {
        0
    }
}

#[inline(always)]
fn scores(input: Inputs, base: u32, start: usize, total: usize, g: Geometry) -> [[f32; 4]; 4] {
    let mut s = [[0.0_f32; 4]; 4];
    for ks in 0..8 {
        let k = ks * 32 + g.tid4 as usize * 4;
        let a = [
            qword(base, g.packed_row(0), k, input.rows),
            qword(base, g.packed_row(1), k, input.rows),
            qword(base, g.packed_row(0), k + 16, input.rows),
            qword(base, g.packed_row(1), k + 16, input.rows),
        ];
        for nt in 0..4 {
            let row = nt * 8 + g.gid as usize;
            let b = [
                rotation::load(code_address(base + K_CODES, row, k)),
                rotation::load(code_address(base + K_CODES, row, k + 16)),
            ];
            s[nt] = mma_mxf8(a, b, s[nt]);
        }
    }
    for nt in 0..4 {
        for c in 0..4 {
            let m = g.packed_row((c >> 1) as u32);
            let key = start + nt * 8 + 2 * g.tid4 as usize + (c & 1);
            if m < input.rows * GROUP && key < total {
                let qs = f32::from_bits(rotation::load(base + Q_SCALE + m as u32 * 4));
                let scale =
                    f32::from_bits(rotation::load(base + K_SCALES + (key - start) as u32 * 4));
                s[nt][c] *= qs * scale;
            }
        }
    }
    s
}

/// Split `a`, `b` into two BF16 pairs with `hi + lo ~= value` to about 16 mantissa bits.
#[inline(always)]
fn split_pair(a: f32, b: f32) -> (u32, u32) {
    let hi = ops::pack_f16x2(a, b);
    let lo = ops::pack_f16x2(
        a - codec::f16_to_fp32(hi as u16),
        b - codec::f16_to_fp32((hi >> 16) as u16),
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
    ) -> (PFragments, PFragments, [f32; 2]) {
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
        (hi, lo, alpha)
    }

    /// Producer lanes publish both probability parts without changing their rounding.
    #[inline(always)]
    fn publish(base: u32, g: Geometry, parts: (PFragments, PFragments, [f32; 2])) {
        let address = base + PROBABILITIES + (g.mtile * 32 + g.lane) * 4;
        unroll!(K in [0, 1] {
            unroll!(I in [0, 1, 2, 3] {
                rotation::store(address + (K * 4 + I) as u32 * 256, parts.0[K][I]);
                rotation::store(address + 2048 + (K * 4 + I) as u32 * 256, parts.1[K][I]);
            });
        });
        if g.tid4 == 0 {
            rotation::store(
                base + ALPHA + g.packed_row(0) as u32 * 4,
                parts.2[0].to_bits(),
            );
            rotation::store(
                base + ALPHA + g.packed_row(1) as u32 * 4,
                parts.2[1].to_bits(),
            );
        }
    }

    /// Every warp consumes its row tile's published probabilities and rescaling factors.
    #[inline(always)]
    fn consume(&mut self, base: u32, g: Geometry) {
        let address = base + PROBABILITIES + (g.mtile * 32 + g.lane) * 4;
        let mut hi = [[0; 4]; 2];
        let mut lo = [[0; 4]; 2];
        unroll!(K in [0, 1] {
            unroll!(I in [0, 1, 2, 3] {
                hi[K][I] = rotation::load(address + (K * 4 + I) as u32 * 256);
                lo[K][I] = rotation::load(address + 2048 + (K * 4 + I) as u32 * 256);
            });
        });
        let alpha = [0, 1]
            .map(|r| f32::from_bits(rotation::load(base + ALPHA + g.packed_row(r) as u32 * 4)));
        unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            self.acc[N][0] *= alpha[0];
            self.acc[N][1] *= alpha[0];
            self.acc[N][2] *= alpha[1];
            self.acc[N][3] *= alpha[1];
        });
        self.accumulate(base + V_OFFSET, g, &hi, &lo);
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
                ops::mma_f16(&mut self.acc[PAIR * 2], hi[KSTEP], b[0], b[1]);
                ops::mma_f16(&mut self.acc[PAIR * 2], lo[KSTEP], b[0], b[1]);
                ops::mma_f16(&mut self.acc[PAIR * 2 + 1], hi[KSTEP], b[2], b[3]);
                ops::mma_f16(&mut self.acc[PAIR * 2 + 1], lo[KSTEP], b[2], b[3]);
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
unsafe fn compute(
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
    // SAFETY: Uniform CTA transform and disjoint query scratch.
    unsafe {
        prepare_queries(input, head, thread, base);
        issue_tile(input, base, begin, total, head, thread);
    }
    ops::wait_all();
    ops::barrier();
    for start in (begin..end).step_by(KEYS) {
        if thread < PRODUCERS {
            let s = scores(input, base, start, total, g);
            let parts = state.update(bound, input.scale, start, g, &s);
            State::publish(base, g, parts);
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

#[inline(always)]
unsafe fn dispatch(input: Inputs, qheads: u32, kvheads: u32, width: u32) {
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
    let key_shift = if input.rows == 1 { 7 } else { 8 };
    let active = (input.past + input.rows)
        .div_ceil(1 << key_shift)
        .min(85)
        .min(input.slots);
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
        compute(input, head, split, thread, active, base);
    }
}

/// Grouped tensor-core verify partial: FP32 (maximum, sum, unnormalized accumulator[256])
/// per split, same record layout as `attention_split_fine_bf16_v2`.
///
/// # Safety
/// Grid [4,slots,1], block [128,1,1], dynamic shared 0. Q is BF16 [rows,24,256],
/// rows 1..=5. K codes are Hadamard-rotated, V codes unrotated, both [capacity,4,256]
/// with FP16 scales [capacity,4]. Partial covers rows*24*slots*258 FP32 values.
/// Inputs are finite, aligned and disjoint from partial; past+rows<=capacity<=262144.
/// Inactive slots write neutral records. Apply attention_split_reduce_bf16 afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_kernel(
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
        dispatch(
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

/// Device-position form of fp8_kv_grouped_mma_kernel.
///
/// # Safety
/// Same contract as fp8_kv_grouped_mma_kernel with `past` read from `position`
/// (one initialized aligned device u32 updated earlier on the same stream), and the
/// argument order of attention_split_fine_fp8_position. Slots must cover every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_grouped_mma_kernel_position(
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
        dispatch(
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
