// Verify (rows 2..=5) schedule of KV_FP8_VERIFY_V2. Copy of the F1b verify tile with ONE FP16
// probability plane: P is rounded once to FP16 (as NInfer's grouped_mma.cuh does) instead of the
// hi+lo pair, which halves the PV MMAs, the P fragments and the P shared plane.
use super::*;

const ROW_TILES: usize = 2;
const KEYS: usize = 64;
const CHANNEL_TILES: usize = 8;

const Q_SCALE: u32 = (ROW_TILES * 16 * WIDTH) as u32;
const K_CODES: u32 = Q_SCALE + (ROW_TILES * 16 * 4) as u32;
const V_CODES: u32 = K_CODES + (KEYS * WIDTH) as u32;
const V_OFFSET: u32 = V_CODES + (KEYS * WIDTH) as u32;
const K_SCALES: u32 = V_OFFSET + (KEYS * WIDTH * 2) as u32;
const V_SCALES: u32 = K_SCALES + (KEYS * 4) as u32;
const PROBABILITIES: u32 = V_SCALES + (KEYS * 4) as u32;
const P_PLANE: u32 = (KEYS / 16 * 4 * ROW_TILES * 32 * 4) as u32;
const P_STRIDE: u32 = (ROW_TILES * 32 * 4) as u32;
const ALPHA: u32 = PROBABILITIES + P_PLANE;
const PRODUCERS: usize = ROW_TILES * 32;
const KEY_TILES: usize = KEYS / 8;
const KEY_STEPS: usize = KEYS / 16;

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
                    // Splat FP16 scale: the V convert is one FP16x2 multiply, rounded once.
                    u32::from(input.v_scale.add(key * 4 + head).read()) * 0x0001_0001,
                )
            }
        } else {
            (0.0, 0)
        };
        rotation::store(base + K_SCALES + thread as u32 * 4, ks.to_bits());
        rotation::store(base + V_SCALES + thread as u32 * 4, vs);
    }
    for chunk in (thread..KEYS * WIDTH / 16).step_by(THREADS) {
        let row = chunk / (WIDTH / 16);
        let channel = chunk % (WIDTH / 16) * 16;
        let kd = code_address(base + K_CODES, row, channel);
        let vd = code_address(base + V_CODES, row, channel);
        if start + row < total {
            let offset = ((start + row) * 4 + head) * WIDTH + channel;
            // SAFETY: Live rows only, aligned 16-byte chunks in disjoint key-sized shared tiles.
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

/// Two E4M3FN codes to an FP16 pair times a splat FP16 scale.
#[inline(always)]
fn dequant_half(codes: u16, scale: u32) -> u32 {
    let pair: u32;
    // SAFETY: Register-only conversion and multiply of finite cached codes.
    unsafe {
        asm!("{{ .reg .b32 t; cvt.rn.f16x2.e4m3x2 t, {x}; mul.rn.f16x2 {v}, t, {s}; }}",
        v=out(reg32)pair, x=in(reg16)codes, s=in(reg32)scale, options(nomem, nostack));
    }
    pair
}

/// Loader warps decode the published V codes while producer warps compute QK.
#[inline(always)]
fn stage_values(base: u32, loader: usize) {
    let mut word = loader;
    while word < KEYS * WIDTH / 2 {
        let row = word / (WIDTH / 2);
        let channel = (word % (WIDTH / 2)) * 2;
        let scale = rotation::load(base + V_SCALES + row as u32 * 4);
        let codes = rotation::load(code_address(base + V_CODES, row, channel & !3));
        let packed = dequant_half((codes >> ((channel & 2) * 8)) as u16, scale);
        let address =
            swizzled(base + V_OFFSET, row as u32, (channel / 8) as u32) + (channel % 8) as u32 * 2;
        math::store_word(address, packed);
        word += THREADS - PRODUCERS;
    }
}

/// NInfer's eight-channel loader granularity, retaining the existing FP16x2 arithmetic.
#[inline(always)]
fn stage_values_vector(base: u32, loader: usize) {
    let mut chunk = loader;
    while chunk < KEYS * WIDTH / 8 {
        let row = chunk / (WIDTH / 8);
        let channel = (chunk % (WIDTH / 8)) * 8;
        let scale = rotation::load(base + V_SCALES + row as u32 * 4);
        let source = code_address(base + V_CODES, row, channel);
        let (lo, hi): (u32, u32);
        // SAFETY: Eight-byte aligned span of the published, padded V-code tile.
        unsafe {
            asm!("ld.shared.v2.b32 {{{lo}, {hi}}}, [{src}];",
                lo=out(reg32)lo, hi=out(reg32)hi, src=in(reg32)source, options(nostack));
        }
        let a = dequant_half(lo as u16, scale);
        let b = dequant_half((lo >> 16) as u16, scale);
        let c = dequant_half(hi as u16, scale);
        let d = dequant_half((hi >> 16) as u16, scale);
        let destination = swizzled(base + V_OFFSET, row as u32, (channel / 8) as u32);
        // SAFETY: Each loader owns a distinct aligned sixteen-byte destination.
        // The existing CTA barrier publishes all chunks before PV reads them.
        unsafe {
            asm!("st.shared.v4.b32 [{dst}], {{{a}, {b}, {c}, {d}}};",
                dst=in(reg32)destination, a=in(reg32)a, b=in(reg32)b,
                c=in(reg32)c, d=in(reg32)d, options(nostack));
        }
        chunk += THREADS - PRODUCERS;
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
    slice: u32,
}

impl Geometry {
    #[inline(always)]
    fn new(thread: usize) -> Self {
        let (warp, lane) = ((thread / 32) as u32, (thread % 32) as u32);
        Self {
            lane,
            gid: lane >> 2,
            tid4: lane & 3,
            mtile: warp % ROW_TILES as u32,
            slice: warp / ROW_TILES as u32,
        }
    }

    /// Packed row `m = row * 6 + head_in_group` of fragment row `0` or `1` (`gid`, `gid+8`).
    #[inline(always)]
    fn packed_row(self, which: u32) -> usize {
        (self.mtile * 16 + self.gid + which * 8) as usize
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

/// `value` through a register move LLVM cannot see through. The QK k-loop bounded by it stays
/// rolled; fully unrolled, the 8x8 MMA chain's hoisted fragment loads and addresses spilled
/// (292 B at `.maxnreg 232`). Same MMA order per accumulator, so the scores are unchanged.
#[inline(always)]
fn opaque(value: usize) -> usize {
    let out: u32;
    // SAFETY: Register-only move.
    unsafe {
        asm!("mov.u32 {o}, {i};", o=out(reg32)out, i=in(reg32)value as u32, options(pure, nomem, nostack));
    }
    out as usize
}

#[inline(always)]
fn scores<const HOIST: bool>(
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
    if !HOIST {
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
        return s;
    }
    let query_scales = [0, 1].map(|r| {
        let m = g.packed_row(r);
        (m < input.rows * GROUP)
            .then(|| f32::from_bits(rotation::load(base + Q_SCALE + m as u32 * 4)))
    });
    unroll!(nt in [0,1,2,3,4,5,6,7] { if nt < KEY_TILES {
        unroll!(k in [0,1] {
            let offset = nt * 8 + 2 * g.tid4 as usize + k;
            if start + offset < total {
                let scale = f32::from_bits(rotation::load(base + K_SCALES + offset as u32 * 4));
                unroll!(r in [0,1] {
                    if let Some(qs) = query_scales[r] {
                        s[nt][2 * r + k] *= qs * scale;
                    }
                });
            }
        });
    } });
    s
}

struct State {
    /// C fragments of this warp's disjoint channel n-tiles.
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
        score: &mut [[f32; 4]; KEY_TILES],
        base: u32,
    ) {
        unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] { if NT < KEY_TILES {
            unroll!(C in [0, 1, 2, 3] {
                let key = start + NT * 8 + 2 * g.tid4 as usize + (C & 1);
                if key < bound[C >> 1] {
                    score[NT][C] *= scale;
                } else {
                    score[NT][C] = f32::NEG_INFINITY;
                }
            });
        } });
        let mut alpha = [1.0_f32; 2];
        unroll!(R in [0, 1] {
            let mut local = f32::NEG_INFINITY;
            unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] { if NT < KEY_TILES {
                local = ops::max(local, ops::max(score[NT][R * 2], score[NT][R * 2 + 1]));
            } });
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
                unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] { if NT < KEY_TILES {
                    score[NT][R * 2] = ops::exp2((score[NT][R * 2] - next) * LOG2_E);
                    score[NT][R * 2 + 1] = ops::exp2((score[NT][R * 2 + 1] - next) * LOG2_E);
                    total += score[NT][R * 2] + score[NT][R * 2 + 1];
                } });
                self.sum[R] = self.sum[R] * alpha[R] + total;
                self.maximum[R] = next;
            } else {
                unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] { if NT < KEY_TILES {
                    score[NT][R * 2] = 0.0;
                    score[NT][R * 2 + 1] = 0.0;
                } });
            }
        });
        let address = base + PROBABILITIES + (g.mtile * 32 + g.lane) * 4;
        unroll!(KSTEP in [0, 1, 2, 3] { if KSTEP < KEY_STEPS {
            // C fragments of adjacent n-tiles form one 16-key A fragment.
            let parts = [
                ops::pack_f16x2(score[KSTEP * 2][0], score[KSTEP * 2][1]),
                ops::pack_f16x2(score[KSTEP * 2][2], score[KSTEP * 2][3]),
                ops::pack_f16x2(score[KSTEP * 2 + 1][0], score[KSTEP * 2 + 1][1]),
                ops::pack_f16x2(score[KSTEP * 2 + 1][2], score[KSTEP * 2 + 1][3]),
            ];
            unroll!(I in [0, 1, 2, 3] {
                rotation::store(address + (KSTEP * 4 + I) as u32 * P_STRIDE, parts[I]);
            });
        } });
        if g.tid4 == 0 {
            rotation::store(
                base + ALPHA + g.packed_row(0) as u32 * 4,
                alpha[0].to_bits(),
            );
            rotation::store(
                base + ALPHA + g.packed_row(1) as u32 * 4,
                alpha[1].to_bits(),
            );
        }
    }

    /// Every warp consumes its row tile's published probabilities and rescaling factors.
    #[inline(always)]
    fn consume(&mut self, base: u32, g: Geometry) {
        let alpha = [0, 1]
            .map(|r| f32::from_bits(rotation::load(base + ALPHA + g.packed_row(r) as u32 * 4)));
        unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7] { if N < CHANNEL_TILES {
            self.acc[N][0] *= alpha[0];
            self.acc[N][1] *= alpha[0];
            self.acc[N][2] *= alpha[1];
            self.acc[N][3] *= alpha[1];
        } });
        self.accumulate(base, g);
    }

    /// O += P V over this key tile for the warp's M-tile and channel slice.
    #[inline(always)]
    fn accumulate(&mut self, base: u32, g: Geometry) {
        let vbuf = base + V_OFFSET;
        let address = base + PROBABILITIES + (g.mtile * 32 + g.lane) * 4;
        let (matrix, row) = (g.lane >> 3, g.lane & 7);
        unroll!(KSTEP in [0, 1, 2, 3] { if KSTEP < KEY_STEPS {
            let p = [0, 1, 2, 3].map(|i| rotation::load(address + (KSTEP * 4 + i) as u32 * P_STRIDE));
            // Matrices: (keys 16s..+8, chunk n), (keys +8, chunk n), (.., chunk n+1), (.., n+1).
            let key = KSTEP as u32 * 16 + (matrix & 1) * 8 + row;
            unroll!(PAIR in [0, 1, 2, 3] { if PAIR < CHANNEL_TILES / 2 {
                let chunk = g.slice * CHANNEL_TILES as u32 + PAIR as u32 * 2 + (matrix >> 1);
                let b = ops::load_matrix_x4_trans(swizzled(vbuf, key, chunk));
                ops::mma_f16(&mut self.acc[PAIR * 2], p, b[0], b[1]);
                ops::mma_f16(&mut self.acc[PAIR * 2 + 1], p, b[2], b[3]);
            } });
        } });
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
                // SAFETY: Valid rows only; the channel-slice-zero warp owns the metadata and
                // each warp owns its disjoint 32 or 64 channels.
                unsafe {
                    if g.slice == 0 && g.tid4 == 0 {
                        input.partial.add(offset).write(self.maximum[R]);
                        input.partial.add(offset + 1).write(sum);
                    }
                    unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7] { if N < CHANNEL_TILES {
                        let channel = (g.slice as usize * CHANNEL_TILES + N) * 8 + 2 * g.tid4 as usize;
                        input.partial.add(offset + 2 + channel).write(self.acc[N][R * 2]);
                        input.partial.add(offset + 3 + channel).write(self.acc[N][R * 2 + 1]);
                    } });
                }
            }
        });
    }
}

#[inline(always)]
pub(super) unsafe fn compute<const VECTOR: bool, const HOIST: bool>(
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
    // SAFETY: Disjoint shared planes; the first tile's cp.async copies overlap the barrier-free
    // query transform and are published by the wait and barrier below.
    unsafe {
        issue_tile(input, base, begin, total, head, thread);
        query::prepare(input, head, thread, [base, base + Q_SCALE]);
    }
    ops::wait_all();
    ops::barrier();
    for start in (begin..end).step_by(KEYS) {
        if thread < PRODUCERS {
            let mut s = scores::<HOIST>(input, base, start, total, g);
            state.update(bound, input.scale, start, g, &mut s, base);
        } else if VECTOR {
            stage_values_vector(base, thread - PRODUCERS);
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
