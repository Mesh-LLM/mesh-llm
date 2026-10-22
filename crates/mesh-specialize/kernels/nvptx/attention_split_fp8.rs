//! Unqualified FP8 KV split-sequence D256 attention (24:4 heads), reading E4M3FN K/V
//! codes plus one FP16 scale per (token, kv head) row directly. Same partition,
//! workspace record layout and online-softmax arithmetic as `attention_split.rs`, so
//! `attention_split_reduce_bf16` merges the partials unchanged. Staging dequantizes
//! each code exactly as `kv_fp8_decode_bf16_width256` does (E4M3FN value times FP16
//! scale in FP32, rounded to BF16) and writes BF16 into the static shared tile, so the
//! scores equal stage 1's decode-then-BF16-attention scores bit for bit. No whole-prefix
//! global scratch exists. No new asm: only the shared-tile helpers of
//! `attention_split_math.rs` and the codec helpers of `kv_fp8.rs`. The `_hw` entries
//! (`MESH_SPECIALIZE_KV_FP8_HW_DECODE=on`) decode code pairs with the hardware
//! `cvt.rn.f16x2.e4m3x2` helper of `kv_fp8.rs`; outputs are bit-identical.
use super::{attention_split::MAX_SLOTS, attention_split_math as math, kv_fp8 as codec};

const THREADS: usize = 192;
const TILE: usize = 16;
const WIDTH: usize = 256;
const STRIDE: usize = 258;
const KV_HEADS: usize = 4;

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
unsafe fn stage<const HW: bool>(input: Inputs, base: u32, start: usize, head: usize, thread: usize) {
    let mut word = thread;
    while word < TILE * WIDTH / 2 {
        let position = start + word / (WIDTH / 2);
        let channel = (word % (WIDTH / 2)) * 2;
        let (k, v) = if position < input.past + input.rows {
            let row = position * KV_HEADS + head;
            let offset = row * WIDTH + channel;
            // SAFETY: The row is an initialized token/head row below capacity; `offset` is
            // even, so the aligned 2-code word and the row's FP16 scale lie inside its planes.
            unsafe {
                let ks = codec::f16_to_fp32(input.k_scale.add(row).read());
                let vs = codec::f16_to_fp32(input.v_scale.add(row).read());
                let kc = input.k.add(offset).cast::<u16>().read();
                let vc = input.v.add(offset).cast::<u16>().read();
                (
                    codec::dequant_pair::<HW>(kc, ks),
                    codec::dequant_pair::<HW>(vc, vs),
                )
            }
        } else {
            (0, 0)
        };
        math::store_word(base + word as u32 * 4, k);
        math::store_word(base + 8192 + word as u32 * 4, v);
        word += THREADS;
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
        unsafe { input.partial.add(output).write(value) };
        index += THREADS;
    }
}

struct State<const M: usize> {
    q: [[f32; 8]; M],
    acc: [[f32; 8]; M],
    maximum: [f32; M],
    sum: [f32; M],
}

impl<const M: usize> State<M> {
    #[inline(always)]
    unsafe fn new(input: Inputs, qhead: usize, lane: usize) -> Self {
        let mut state = Self {
            q: [[0.0; 8]; M],
            acc: [[0.0; 8]; M],
            maximum: [f32::NEG_INFINITY; M],
            sum: [0.0; M],
        };
        for row in 0..M {
            for c in 0..8 {
                let index = (row * 24 + qhead) * WIDTH + lane + c * 32;
                // SAFETY: Dispatch specializes exactly the host-validated M, one warp per head.
                state.q[row][c] =
                    unsafe { f32::from_bits((input.q.add(index).read() as u32) << 16) };
            }
        }
        state
    }

    #[inline(always)]
    fn key(&mut self, input: Inputs, position: usize, k: &[f32; 8], v: &[f32; 8]) {
        for row in 0..M {
            // Uniform across the warp. All lanes still reach every CTA barrier.
            if position <= input.past + row {
                let mut dot = 0.0;
                for c in 0..8 {
                    dot += self.q[row][c] * k[c];
                }
                let score = math::warp_sum(dot) * input.scale;
                let next = self.maximum[row].max(score);
                let alpha = if self.sum[row] == 0.0 {
                    0.0
                } else {
                    math::exp(self.maximum[row] - next)
                };
                let weight = math::exp(score - next);
                self.sum[row] = self.sum[row] * alpha + weight;
                self.maximum[row] = next;
                for c in 0..8 {
                    self.acc[row][c] = self.acc[row][c] * alpha + weight * v[c];
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn store(&self, input: Inputs, qhead: usize, split: usize, lane: usize) {
        for row in 0..M {
            let offset = ((row * 24 + qhead) * input.slots + split) * STRIDE;
            // SAFETY: One warp/head owns this workspace row; lane zero owns its metadata.
            unsafe {
                if lane == 0 {
                    input.partial.add(offset).write(self.maximum[row]);
                    input.partial.add(offset + 1).write(self.sum[row]);
                }
                for c in 0..8 {
                    input
                        .partial
                        .add(offset + 2 + lane + c * 32)
                        .write(self.acc[row][c]);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn compute<const M: usize, const HW: bool>(
    input: Inputs,
    (head, split, active): (usize, usize, usize),
    thread: usize,
    base: u32,
) {
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let tiles = (input.past + input.rows).div_ceil(TILE);
    let begin = tiles * split / active;
    let end = tiles * (split + 1) / active;
    // SAFETY: Checked entrypoint shapes and the 192-thread launch fix all Q coordinates.
    let mut state = unsafe { State::<M>::new(input, qhead, lane) };
    for tile in begin..end {
        // SAFETY: All threads stage distinct words; tails zero-fill without reading poison.
        unsafe { stage::<HW>(input, base, tile * TILE, head, thread) };
        math::barrier();
        for key in 0..TILE {
            let mut k = [0.0; 8];
            let mut v = [0.0; 8];
            for c in 0..8 {
                let address = base + ((key * WIDTH + lane + c * 32) * 2) as u32;
                k[c] = math::load_bf16(address);
                v[c] = math::load_bf16(address + 8192);
            }
            state.key(input, tile * TILE + key, &k, &v);
        }
        // No producer may replace a word before all six consumer warps finish.
        math::barrier();
    }
    // SAFETY: This CTA owns exactly (head,split); every query/channel is unique.
    unsafe { state.store(input, qhead, split, lane) };
}

#[inline(always)]
unsafe fn dispatch<const DECODE: bool, const KEYS: usize, const HW: bool>(
    input: Inputs,
    qheads: u32,
    kvheads: u32,
    width: u32,
) {
    if !(1..=8).contains(&input.rows)
        || qheads != 24
        || kvheads != KV_HEADS as u32
        || width != WIDTH as u32
        || input.capacity == 0
        || input.capacity > 262144
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > MAX_SLOTS
        || !(input.scale > 0.0 && input.scale <= f32::MAX)
        || (DECODE && input.rows != 1)
    {
        return;
    }
    let active = (input.past + input.rows).div_ceil(KEYS).min(input.slots);
    if input.slots < active {
        return;
    }
    let (thread, head, split) = math::coordinates();
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= KV_HEADS || split >= input.slots {
        return;
    }
    let base = math::shared_base();
    let place = (head, split, active);
    // SAFETY: Every CTA takes the same specialization or inactive branch uniformly.
    unsafe {
        if split >= active {
            clear_inactive(input, head, split, thread);
            return;
        }
        match (DECODE, input.rows) {
            (true, _) | (_, 1) => compute::<1, HW>(input, place, thread, base),
            (_, 2) => compute::<2, HW>(input, place, thread, base),
            (_, 3) => compute::<3, HW>(input, place, thread, base),
            (_, 4) => compute::<4, HW>(input, place, thread, base),
            (_, 5) => compute::<5, HW>(input, place, thread, base),
            (_, 6) => compute::<6, HW>(input, place, thread, base),
            (_, 7) => compute::<7, HW>(input, place, thread, base),
            (_, 8) => compute::<8, HW>(input, place, thread, base),
            _ => {}
        }
    }
}

/// Plane pointers shared by every entry: K/V codes then K/V scales.
#[derive(Clone, Copy)]
struct Planes {
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
}

#[inline(always)]
unsafe fn entry<const DECODE: bool, const KEYS: usize, const HW: bool>(
    q: *const u16,
    planes: Planes,
    partial: *mut f32,
    dims: [u32; 7],
    scale: f32,
) {
    // dims = rows, query_heads, kv_heads, width, past, capacity, split_slots
    // SAFETY: Callers uphold the entry contract, identical to the BF16 split entries.
    unsafe {
        dispatch::<DECODE, KEYS, HW>(
            Inputs {
                q,
                k: planes.k,
                v: planes.v,
                k_scale: planes.k_scale,
                v_scale: planes.v_scale,
                partial,
                rows: dims[0] as usize,
                past: dims[4] as usize,
                capacity: dims[5] as usize,
                slots: dims[6] as usize,
                scale,
            },
            dims[1],
            dims[2],
            dims[3],
        );
    }
}

/// Write FP32 (maximum, sum, unnormalized accumulator[256]) per split, FP8 KV source.
///
/// # Safety
/// The `attention_split_bf16` contract applies (grid [4,slots,1], block [192,1,1],
/// rows 1..=8, Q heads 24, KV heads 4, width 256, `past + rows <= capacity <= 262144`,
/// positive finite scale, `slots >= min(85, ceil((past+rows)/64))`), except K/V are
/// E4M3FN code planes `[capacity,4,256]` bytes with FP16 scale planes `[capacity,4]`,
/// all initialized through `past + rows` with finite, strictly positive scales and no
/// NaN code (guaranteed by a clean encode status). No KV writes occur here.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fp8(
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
    let planes = Planes {
        k,
        v,
        k_scale,
        v_scale,
    };
    let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
    // SAFETY: Caller upholds the contract above.
    unsafe { entry::<false, 64, false>(q, planes, partial, dims, scale) };
}

/// Single-row specialization; same contract, rows must equal one.
///
/// # Safety
/// As `attention_split_fp8` with `rows == 1`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_decode_fp8(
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
    let planes = Planes {
        k,
        v,
        k_scale,
        v_scale,
    };
    let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
    // SAFETY: Caller upholds the contract above.
    unsafe { entry::<true, 64, false>(q, planes, partial, dims, scale) };
}

/// One 16-key tile per split (verify rows, `fine` schedule); slots >= min(85, ceil(len/16)).
///
/// # Safety
/// As `attention_split_fp8` with the `fine` slot bound.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8(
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
    let planes = Planes {
        k,
        v,
        k_scale,
        v_scale,
    };
    let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
    // SAFETY: Caller upholds the contract above.
    unsafe { entry::<false, TILE, false>(q, planes, partial, dims, scale) };
}

/// Device-position forms: `position` replaces `past`, ABI order
/// q,k,v,k_scale,v_scale,partial,position,rows,qheads,kvheads,width,capacity,slots,scale.
///
/// # Safety
/// As the by-value entry. `position` is a live aligned device u32 holding `past`,
/// ordered before this launch on the stream; captured grids cover every replay length.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fp8_position(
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
    let planes = Planes {
        k,
        v,
        k_scale,
        v_scale,
    };
    // SAFETY: Position is a live initialized device scalar, stream-ordered before this launch.
    let past = unsafe { position.read_volatile() };
    let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
    // SAFETY: Same data/launch contract as the by-value entry.
    unsafe { entry::<false, 64, false>(q, planes, partial, dims, scale) };
}

/// Single-row device-position form.
///
/// # Safety
/// As `attention_split_fp8_position` with `rows == 1`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_decode_fp8_position(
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
    let planes = Planes {
        k,
        v,
        k_scale,
        v_scale,
    };
    // SAFETY: Position is a live initialized device scalar, stream-ordered before this launch.
    let past = unsafe { position.read_volatile() };
    let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
    // SAFETY: Same data/launch contract as the by-value entry.
    unsafe { entry::<true, 64, false>(q, planes, partial, dims, scale) };
}

/// Device-position form of `attention_split_fine_fp8`.
///
/// # Safety
/// As `attention_split_fp8_position` with the `fine` slot bound for every replayed past.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_fine_fp8_position(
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
    let planes = Planes {
        k,
        v,
        k_scale,
        v_scale,
    };
    // SAFETY: Position is a live initialized device scalar, stream-ordered before this launch.
    let past = unsafe { position.read_volatile() };
    let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
    // SAFETY: Same data/launch contract as the by-value entry.
    unsafe { entry::<false, TILE, false>(q, planes, partial, dims, scale) };
}

/// Generate hardware-decode (`_hw`) twins: same ABI, contract, grid and block as the
/// named software entry; only the E4M3FN pair conversion differs (bit-identical output).
macro_rules! hw_entries {
    ($($name:ident = <$decode:literal, $keys:tt>;)*) => {$(
        /// Hardware-decode twin; see the module docs.
        ///
        /// # Safety
        /// As the software entry of the same name without `_hw`.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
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
            let planes = Planes { k, v, k_scale, v_scale };
            let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
            // SAFETY: Caller upholds the software entry's contract.
            unsafe { entry::<$decode, { $keys }, true>(q, planes, partial, dims, scale) };
        }
    )*};
}

/// Device-position `_hw` twins (ABI of `attention_split_fp8_position`).
macro_rules! hw_position_entries {
    ($($name:ident = <$decode:literal, $keys:tt>;)*) => {$(
        /// Hardware-decode device-position twin; see the module docs.
        ///
        /// # Safety
        /// As the software entry of the same name without `_hw`.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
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
            let planes = Planes { k, v, k_scale, v_scale };
            // SAFETY: Position is a live initialized device scalar, stream-ordered first.
            let past = unsafe { position.read_volatile() };
            let dims = [rows, query_heads, kv_heads, width, past, capacity, split_slots];
            // SAFETY: Same data/launch contract as the by-value entry.
            unsafe { entry::<$decode, { $keys }, true>(q, planes, partial, dims, scale) };
        }
    )*};
}

hw_entries! {
    attention_split_fp8_hw = <false, 64>;
    attention_split_decode_fp8_hw = <true, 64>;
    attention_split_fine_fp8_hw = <false, TILE>;
}

hw_position_entries! {
    attention_split_fp8_hw_position = <false, 64>;
    attention_split_decode_fp8_hw_position = <true, 64>;
    attention_split_fine_fp8_hw_position = <false, TILE>;
}
