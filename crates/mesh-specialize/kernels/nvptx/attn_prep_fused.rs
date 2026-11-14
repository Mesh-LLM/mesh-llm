//! Fewer, wider prefill attention-preparation launches (`MESH_SPECIALIZE_ATTN_PREP_FUSED`).
//!
//! Three entries replace the per-layer Q prepare, K prepare, K/V append, K and V
//! FP8 encode and the diagnostic-writing gate. Every production output keeps the
//! control's arithmetic and rounding points; only diagnostic planes that no
//! stream-forward consumer reads are dropped.
use super::prefill_small_ops::{
    add, bf16, coordinates, div, load_pairs, mul, rounded, rsqrt, square_sum, unroll,
};
use super::{attention_split_math as math, kv_fp8 as codec};
use core::arch::asm;

/// One Q or K head in the control's layout, normalized once per lane group.
#[derive(Clone, Copy)]
struct Head {
    input: *const u16,
    weight: *const u16,
    cos: *const u16,
    sin: *const u16,
    start: usize,
    row: usize,
    rotary: usize,
    inverse: f32,
}

impl Head {
    /// # Safety
    /// `column < width` of this head; `weight` covers the head width.
    #[inline(always)]
    unsafe fn normalized(&self, column: usize) -> f32 {
        // SAFETY: Caller selects one channel of a live head and its shared weight.
        unsafe {
            mul(
                mul(bf16(*self.input.add(self.start + column)), self.inverse),
                add(1.0, bf16(*self.weight.add(column))),
            )
        }
    }

    /// Normalize, round to BF16 and apply the control's half-split RoPE to one channel.
    /// # Safety
    /// `column < width`; `rotary` is even and at most `width`; trig rows cover `rotary / 2`.
    #[inline(always)]
    unsafe fn column(&self, column: usize) -> u16 {
        // SAFETY: The caller bounds the channel inside this head.
        let bits = rounded(unsafe { self.normalized(column) });
        if column >= self.rotary {
            return bits;
        }
        let half = self.rotary / 2;
        let partner = if column < half {
            column + half
        } else {
            column - half
        };
        // SAFETY: Partner and trig indices lie within this head and row.
        let (partner, c, s) = unsafe {
            (
                rounded(self.normalized(partner)),
                *self.cos.add(self.row * half + column % half),
                *self.sin.add(self.row * half + column % half),
            )
        };
        let a = bf16(rounded(mul(bf16(bits), bf16(c))));
        let b = bf16(rounded(mul(bf16(partner), bf16(s))));
        rounded(if column < half { a - b } else { add(a, b) })
    }
}

/// Q and K normalization plus RoPE for eight heads per CTA, copying the Q gate half.
/// # Safety
/// Launch `ceil(rows * (q_heads + kv_heads) / 8)` CTAs of 256 threads. `q_in` is
/// `[rows, 2 * q_heads * width]` (Q heads then gate), `k_in` `[rows, kv_heads * width]`,
/// weights `[width]`, trig `[rows, rotary_dim / 2]`; `q_out`/`gate` are
/// `[rows, q_heads * width]`, `k_out` `[rows, kv_heads * width]`, all BF16, 4-byte aligned
/// and disjoint. `width` is 128 or 256; `rotary_dim` is even and at most `width`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prep_qk_fused(
    q_in: *const u16,
    k_in: *const u16,
    q_weight: *const u16,
    k_weight: *const u16,
    cos: *const u16,
    sin: *const u16,
    q_out: *mut u16,
    k_out: *mut u16,
    gate: *mut u16,
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    width: u32,
    rotary_dim: u32,
    epsilon: f32,
) {
    let (block, thread) = coordinates();
    let unit = block * 8 + thread / 32;
    let total = q_heads + kv_heads;
    if unit >= rows * total {
        return;
    }
    let lane = thread & 31;
    let (row, slot) = (unit / total, unit % total);
    let is_q = slot < q_heads;
    let (input, weight, output, heads, head) = if is_q {
        (q_in, q_weight, q_out, q_heads, slot)
    } else {
        (k_in, k_weight, k_out, kv_heads, slot - q_heads)
    };
    let start = (row * heads * width * (1 + u32::from(is_q)) + head * width) as usize;
    let out_base = ((row * heads + head) * width) as usize;
    // SAFETY: This live warp owns one aligned head.
    let values = unsafe { load_pairs(input, start, lane, width) };
    let inverse = rsqrt(add(div(square_sum(&values, width), width as f32), epsilon));
    let head_state = Head {
        input,
        weight,
        cos,
        sin,
        start,
        row: row as usize,
        rotary: rotary_dim as usize,
        inverse,
    };
    let mut pair = 0;
    while pair < width / 64 {
        let col = (lane * 2 + pair * 64) as usize;
        // SAFETY: Each lane owns two adjacent channels of this head per iteration.
        unsafe {
            let packed = u32::from(head_state.column(col)) | (u32::from(head_state.column(col + 1)) << 16);
            output.add(out_base + col).cast::<u32>().write(packed);
            if is_q {
                let source = input.add(start + (heads * width) as usize + col);
                gate.add(out_base + col).cast::<u32>().write(*source.cast::<u32>());
            }
        }
        pair += 1;
    }
}

/// Encode K and V rows straight from the compact prepared inputs, one row per CTA.
/// The BF16 scratch append is skipped: the control only read it as encode input, and
/// the prefix decode that follows rewrites every scratch row it would have held.
/// `keys == 0` encodes only V (the rotated K is encoded by the Hadamard entry).
/// # Safety
/// Launch `(1 + keys) * count` CTAs of 256 threads. `k`/`v` hold `count * 256` BF16 values;
/// code, scale and status bases are pre-offset to the first cache row and cover
/// `count` rows. All allocations are aligned, disjoint and live through completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prep_kv_encode(
    k: *const u16,
    v: *const u16,
    codes_k: *mut u8,
    codes_v: *mut u8,
    scales_k: *mut u16,
    scales_v: *mut u16,
    status_k: *mut u32,
    status_v: *mut u32,
    count: u32,
    keys: u32,
) {
    let (thread, cta, _) = math::coordinates();
    if cta >= (1 + keys) * count {
        return;
    }
    let key = keys == 1 && cta < count;
    let row = if keys == 1 && !key { cta - count } else { cta };
    let (input, codes, scales, status) = if key {
        (k, codes_k, scales_k, status_k)
    } else {
        (v, codes_v, scales_v, status_v)
    };
    // SAFETY: Every thread of this 256-thread CTA calls the control codec uniformly.
    unsafe { codec::encode_row(input, codes, scales, status, thread, row) };
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let arg = if x >= 0.0 {
        f32::from_bits(x.to_bits() ^ 0x8000_0000)
    } else {
        x
    };
    let exponent = mul(arg, core::f32::consts::LOG2_E);
    let exp: f32;
    // SAFETY: Same register exponential as attention_gate_bf16.
    unsafe {
        asm!("ex2.approx.f32 {o}, {x};", o = out(reg32) exp, x = in(reg32) exponent, options(nomem, nostack))
    };
    let denominator = add(1.0, exp);
    if x >= 0.0 {
        div(1.0, denominator)
    } else {
        div(exp, denominator)
    }
}

/// Gate sigmoid, BF16 rounding of the sigmoid, product with attention, BF16 output.
/// Eight contiguous channels per thread; the sigmoid/product diagnostics are not written.
/// # Safety
/// Launch `ceil(count / 2048)` CTAs of 256 threads with `count % 8 == 0`. All three
/// BF16 buffers hold `count` values, 16-byte aligned and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_gate_fused(
    attention: *const u16,
    gate: *const u16,
    output: *mut u16,
    count: u32,
) {
    let (block, thread) = coordinates();
    let start = (block * 256 + thread) * 8;
    if start >= count {
        return;
    }
    // SAFETY: The live pack is aligned and completely inside both inputs.
    let (a, g) = unsafe {
        (
            load8(attention.add(start as usize)),
            load8(gate.add(start as usize)),
        )
    };
    let mut packed = [0_u32; 4];
    unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7] {
        let shift = (i & 1) * 16;
        let x = bf16((a[i / 2] >> shift) as u16);
        let s = sigmoid(bf16((g[i / 2] >> shift) as u16));
        let product = mul(bf16(rounded(s)), x);
        packed[i / 2] |= u32::from(rounded(product)) << shift;
    });
    // SAFETY: The pack is aligned and owned by this thread.
    unsafe { store8(output.add(start as usize), packed) };
}

#[inline(always)]
unsafe fn load8(input: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller supplies a 16-byte-aligned eight-BF16 pack.
    unsafe {
        asm!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];", a=out(reg32) a,b=out(reg32) b,c=out(reg32) c,d=out(reg32) d,p=in(reg64) input,options(nostack))
    };
    [a, b, c, d]
}

#[inline(always)]
unsafe fn store8(output: *mut u16, [a, b, c, d]: [u32; 4]) {
    // SAFETY: Caller supplies a 16-byte-aligned eight-BF16 pack it exclusively owns.
    unsafe {
        asm!("st.global.v4.u32 [{p}], {{{a}, {b}, {c}, {d}}};", p=in(reg64) output, a=in(reg32) a,b=in(reg32) b,c=in(reg32) c,d=in(reg32) d,options(nostack))
    };
}

/// E-3 (`prefill-wave2-20261114`): `attention_prep_qk_fused` normalizing from the vector-loaded
/// pairs already in registers (no per-channel scalar reloads), with the RoPE partner taken from
/// lane `lane ^ 16` (`shfl.sync.bfly 16`) instead of being normalized a second time. With
/// `rotary_dim == 64` the rotary channels are exactly pair 0 (`col = 2 * lane`), and the
/// partner of `col` is `col ^ 32`, held by lane `lane ^ 16` at the same pair slot. Each channel
/// still computes `mul(mul(x, inverse), add(1, w))`, rounds once, and runs the same RoPE
/// product/add/rounding sequence, so every output word equals `attention_prep_qk_fused`.
/// # Safety
/// As `attention_prep_qk_fused`, plus `rotary_dim == 64` (other values return without writing;
/// the host only routes 64) and 4-byte-aligned `q_weight` / `k_weight` (read as BF16 pairs).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prep_qk_fused_v2(
    q_in: *const u16,
    k_in: *const u16,
    q_weight: *const u16,
    k_weight: *const u16,
    cos: *const u16,
    sin: *const u16,
    q_out: *mut u16,
    k_out: *mut u16,
    gate: *mut u16,
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    width: u32,
    rotary_dim: u32,
    epsilon: f32,
) {
    let (block, thread) = coordinates();
    let unit = block * 8 + thread / 32;
    let total = q_heads + kv_heads;
    // Warp-uniform: every lane of a live warp reaches the shuffles below.
    if unit >= rows * total || rotary_dim != 64 {
        return;
    }
    let lane = thread & 31;
    let (row, slot) = (unit / total, unit % total);
    let is_q = slot < q_heads;
    let (input, weight, output, heads, head) = if is_q {
        (q_in, q_weight, q_out, q_heads, slot)
    } else {
        (k_in, k_weight, k_out, kv_heads, slot - q_heads)
    };
    let start = (row * heads * width * (1 + u32::from(is_q)) + head * width) as usize;
    let out_base = ((row * heads + head) * width) as usize;
    // SAFETY: This live warp owns one aligned head; the weight vector has the same layout.
    let (values, weights) = unsafe { (load_pairs(input, start, lane, width), load_pairs(weight, 0, lane, width)) };
    let inverse = rsqrt(add(div(square_sum(&values, width), width as f32), epsilon));
    let normal = |pair: u32, weights: u32, hi: bool| -> u16 {
        let shift = if hi { 16 } else { 0 };
        rounded(mul(mul(bf16((pair >> shift) as u16), inverse), add(1.0, bf16((weights >> shift) as u16))))
    };
    unroll!(i in [0, 1, 2, 3] {
        if (i as u32) < width / 64 {
            let col = (lane * 2 + i as u32 * 64) as usize;
            let mut low = normal(values[i], weights[i], false);
            let mut high = normal(values[i], weights[i], true);
            if i == 0 {
                // Every lane exchanges, so the shuffle is converged; only pair 0 is rotary.
                let partner = shuffle_bits(u32::from(low) | (u32::from(high) << 16), 16);
                let first = col < 32;
                // SAFETY: Trig rows cover 32 entries; `col % 32` and `col % 32 + 1` are in range.
                let ((c0, s0), (c1, s1)) = unsafe {
                    let at = row as usize * 32 + col % 32;
                    ((*cos.add(at), *sin.add(at)), (*cos.add(at + 1), *sin.add(at + 1)))
                };
                low = rope(low, partner as u16, c0, s0, first);
                high = rope(high, (partner >> 16) as u16, c1, s1, first);
            }
            // SAFETY: Each lane owns two adjacent channels of this head per pair slot.
            unsafe {
                output.add(out_base + col).cast::<u32>().write(u32::from(low) | (u32::from(high) << 16));
                if is_q {
                    let source = input.add(start + (heads * width) as usize + col);
                    gate.add(out_base + col).cast::<u32>().write(*source.cast::<u32>());
                }
            }
        }
    });
}

/// `Head::column`'s half-split RoPE on an already rounded channel and its rounded partner.
#[inline(always)]
fn rope(bits: u16, partner: u16, c: u16, s: u16, first: bool) -> u16 {
    let a = bf16(rounded(mul(bf16(bits), bf16(c))));
    let b = bf16(rounded(mul(bf16(partner), bf16(s))));
    rounded(if first { a - b } else { add(a, b) })
}

#[inline(always)]
fn shuffle_bits(value: u32, offset: u32) -> u32 {
    let out: u32;
    // SAFETY: All 32 lanes of a live warp participate with the full mask.
    unsafe {
        asm!("shfl.sync.bfly.b32 {o}, {v}, {s}, 31, -1;", o = out(reg32) out, v = in(reg32) value,
            s = in(reg32) offset, options(nomem, nostack))
    };
    out
}
