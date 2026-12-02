//! Private append-time V conversion. K remains BF16; prompt PV remains FP16.

use super::attention_prompt_ops as ops;

macro_rules! unroll {
    ($index:ident in [$($number:literal),* $(,)?] $body:block) => {{
        $({ const $index: usize = $number; $body })*
    }};
}

mod prompt;
mod prompt_math;
mod tiles;

/// Append BF16 inputs to BF16 K and RNE FP16 V token-major caches.
/// The argument types/order and scalar-thread mapping match `attention_kv_append`.
/// Infinity/NaN conversion follows `pack_f16x2`; finite overflow becomes infinity.
/// This entry does not clamp, flush subnormals, or alter K bits.
///
/// # Safety
/// Launch `[ceil(rows*kv_heads*width/256),1,1]` x `[256,1,1]`, shared bytes 0.
/// Require rows 1..=2048, KV heads 1..=128, width 2..=256, and
/// past+rows <= capacity <= 262144. Sources cover rows*kv_heads*width BF16
/// elements; destinations each cover capacity*kv_heads*width u16 elements.
/// All pointers are aligned, device-resident and live through completion.
/// Destinations are mutually disjoint and disjoint from both inputs. Index
/// arithmetic requires the NVPTX64 usize ABI. Subsequent readers must explicitly
/// consume BF16 K / FP16 V, with append ordered before them on the same stream.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_v_fp16(
    k: *const u16,
    v: *const u16,
    cache_k: *mut u16,
    cache_v: *mut u16,
    rows: u32,
    kv_heads: u32,
    width: u32,
    past: u32,
    capacity: u32,
) {
    if rows == 0
        || rows > 2048
        || kv_heads == 0
        || kv_heads > 128
        || width < 2
        || width > 256
        || capacity > 262_144
        || past > capacity
        || rows > capacity - past
    {
        return;
    }
    let (block, _, thread) = ops::coordinates();
    let index = block as usize * 256 + thread as usize;
    let row_width = kv_heads as usize * width as usize;
    if index >= rows as usize * row_width {
        return;
    }
    // SAFETY: The lane index is inside both initialized compact input extents.
    let (key, value) = unsafe { (k.add(index).read(), v.add(index).read()) };
    let decoded = f32::from_bits(u32::from(value) << 16);
    let packed = ops::pack_f16x2(decoded, decoded).to_le_bytes();
    let converted = u16::from_le_bytes([packed[0], packed[1]]);
    let destination = past as usize * row_width + index;
    // SAFETY: Each active lane owns distinct destinations inside the checked append range.
    unsafe {
        cache_k.add(destination).write(key);
        cache_v.add(destination).write(converted);
    }
}

/// `cvt.f32.f16`: the exact FP32 value of one binary16 word.
#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let value: f32;
    // SAFETY: Register-only conversion; every binary16 value is exact in FP32.
    unsafe {
        core::arch::asm!("cvt.f32.f16 {value}, {bits};", value = out(reg32) value,
            bits = in(reg16) bits, options(pure, nomem, nostack));
    }
    value
}

/// Shared body of the guarded append (`MESH_SPECIALIZE_KV_V_FP16=on`). V is stored exactly as
/// `attention_kv_append_v_fp16` stores it (the `cvt.rn.f16x2.f32` the prompt kernel applies
/// per key block). Every element whose FP16 word does not read back (`cvt.f32.f16`) as the
/// same FP32 bits as its BF16 source adds one to `*inexact`: |v| >= 65536 (infinity),
/// BF16 values below 2^-17 with bits FP16 subnormals cannot hold, and NaN. While the counter
/// is zero, FP32 readers of the FP16 cache see exactly today's BF16 values.
///
/// # Safety
/// `attention_kv_append_v_fp16`'s contract, plus `inexact` is one live, aligned device u32.
#[inline(always)]
unsafe fn append_guarded(
    [k, v]: [*const u16; 2],
    [cache_k, cache_v]: [*mut u16; 2],
    [rows, kv_heads, width, past, capacity]: [u32; 5],
    inexact: *mut u32,
) {
    if rows == 0
        || rows > 2048
        || kv_heads == 0
        || kv_heads > 128
        || width < 2
        || width > 256
        || capacity > 262_144
        || past > capacity
        || rows > capacity - past
    {
        return;
    }
    let (block, _, thread) = ops::coordinates();
    let index = block as usize * 256 + thread as usize;
    let row_width = kv_heads as usize * width as usize;
    if index >= rows as usize * row_width {
        return;
    }
    // SAFETY: The lane index is inside both initialized compact input extents.
    let (key, value) = unsafe { (k.add(index).read(), v.add(index).read()) };
    let decoded = f32::from_bits(u32::from(value) << 16);
    let packed = ops::pack_f16x2(decoded, decoded).to_le_bytes();
    let converted = u16::from_le_bytes([packed[0], packed[1]]);
    let destination = past as usize * row_width + index;
    // SAFETY: Each active lane owns distinct destinations inside the checked append range.
    unsafe {
        cache_k.add(destination).write(key);
        cache_v.add(destination).write(converted);
    }
    if f16_to_f32(converted).to_bits() != decoded.to_bits() {
        // SAFETY: The caller passes one live aligned device counter; relaxed add, no return.
        unsafe {
            core::arch::asm!("red.relaxed.gpu.global.add.u32 [{address}], 1;",
                address = in(reg64) inexact as u64, options(nostack));
        }
    }
}

/// Guarded FP16-V append: `attention_kv_append_v_fp16` plus an inexact-conversion counter.
///
/// # Safety
/// As `attention_kv_append_v_fp16`; `inexact` is one live, aligned global u32 that only
/// this stream's appends update until the host reads it.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_v_fp16_guarded(
    k: *const u16,
    v: *const u16,
    cache_k: *mut u16,
    cache_v: *mut u16,
    rows: u32,
    kv_heads: u32,
    width: u32,
    past: u32,
    capacity: u32,
    inexact: *mut u32,
) {
    crate::grid_dependency::wait();
    // SAFETY: The caller upholds the guarded append contract.
    unsafe {
        append_guarded(
            [k, v],
            [cache_k, cache_v],
            [rows, kv_heads, width, past, capacity],
            inexact,
        );
    }
    crate::grid_dependency::launch_dependents();
}

/// Device-position form of `attention_kv_append_v_fp16_guarded` (graph decode/verify): the
/// by-value `past` is replaced by a pointer at the same position, as in
/// `attention_kv_append_position`.
///
/// # Safety
/// As the by-value entry; `past` is one live, aligned u32 written earlier on this stream.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_v_fp16_guarded_position(
    k: *const u16,
    v: *const u16,
    cache_k: *mut u16,
    cache_v: *mut u16,
    rows: u32,
    kv_heads: u32,
    width: u32,
    past: *const u32,
    capacity: u32,
    inexact: *mut u32,
) {
    crate::grid_dependency::wait();
    // SAFETY: Position is a live device scalar, stream-ordered before this launch.
    let past = unsafe { past.read_volatile() };
    // SAFETY: The caller upholds the guarded append contract.
    unsafe {
        append_guarded(
            [k, v],
            [cache_k, cache_v],
            [rows, kv_heads, width, past, capacity],
            inexact,
        );
    }
    crate::grid_dependency::launch_dependents();
}

#[path = "attention_v_fp16_class.rs"]
mod classification;

/// Shared body of the classified append (`MESH_SPECIALIZE_KV_V_FP16=on|round`). Stores V
/// exactly as `attention_kv_append_v_fp16` does (`cvt.rn.f16x2.f32` of the exactly widened
/// BF16 value: RNE, no clamp, no flush; for every non-NaN BF16 value the same bits as
/// NInfer's `cvt.rn.f16.bf16`). Each element adds one to at most one of three u32 counters:
/// `counters[0]` overflow (|v| >= 65520, stored as infinity, includes infinite inputs),
/// `counters[1]` subnormal loss (finite, |v| < 2^-14, FP16 word does not read back exactly),
/// `counters[2]` NaN. Their union is exactly the wave-3 inexact set plus infinite inputs.
///
/// # Safety
/// `attention_kv_append_v_fp16`'s contract, plus `counters` covers three live, aligned u32.
#[inline(always)]
unsafe fn append_classified(
    [k, v]: [*const u16; 2],
    [cache_k, cache_v]: [*mut u16; 2],
    [rows, kv_heads, width, past, capacity]: [u32; 5],
    counters: *mut u32,
) {
    if rows == 0
        || rows > 2048
        || kv_heads == 0
        || kv_heads > 128
        || width < 2
        || width > 256
        || capacity > 262_144
        || past > capacity
        || rows > capacity - past
    {
        return;
    }
    let (block, _, thread) = ops::coordinates();
    let index = block as usize * 256 + thread as usize;
    let row_width = kv_heads as usize * width as usize;
    if index >= rows as usize * row_width {
        return;
    }
    // SAFETY: The lane index is inside both initialized compact input extents.
    let (key, value) = unsafe { (k.add(index).read(), v.add(index).read()) };
    let decoded = f32::from_bits(u32::from(value) << 16);
    let packed = ops::pack_f16x2(decoded, decoded).to_le_bytes();
    let converted = u16::from_le_bytes([packed[0], packed[1]]);
    let destination = past as usize * row_width + index;
    // SAFETY: Each active lane owns distinct destinations inside the checked append range.
    unsafe {
        cache_k.add(destination).write(key);
        cache_v.add(destination).write(converted);
    }
    let slot = classification::classify(value, f16_to_f32(converted).to_bits());
    if let Some(slot) = slot {
        // SAFETY: The caller passes three live aligned device counters; relaxed add, no return.
        unsafe {
            core::arch::asm!("red.relaxed.gpu.global.add.u32 [{address}], 1;",
                address = in(reg64) counters as u64 + slot as u64 * 4, options(nostack));
        }
    }
}

/// Classified FP16-V append: `attention_kv_append_v_fp16` plus overflow / subnormal-loss /
/// NaN counters (`MESH_SPECIALIZE_KV_V_FP16=on|round`).
///
/// # Safety
/// As `attention_kv_append_v_fp16`; `counters` is three live, aligned global u32 that only
/// this stream's appends update until the host reads them.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_v_fp16_classified(
    k: *const u16,
    v: *const u16,
    cache_k: *mut u16,
    cache_v: *mut u16,
    rows: u32,
    kv_heads: u32,
    width: u32,
    past: u32,
    capacity: u32,
    counters: *mut u32,
) {
    crate::grid_dependency::wait();
    // SAFETY: The caller upholds the classified append contract.
    unsafe {
        append_classified(
            [k, v],
            [cache_k, cache_v],
            [rows, kv_heads, width, past, capacity],
            counters,
        );
    }
    crate::grid_dependency::launch_dependents();
}

/// Device-position form of `attention_kv_append_v_fp16_classified` (graph decode/verify).
///
/// # Safety
/// As the by-value entry; `past` is one live, aligned u32 written earlier on this stream.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_v_fp16_classified_position(
    k: *const u16,
    v: *const u16,
    cache_k: *mut u16,
    cache_v: *mut u16,
    rows: u32,
    kv_heads: u32,
    width: u32,
    past: *const u32,
    capacity: u32,
    counters: *mut u32,
) {
    crate::grid_dependency::wait();
    // SAFETY: Position is a live device scalar, stream-ordered before this launch.
    let past = unsafe { past.read_volatile() };
    // SAFETY: The caller upholds the classified append contract.
    unsafe {
        append_classified(
            [k, v],
            [cache_k, cache_v],
            [rows, kv_heads, width, past, capacity],
            counters,
        );
    }
    crate::grid_dependency::launch_dependents();
}
