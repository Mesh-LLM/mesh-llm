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
    if rows == 0 || rows > 2048 || kv_heads == 0 || kv_heads > 128
        || width < 2 || width > 256 || capacity > 262_144
        || past > capacity || rows > capacity - past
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
