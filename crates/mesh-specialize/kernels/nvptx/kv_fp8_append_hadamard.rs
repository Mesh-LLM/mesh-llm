//! Direct append with Hadamard-rotated K and unchanged V.
use super::{attention_split_math as math, kv_fp8_hadamard};

const WIDTH: usize = 256;
const MAX_ROWS: u32 = 2048;
const MAX_KV_HEADS: u32 = 128;
const MAX_CAPACITY: u32 = 262_144;

#[derive(Clone, Copy)]
struct Append {
    k: *const u16,
    v: *const u16,
    key: Planes,
    value: Planes,
    rows: u32,
    kv_heads: u32,
    capacity: u32,
}

#[derive(Clone, Copy)]
struct Planes {
    codes: *mut u8,
    scales: *mut u16,
    status: *mut u32,
}

#[inline(always)]
unsafe fn append_body(a: Append, past: u32) {
    if a.rows == 0
        || a.rows > MAX_ROWS
        || a.kv_heads == 0
        || a.kv_heads > MAX_KV_HEADS
        || a.capacity > MAX_CAPACITY
        || past > a.capacity
        || a.rows > a.capacity - past
    {
        return;
    }
    let (thread, cta, _) = math::coordinates();
    let per_cache = a.rows * a.kv_heads;
    // Uniform per CTA, so no thread of a live CTA skips encode_row's barriers.
    if cta >= 2 * per_cache {
        return;
    }
    let (source, planes, row) = if cta < per_cache {
        (a.k, a.key, cta)
    } else {
        (a.v, a.value, cta - per_cache)
    };
    let first = past as usize * a.kv_heads as usize;
    // SAFETY: `first + per_cache` rows fit the capacity contract; this CTA exclusively
    // owns row `first + row` of its cache's codes, scale and status, and its source row.
    unsafe {
        if cta < per_cache {
            kv_fp8_hadamard::encode_row(source.add(row as usize * WIDTH),
                planes.codes.add((first + row as usize) * WIDTH),
                planes.scales.add(first + row as usize),
                planes.status.add(first + row as usize), thread as usize);
        } else {
            // Ordinary codec needs 256 threads, so each of the 128 threads owns
            // two channels through the private V encoder below.
            encode_value(source.add(row as usize * WIDTH), planes, first + row as usize, thread as usize);
        }
    }
}

/// Encode compact BF16 K/V rows `[rows, kv_heads, 256]` into cache rows `past..past+rows`.
///
/// # Safety
/// Launch `grid = [2 * rows * kv_heads, 1, 1]`, `block = [128, 1, 1]`. Require `rows` in
/// `1..=2048`, `kv_heads` in `1..=128`, `past + rows <= capacity <= 262144`. `k` and `v`
/// cover `rows * kv_heads * 256` readable aligned BF16 values. Per cache, `codes` covers
/// `capacity * kv_heads * 256` writable bytes, and `scales` / `status` cover
/// `capacity * kv_heads` writable aligned u16 / u32 values. The eight allocations are
/// pairwise disjoint and live through completion. Invalid launches return without writes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_fp8_hadamard(
    k: *const u16,
    v: *const u16,
    codes_k: *mut u8,
    codes_v: *mut u8,
    scales_k: *mut u16,
    scales_v: *mut u16,
    status_k: *mut u32,
    status_v: *mut u32,
    rows: u32,
    kv_heads: u32,
    past: u32,
    capacity: u32,
) {
    crate::grid_dependency::wait();
    // SAFETY: The entry's contract is exactly the shared body's contract.
    unsafe {
        append_body(
            Append {
                k,
                v,
                key: Planes {
                    codes: codes_k,
                    scales: scales_k,
                    status: status_k,
                },
                value: Planes {
                    codes: codes_v,
                    scales: scales_v,
                    status: status_v,
                },
                rows,
                kv_heads,
                capacity,
            },
            past,
        );
    }
    crate::grid_dependency::launch_dependents();
}

/// Graph form: `past` is a device u32 in place of the by-value argument.
///
/// # Safety
/// The `attention_kv_append_fp8_hadamard` contract applies. `position` is a live, aligned,
/// grid-uniform u32 uploaded on the replay stream and unchanged until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_fp8_hadamard_position(
    k: *const u16,
    v: *const u16,
    codes_k: *mut u8,
    codes_v: *mut u8,
    scales_k: *mut u16,
    scales_v: *mut u16,
    status_k: *mut u32,
    status_v: *mut u32,
    rows: u32,
    kv_heads: u32,
    position: *const u32,
    capacity: u32,
) {
    crate::grid_dependency::wait();
    // SAFETY: The position is a live initialized device scalar ordered before this launch.
    let past = unsafe { position.read_volatile() };
    // SAFETY: Same data and launch contract as the by-value entry.
    unsafe {
        append_body(
            Append {
                k,
                v,
                key: Planes {
                    codes: codes_k,
                    scales: scales_k,
                    status: status_k,
                },
                value: Planes {
                    codes: codes_v,
                    scales: scales_v,
                    status: status_v,
                },
                rows,
                kv_heads,
                capacity,
            },
            past,
        );
    }
    crate::grid_dependency::launch_dependents();
}

#[inline(always)]
unsafe fn encode_value(input: *const u16, planes: Planes, row: usize, thread: usize) {
    let mut values = [0.0_f32; 2];
    for i in 0..2 {
        // SAFETY: Compact source row has 256 readable BF16 channels.
        values[i] = unsafe { f32::from_bits(u32::from(input.add(thread + i * 128).read()) << 16) };
    }
    // SAFETY: Unique destination row and uniform 128-thread CTA.
    unsafe { kv_fp8_hadamard::encode_values(values, planes.codes.add(row * WIDTH), planes.scales.add(row), planes.status.add(row), thread); }
}

