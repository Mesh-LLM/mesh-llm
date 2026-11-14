//! `attention_split_reduce_bf16` with the channel-independent softmax state built once
//! per CTA (G-1, EXACT form). The original makes each of the 256 channel threads replay
//! the same serial online update over every split header, one dependent global load at
//! a time. Here the CTA stages the headers once, thread 0 replays the running maximum
//! and the running sum in the original ascending order, the exponentials are evaluated
//! per split in parallel from the very same operands, and each channel thread applies
//! only `accumulator * alpha + a * beta` over the nonempty splits, in ascending order,
//! with its loads issued ahead. Every value, operation and order matches the original,
//! so every BF16 and FP32 output bit is equal (see the G-1 finding).
use super::attention_split_math as math;
use core::arch::{asm, global_asm};

const SLOTS: u32 = super::attention_split::MAX_SLOTS as u32;
const RECORD: u32 = 258;
/// `[max, sum]` header per slot.
const HEADERS: u32 = 0;
/// `[running max before, running max after]` per slot, then `[alpha, beta]` in place.
const STATE: u32 = SLOTS * 8;
/// `[slot, alpha, beta]` per nonempty slot, ascending.
const ENTRIES: u32 = STATE + SLOTS * 8;
/// `[count, sum]`.
const TOTALS: u32 = ENTRIES + SLOTS * 12;
/// Accumulator loads in flight per channel thread.
const AHEAD: u32 = 8;

global_asm!(".shared .align 16 .b8 attention_split_reduce_v2_scratch[14344];");

#[inline(always)]
fn scratch() -> u32 {
    let base: u32;
    // SAFETY: Address of the module-scope CTA allocation declared above.
    unsafe {
        asm!("mov.u32 {b}, attention_split_reduce_v2_scratch;", b = out(reg32) base,
        options(pure, nomem, nostack));
    }
    base
}

#[inline(always)]
fn load_word(address: u32) -> u32 {
    let word: u32;
    // SAFETY: Callers read an aligned word of the 14,344-byte scratch after a barrier.
    unsafe {
        asm!("ld.shared.b32 {w}, [{a}];", w = out(reg32) word, a = in(reg32) address,
        options(nostack));
    }
    word
}

#[inline(always)]
fn load_f32(address: u32) -> f32 {
    f32::from_bits(load_word(address))
}

#[inline(always)]
fn store_f32(address: u32, value: f32) {
    math::store_word(address, value.to_bits());
}

#[inline(always)]
fn header(base: u32, split: u32) -> (f32, f32) {
    let at = base + HEADERS + split * 8;
    (load_f32(at), load_f32(at + 4))
}

/// Thread 0: the original running maximum, ascending over nonempty splits.
#[inline(always)]
fn running_maximum(base: u32, split_slots: u32) {
    let mut maximum = f32::NEG_INFINITY;
    for split in 0..split_slots {
        let (m, denominator) = header(base, split);
        if denominator != 0.0 {
            let next = maximum.max(m);
            store_f32(base + STATE + split * 8, maximum);
            store_f32(base + STATE + split * 8 + 4, next);
            maximum = next;
        }
    }
}

/// Every thread: the original `exp(maximum - next)` and `exp(m - next)` of its splits.
/// The first alpha of a query is computed from `-inf` and discarded by `running_sum`.
#[inline(always)]
fn exponentials(base: u32, split_slots: u32, thread: u32) {
    let mut split = thread;
    while split < split_slots {
        let (m, denominator) = header(base, split);
        if denominator != 0.0 {
            let at = base + STATE + split * 8;
            let (maximum, next) = (load_f32(at), load_f32(at + 4));
            store_f32(at, math::exp(maximum - next));
            store_f32(at + 4, math::exp(m - next));
        }
        split += 256;
    }
}

/// Thread 0: the original sum chain (`alpha = 0` while the sum is zero) and the
/// ascending list of nonempty splits with the alpha and beta each channel applies.
#[inline(always)]
fn running_sum(base: u32, split_slots: u32) {
    let mut sum = 0.0;
    let mut count = 0;
    for split in 0..split_slots {
        let (_, denominator) = header(base, split);
        if denominator != 0.0 {
            let at = base + STATE + split * 8;
            let alpha = if sum == 0.0 { 0.0 } else { load_f32(at) };
            let beta = load_f32(at + 4);
            sum = sum * alpha + denominator * beta;
            let entry = base + ENTRIES + count * 12;
            math::store_word(entry, split);
            store_f32(entry + 4, alpha);
            store_f32(entry + 8, beta);
            count += 1;
        }
    }
    math::store_word(base + TOTALS, count);
    store_f32(base + TOTALS + 4, sum);
}

/// Same contract and output bits as `attention_split_reduce_bf16`; the block must be
/// exactly 256 threads, all of which reach the CTA barriers.
///
/// # Safety
/// Grid [rows*24,1,1], block [256,1,1], static shared only. Rows=1..8, slots=1..=512.
/// Workspace is FP32 [rows,24,slots,258]; the partial kernel on the same stream writes
/// every header and the accumulator of every nonempty record. Each record is
/// [max,sum,acc[256]]; empty is sum==0 and its accumulator is never read. Nonempty
/// records are finite and at least one split per query has a positive sum. Outputs are
/// disjoint BF16 and FP32 [rows,24,256]; all allocations are aligned and live to completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_reduce_bf16_v2(
    partial: *const f32,
    output: *mut u16,
    unrounded: *mut f32,
    rows: u32,
    split_slots: u32,
) {
    crate::grid_dependency::wait();
    // CTA-uniform exits: no thread of an exiting CTA reaches a barrier.
    if !(1..=8).contains(&rows) || !(1..=SLOTS).contains(&split_slots) {
        return;
    }
    let (channel, query, _) = math::coordinates();
    if query >= rows * 24 {
        return;
    }
    let base = scratch();
    let first = query * split_slots;
    let mut split = channel;
    while split < split_slots {
        let offset = ((first + split) * RECORD) as usize;
        // SAFETY: Every header of this query's slots is written by the producer.
        let (m, denominator) = unsafe { (partial.add(offset).read(), partial.add(offset + 1).read()) };
        store_f32(base + HEADERS + split * 8, m);
        store_f32(base + HEADERS + split * 8 + 4, denominator);
        split += 256;
    }
    math::barrier();
    if channel == 0 {
        running_maximum(base, split_slots);
    }
    math::barrier();
    exponentials(base, split_slots, channel);
    math::barrier();
    if channel == 0 {
        running_sum(base, split_slots);
    }
    math::barrier();
    // SAFETY: Entries name nonempty slots of this query, whose accumulators are written.
    let accumulator = unsafe { combine(partial, base, first, channel) };
    let value = math::divide(accumulator, load_f32(base + TOTALS + 4));
    let index = (query * 256 + channel) as usize;
    // SAFETY: Exactly one thread owns each output channel.
    unsafe {
        output.add(index).write(math::round_bf16(value));
        unrounded.add(index).write(value);
    }
    crate::grid_dependency::launch_dependents();
}

/// The channel's `accumulator * alpha + a * beta` over the entry list, in order.
///
/// # Safety
/// The entry list is published and names nonempty, written records of this query.
#[inline(always)]
unsafe fn combine(partial: *const f32, base: u32, first: u32, channel: u32) -> f32 {
    let count = load_word(base + TOTALS);
    // SAFETY: Forwarded from the caller for every `entry < count`.
    let value_of = |entry: u32| unsafe {
        let slot = load_word(base + ENTRIES + entry * 12);
        partial
            .add(((first + slot) * RECORD + 2 + channel) as usize)
            .read()
    };
    let update = |accumulator: f32, entry: u32, a: f32| {
        let at = base + ENTRIES + entry * 12;
        accumulator * load_f32(at + 4) + a * load_f32(at + 8)
    };
    let mut accumulator = 0.0;
    let mut entry = 0;
    // Named registers, not an array: an indexed array would be placed in local memory.
    while entry + AHEAD <= count {
        let (a0, a1, a2, a3) = (value_of(entry), value_of(entry + 1), value_of(entry + 2), value_of(entry + 3));
        let (a4, a5, a6, a7) = (value_of(entry + 4), value_of(entry + 5), value_of(entry + 6), value_of(entry + 7));
        accumulator = update(accumulator, entry, a0);
        accumulator = update(accumulator, entry + 1, a1);
        accumulator = update(accumulator, entry + 2, a2);
        accumulator = update(accumulator, entry + 3, a3);
        accumulator = update(accumulator, entry + 4, a4);
        accumulator = update(accumulator, entry + 5, a5);
        accumulator = update(accumulator, entry + 6, a6);
        accumulator = update(accumulator, entry + 7, a7);
        entry += AHEAD;
    }
    while entry < count {
        accumulator = update(accumulator, entry, value_of(entry));
        entry += 1;
    }
    accumulator
}
