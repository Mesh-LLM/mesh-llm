use super::{memory::*, state::State, *};

#[inline(always)]
unsafe fn compute<const M: usize>(
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    active: usize,
    base: u32,
) {
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let total = input.past + input.rows;
    let tiles = total.div_ceil(KEYS);
    let begin = tiles * split / active;
    let end = tiles * (split + 1) / active;
    let vbuf = base + V_OFFSET;
    let qbuf = base + Q_OFFSET;
    let mut state = State::<M>::new();
    // SAFETY: Q and K0 are disjoint; copies touch only live Q rows and initialized K.
    unsafe {
        stage_queries(input, base, head, thread);
        stage_tile(input.k, total, base, begin * KEYS, head, thread, true);
    }
    ops::commit();
    ops::wait_all();
    math::barrier();
    for tile in begin..end {
        let step = tile - begin;
        let start = tile * KEYS;
        // SAFETY: Prior end barrier releases V and the alternate K buffer; Q stays immutable.
        unsafe {
            stage_tile(input.v, total, vbuf, start, head, thread, false);
            if tile + 1 < end {
                let next = base + ((step + 1) & 1) as u32 * TILE_BYTES;
                stage_tile(input.k, total, next, start + KEYS, head, thread, true);
            }
        }
        ops::commit();
        let kbuf = base + (step & 1) as u32 * TILE_BYTES;
        let scores = State::<M>::scores(qbuf, thread / 32, kbuf, lane);
        let (p, alpha) = state.update(input, start + lane, scores);
        ops::wait_all();
        math::barrier();
        state.accumulate(vbuf, lane, KEYS.min(total - start), &p, &alpha);
        math::barrier();
    }
    // SAFETY: CTA owns (head,split); unique warp/lane outputs cover each admitted row.
    unsafe {
        state.store(input, qhead, split, lane);
    }
}

#[inline(always)]
pub(super) unsafe fn dispatch(input: Inputs, qheads: u32, kvheads: u32, width: u32) {
    if !(2..=8).contains(&input.rows)
        || qheads != 24
        || kvheads != 4
        || width != 256
        || input.capacity == 0
        || input.capacity > 262144
        || input.past == 0
        || input.past > input.capacity
        || input.rows > input.capacity - input.past
        || input.slots == 0
        || input.slots > MAX_SLOTS
        || !(input.scale > 0.0 && input.scale <= f32::MAX)
        || (input.q as usize | input.k as usize | input.v as usize) & 15 != 0
    {
        return;
    }
    if input.slots < 85.min((input.past + input.rows).div_ceil(16)) {
        return;
    }
    let active = (input.past + input.rows).div_ceil(KEYS).min(input.slots);
    let (thread, head, split) = math::coordinates();
    let (thread, head, split) = (thread as usize, head as usize, split as usize);
    if head >= 4 || split >= input.slots {
        return;
    }
    // SAFETY: Every CTA takes this branch uniformly, without reading Q/K/V or barriers.
    if split >= active {
        unsafe {
            clear_inactive(input, head, split, thread);
        }
        return;
    }
    let base = shared_base();
    // SAFETY: All 192 threads select the same row specialization and converged barriers.
    unsafe {
        match input.rows {
            2 => compute::<2>(input, head, split, thread, active, base),
            3 => compute::<3>(input, head, split, thread, active, base),
            4 => compute::<4>(input, head, split, thread, active, base),
            5 => compute::<5>(input, head, split, thread, active, base),
            6 => compute::<6>(input, head, split, thread, active, base),
            7 => compute::<7>(input, head, split, thread, active, base),
            8 => compute::<8>(input, head, split, thread, active, base),
            _ => {}
        }
    }
}
