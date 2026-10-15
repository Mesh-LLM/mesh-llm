use super::{arithmetic::{self, Accumulators}, loads::{self, Row}};

struct LaneInput {
    rows: [Row; 2],
    input: *const u16,
}

#[inline(always)]
unsafe fn pair(input: &LaneInput, first: usize, acc: Accumulators) -> Accumulators {
    // SAFETY: Caller guarantees both complete 512-value phases are within K.
    let first_loads = unsafe { loads::phase(input.rows, input.input, first) };
    // SAFETY: Same full-phase bound includes first + 1.
    let second_loads = unsafe { loads::phase(input.rows, input.input, first + 1) };
    let acc = arithmetic::compute(input.rows, &first_loads, acc);
    arithmetic::compute(input.rows, &second_loads, acc)
}

#[inline(always)]
unsafe fn accumulate(input: &LaneInput, width: usize, lane: usize) -> Accumulators {
    let mut acc = [[0.0; 4]; 2];
    if width == 5120 {
        // SAFETY: K5120 contains ten complete phases, consumed in baseline order.
        unsafe {
            acc = pair(input, 0, acc);
            acc = pair(input, 2, acc);
            acc = pair(input, 4, acc);
            acc = pair(input, 6, acc);
            acc = pair(input, 8, acc);
        }
        return acc;
    }
    let phases = width / 512;
    let mut current = 0;
    while current + 2 <= phases {
        // SAFETY: Both complete phases end at or before K.
        acc = unsafe { pair(input, current, acc) };
        current += 2;
    }
    if current < phases {
        // SAFETY: The odd final full phase ends at or before K.
        let loads = unsafe { loads::phase(input.rows, input.input, current) };
        acc = arithmetic::compute(input.rows, &loads, acc);
    }
    if lane * 16 < width % 512 {
        // SAFETY: K is divisible by 64, so this entire K16 slice fits the tail.
        let loads = unsafe { loads::phase(input.rows, input.input, phases) };
        acc = arithmetic::compute(input.rows, &loads, acc);
    }
    acc
}

#[inline(always)]
pub(super) unsafe fn totals(
    input: *const u16,
    matrices: [Row; 2],
    channels: u32,
    width: u32,
) -> Option<(usize, usize, f32, f32)> {
    let (thread, block) = loads::coordinates();
    let lane = usize::try_from(thread % 32).ok()?;
    let channel = usize::try_from(block).ok()? * 8 + usize::try_from(thread / 32).ok()?;
    if channel >= usize::try_from(channels).ok()? {
        return None;
    }
    let width = usize::try_from(width).ok()?;
    let code_offset = channel * (width / 2) + lane * 8;
    let scale_offset = loads::scale_offset(channel, lane, width);
    let rows = matrices.map(|matrix| Row {
        codes: matrix.codes.wrapping_add(code_offset),
        scale: matrix.scale.wrapping_add(scale_offset),
        inverse: matrix.inverse,
    });
    let input = LaneInput { rows, input: input.wrapping_add(lane * 16) };
    // SAFETY: Warp-uniform channel check and phase guards bound every dereference.
    let acc = unsafe { accumulate(&input, width, lane) };
    let gate = arithmetic::total(acc[0]);
    let up = arithmetic::total(acc[1]);
    Some((lane, channel, gate, up))
}
