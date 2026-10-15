use super::{accumulation, loads};
use super::super::fp8_a16_decode::{Accumulators, WarpRows};

const K: usize = 17408;
const PHASE: usize = 256;
const BATCH: usize = 4 * PHASE;
const _: () = assert!(K == 17 * BATCH);

#[inline(always)]
pub(super) unsafe fn run(input: *const u16, weight: *const u8, warp: &WarpRows) -> Accumulators {
    let lane_value = warp.lane * 8;
    let second_row = warp.rows[1].min(warp.n - 1);
    // SAFETY: Both selected rows are below N, and the lane span is within phase 0.
    let (mut codes0, mut codes1, mut activations) = unsafe {
        (
            weight.add(warp.rows[0] * K + lane_value),
            weight.add(second_row * K + lane_value),
            input.add(lane_value),
        )
    };
    let mut remaining = loads::iterations();
    let mut acc = [[0.0; 4]; 2];
    loop {
        // SAFETY: 17 batches exactly cover K. Lane 31's final eight values
        // end at K; all row loads use immutable in-range rows, including tails.
        unsafe {
            let codes_phase0 = [loads::codes(codes0), loads::codes(codes1)];
            let codes_phase1 = [
                loads::codes(codes0.add(PHASE)),
                loads::codes(codes1.add(PHASE)),
            ];
            let codes_phase2 = [
                loads::codes(codes0.add(2 * PHASE)),
                loads::codes(codes1.add(2 * PHASE)),
            ];
            let codes_phase3 = [
                loads::codes(codes0.add(3 * PHASE)),
                loads::codes(codes1.add(3 * PHASE)),
            ];
            let pairs0 = loads::activations(activations);
            let pairs1 = loads::activations(activations.add(PHASE));
            let pairs2 = loads::activations(activations.add(2 * PHASE));
            let pairs3 = loads::activations(activations.add(3 * PHASE));
            acc = accumulation::phase(codes_phase0, pairs0, acc);
            acc = accumulation::phase(codes_phase1, pairs1, acc);
            acc = accumulation::phase(codes_phase2, pairs2, acc);
            acc = accumulation::phase(codes_phase3, pairs3, acc);
        }
        remaining -= 1;
        if remaining == 0 {
            break;
        }
        // SAFETY: Advance only when another full batch remains; no final
        // lane-relative pointer is formed past the input allocation.
        unsafe {
            codes0 = codes0.add(BATCH);
            codes1 = codes1.add(BATCH);
            activations = activations.add(BATCH);
        }
    }
    acc
}
