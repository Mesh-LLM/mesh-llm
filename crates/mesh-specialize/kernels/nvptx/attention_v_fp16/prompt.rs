use super::{ops, prompt_math::{self, Running, TileRows}, tiles::{Bases, Output, Source, TILE_BYTES, TILE_ROWS}};

struct Cta {
    bases: Bases,
    key: Source,
    value: Source,
    shared_key: u32,
    shared_value: u32,
    tile: TileRows,
    blocks: u32,
    scale_l2: f32,
    past: u32,
    query_start: u32,
}

impl Cta {
    /// # Safety
    /// All 128 threads call with the same valid block index. Source extents and
    /// shared tiles satisfy the entry contract; append already completed.
    #[inline(always)]
    unsafe fn step(&self, block: u32, running: &mut Running) {
        let key_start = block * TILE_ROWS;
        ops::wait_all();
        ops::barrier();
        // SAFETY: The preceding barrier ends prior PV reads; V tail rows are zero-filled.
        unsafe { self.value.stage(self.shared_value, key_start) };
        ops::commit();
        let mut score = prompt_math::scores(self.bases);
        let tile = TileRows {
            key_start,
            full: self.query_start + TILE_ROWS <= self.tile.rows
                && key_start + TILE_ROWS - 1 <= self.past + self.query_start,
            ..self.tile
        };
        let probability = running.softmax(&mut score, (tile, self.scale_l2));
        ops::wait_all();
        ops::barrier();
        if block + 1 < self.blocks {
            // SAFETY: QK is complete before overwriting K; next tile stays in the causal prefix.
            unsafe { self.key.stage(self.shared_key, (block + 1) * TILE_ROWS) };
            ops::commit();
        }
        running.accumulate_values(self.bases, &probability);
    }
}

/// Non-pipelined prompt attention with BF16 Q/K and already-converted FP16 V.
/// ABI matches `attention_prompt_bf16`. No per-tile V conversion occurs.
/// QK, masking, online softmax, FP16 P packing, FP16 PV and epilogue keep the
/// non-pipelined control's operation order. This is not a BF16 PV experiment.
///
/// # Safety
/// SM80+; grid `[ceil(rows/64),24,1]`, block `[128,1,1]`, dynamic shared 98,304
/// bytes with the function attribute raised before launch. rows 1..=2048,
/// capacity 1..=262144, past+rows <= capacity, positive finite scale.
/// Q/output: compact `[rows,24,256]` BF16; raw: matching FP32 or null.
/// K: `[capacity,4,256]` BF16; V: same layout, FP16. The complete visible cache
/// prefix must have this format and finite values. All allocations are 16-byte
/// aligned and live through completion; all writable ranges are disjoint from
/// each other and the inputs. All CTA threads reach every barrier uniformly.
/// The candidate append must precede this reader on the same stream.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_v_fp16(
    q: *const u16,
    cache_k: *const u16,
    cache_v: *const u16,
    output: *mut u16,
    raw: *mut f32,
    rows: u32,
    past: u32,
    capacity: u32,
    scale: f32,
) {
    if !(1..=2048).contains(&rows) || !(1..=262_144).contains(&capacity)
        || past > capacity || rows > capacity - past || !(scale > 0.0 && scale <= f32::MAX)
    {
        return;
    }
    let (block, head, thread) = ops::coordinates();
    let query_start = block * TILE_ROWS;
    if head >= 24 || query_start >= rows {
        return;
    }
    let lane = thread & 31;
    let warp_row = (thread >> 5) * 16;
    let query_row = query_start + warp_row + (lane >> 2);
    let shared = ops::shared_base();
    let tile_rows = (rows - query_start).min(TILE_ROWS);
    let end = past + query_start + tile_rows;
    let cta = Cta {
        bases: Bases::new(shared, lane, warp_row),
        key: Source { pointer: cache_k, heads: 4, head: head / 6, end, thread },
        value: Source { pointer: cache_v, heads: 4, head: head / 6, end, thread },
        shared_key: shared + TILE_BYTES,
        shared_value: shared + 2 * TILE_BYTES,
        tile: TileRows {
            rows,
            query_row,
            query_abs: [if query_row < rows { past + query_row } else { 0 },
                if query_row + 8 < rows { past + query_row + 8 } else { 0 }],
            key_start: 0,
            lane_in_quad: lane & 3,
            full: false,
        },
        blocks: (end - 1) / TILE_ROWS + 1,
        scale_l2: scale * core::f32::consts::LOG2_E,
        past,
        query_start,
    };
    let query = Source { pointer: q, heads: 24, head, end: rows, thread };
    // SAFETY: The launch contract bounds compact Q; inactive rows are zero-filled.
    unsafe { query.stage(shared, query_start) };
    ops::commit();
    // SAFETY: end is positive and <= past+rows <= capacity.
    unsafe { cta.key.stage(cta.shared_key, 0) };
    ops::commit();
    let mut running = Running {
        maximum: [f32::NEG_INFINITY; 2],
        sum: [0.0; 2],
        accumulator: [[0.0; 4]; 32],
    };
    for key_block in 0..cta.blocks {
        // SAFETY: All threads traverse the same causal key blocks and barriers.
        unsafe { cta.step(key_block, &mut running) };
    }
    // SAFETY: CTA/head/lane ownership partitions output; row guards handle the final tile.
    unsafe { running.epilogue(Output { bf16: output, raw, rows, head }, (query_row, lane & 3)) };
}
