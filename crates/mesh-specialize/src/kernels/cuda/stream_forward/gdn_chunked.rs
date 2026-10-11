//! Opt-in chunked GDN prefill (`MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=chunked`).
//!
//! Replaces the one `gdn_recurrent` launch of a multi-row forward with, per
//! 16-row chunk, `gdn_chunk_prepare`, `gdn_chunk_solve` and `gdn_chunk_finish`
//! from `kernels/nvptx/gdn_chunked.rs`. Inputs, outputs and the persistent
//! recurrent state slot keep the `gdn_recurrent` layout, so decode continues
//! from the state this schedule leaves behind. The finish kernel reads the
//! initial state in every thread while writing the final state, so it cannot
//! run in place. Consecutive chunks therefore ping-pong the state between the
//! persistent slot and one arena scratch copy, arranged so the last chunk
//! always writes the slot. All scratch is planned in the forward arena; nothing
//! is allocated per op.

use super::super::driver::{Function, Module};
use super::{
    ops::{Args, Enqueue, to_u32},
    plan::ArenaPlan,
    program::{Shapes, Slots},
};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};

/// The device kernels cap a chunk at 16 rows.
const CHUNK_ROWS: usize = 16;
const MAX_WIDTH: usize = 128;
const DECAY_STRIDE: usize = CHUNK_ROWS + 1;
const THREADS: usize = 256;

const KERNELS: [&str; 3] = ["gdn_chunk_prepare", "gdn_chunk_solve", "gdn_chunk_finish"];
const STATE: &str = "gdn.chunk.state";
const COEFFICIENTS: &str = "gdn.chunk.coefficients";
const RHS: &str = "gdn.chunk.rhs";
const DECAY_PRODUCTS: &str = "gdn.chunk.decay_products";
const UPDATES: &str = "gdn.chunk.updates";

pub(super) struct Kernels<'m, 'ctx> {
    prepare: Function<'m, 'ctx>,
    solve: Function<'m, 'ctx>,
    finish: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Self> {
        let get = |name: &str| {
            module
                .function(name)
                .with_context(|| format!("resolve chunked GDN kernel {name}"))
        };
        Ok(Self {
            prepare: get(KERNELS[0])?,
            solve: get(KERNELS[1])?,
            finish: get(KERNELS[2])?,
        })
    }
}

/// Device addresses of the planned chunk scratch.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scratch {
    state: u64,
    coefficients: u64,
    rhs: u64,
    decay_products: u64,
    updates: u64,
}

/// Arena buffers the chunk kernels need, with the kernels' fixed strides
/// (`[head,16,16]`, `[head,16,128]`, `[head,16,17]`, state `[head,width,width]`).
pub(super) fn buffers(s: &Shapes) -> Result<[(&'static str, usize); 5]> {
    let (kh, vh, width) = (s.gdn_key_heads, s.gdn_value_heads, s.gdn_head_width);
    ensure!(
        (1..=64).contains(&kh)
            && (1..=256).contains(&vh)
            && vh.is_multiple_of(kh)
            && (1..=MAX_WIDTH).contains(&width)
            && width.is_power_of_two(),
        "chunked GDN prefill needs key heads 1..=64, value heads 1..=256 divisible by key heads, and a power-of-two width up to {MAX_WIDTH}"
    );
    Ok([
        (STATE, vh * width * width * 4),
        (COEFFICIENTS, vh * CHUNK_ROWS * CHUNK_ROWS * 4),
        (RHS, vh * CHUNK_ROWS * MAX_WIDTH * 4),
        (DECAY_PRODUCTS, vh * CHUNK_ROWS * DECAY_STRIDE * 4),
        (UPDATES, vh * CHUNK_ROWS * MAX_WIDTH * 4),
    ])
}

/// Resolve the scratch addresses; `None` when the plan has no chunk scratch.
pub(super) fn resolve(plan: &ArenaPlan, base: u64) -> Result<Option<Scratch>> {
    if plan.offset(STATE).is_none() {
        return Ok(None);
    }
    let at = |name: &str| -> Result<u64> {
        base.checked_add(u64::try_from(plan.get(name)?.offset)?)
            .with_context(|| format!("arena address overflow for `{name}`"))
    };
    Ok(Some(Scratch {
        state: at(STATE)?,
        coefficients: at(COEFFICIENTS)?,
        rhs: at(RHS)?,
        decay_products: at(DECAY_PRODUCTS)?,
        updates: at(UPDATES)?,
    }))
}

pub(super) fn report(s: &Shapes) -> Value {
    let scratch_bytes: usize =
        buffers(s).map_or(0, |all| all.iter().map(|&(_, bytes)| bytes).sum());
    json!({
        "kernels": KERNELS,
        "chunk_rows": CHUNK_ROWS,
        "scratch_bytes": scratch_bytes,
        "applies_to": "forward rows > 1; rows == 1 decode keeps gdn_recurrent",
        "state": "ping-pong between the persistent recurrent slot and arena scratch; last chunk writes the slot",
        "arithmetic": "matrix-form reassociation; not bit-identical to gdn_recurrent",
    })
}

/// `(start_row, rows)` of every chunk of a `rows`-row forward.
fn chunk_spans(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(CHUNK_ROWS)
        .map(move |start| (start, (rows - start).min(CHUNK_ROWS)))
}

/// Whether chunk `index` of `chunks` reads its initial state from scratch (and
/// so writes the persistent slot). Parity is counted from the last chunk, which
/// writes the slot.
fn reads_scratch(index: usize, chunks: usize) -> bool {
    (chunks - 1 - index).is_multiple_of(2)
}

fn row_address(base: u64, row: usize, row_bytes: usize) -> Result<u64> {
    let bytes = row
        .checked_mul(row_bytes)
        .context("chunked GDN row offset overflow")?;
    base.checked_add(u64::try_from(bytes)?)
        .context("chunked GDN row address overflow")
}

/// One forward's GDN recurrence inputs: planned slots, the persistent
/// recurrent state address, and the forward's row count.
pub(super) struct Io<'a> {
    pub(super) slots: &'a Slots,
    pub(super) state: u64,
    pub(super) rows: usize,
}

/// Enqueue every chunk in order on the forward's stream. Replaces the single
/// `gdn_recurrent` launch: Q/K/QKV/beta/decay are read per chunk from the same
/// slots and `gdn.rec.{values,raw}` are written at the same row offsets.
pub(super) fn enqueue(e: &Enqueue<'_, '_, '_, '_>, shapes: &Shapes, io: &Io<'_>) -> Result<()> {
    let kernels = e
        .kernels
        .gdn_chunked
        .as_ref()
        .context("chunked GDN kernels were not resolved")?;
    let scratch = io
        .slots
        .gdn_chunk
        .context("chunked GDN scratch was not planned")?;
    let g = &io.slots.gdn;
    let (kh, vh, width) = (
        shapes.gdn_key_heads,
        shapes.gdn_value_heads,
        shapes.gdn_head_width,
    );
    let (kh_u32, vh_u32, width_u32) = (to_u32(kh)?, to_u32(vh)?, to_u32(width)?);
    let dims = |args: Args, rows: u32| args.u32(rows).u32(kh_u32).u32(vh_u32).u32(width_u32);
    let chunks = io.rows.div_ceil(CHUNK_ROWS);
    if reads_scratch(0, chunks) {
        e.copy(scratch.state, io.state, vh * width * width * 4)?;
    }
    for (index, (start, rows)) in chunk_spans(io.rows).enumerate() {
        let (initial, updated) = if reads_scratch(index, chunks) {
            (scratch.state, io.state)
        } else {
            (io.state, scratch.state)
        };
        let q = row_address(g.q, start, kh * width * 4)?;
        let k = row_address(g.k, start, kh * width * 4)?;
        let qkv = row_address(g.conv[1], start, (2 * kh + vh) * width * 2)?;
        let beta = row_address(g.gates[0], start, vh * 2)?;
        let decay = row_address(g.gates[2], start, vh * 4)?;
        let out = row_address(g.recurrent[0], start, vh * width * 2)?;
        let unrounded = row_address(g.recurrent[1], start, vh * width * 4)?;
        let rows_u32 = to_u32(rows)?;
        let prepare_threads = rows * rows + rows * DECAY_STRIDE + rows * width;
        let prepare = dims(
            Args::new().ptrs(&[
                k,
                qkv,
                beta,
                decay,
                initial,
                scratch.coefficients,
                scratch.rhs,
                scratch.decay_products,
            ]),
            rows_u32,
        );
        e.launch(
            &kernels.prepare,
            [vh_u32, to_u32(prepare_threads.div_ceil(THREADS))?, 1],
            [to_u32(THREADS)?, 1, 1],
            prepare,
        )?;
        let solve = Args::new()
            .ptrs(&[scratch.coefficients, scratch.rhs, scratch.updates])
            .u32(rows_u32)
            .u32(vh_u32)
            .u32(width_u32);
        e.launch(&kernels.solve, [vh_u32, 1, 1], [width_u32, 1, 1], solve)?;
        let finish_threads = rows * width + width * width;
        let finish = dims(
            Args::new().ptrs(&[
                q,
                k,
                initial,
                scratch.decay_products,
                scratch.updates,
                out,
                unrounded,
                updated,
            ]),
            rows_u32,
        );
        e.launch(
            &kernels.finish,
            [vh_u32, to_u32(finish_threads.div_ceil(THREADS))?, 1],
            [to_u32(THREADS)?, 1, 1],
            finish,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{
        gdn_gating_ninfer::Schedule as GatingSchedule,
        plan::ArenaPlan,
        program::{Shapes, Slots, forward_program_with},
    };
    use super::{
        CHUNK_ROWS, COEFFICIENTS, DECAY_PRODUCTS, RHS, STATE, UPDATES, buffers, chunk_spans,
        reads_scratch, row_address,
    };
    use crate::kernels::gdn_prefill_schedule::Schedule;

    fn qwen() -> Shapes {
        Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248_320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        }
    }

    #[test]
    fn chunks_cover_every_row_once_with_a_short_tail() {
        assert_eq!(chunk_spans(2).collect::<Vec<_>>(), [(0, 2)]);
        assert_eq!(chunk_spans(16).collect::<Vec<_>>(), [(0, 16)]);
        assert_eq!(chunk_spans(17).collect::<Vec<_>>(), [(0, 16), (16, 1)]);
        let spans: Vec<_> = chunk_spans(512).collect();
        assert_eq!(spans.len(), 512 / CHUNK_ROWS);
        assert!(spans.iter().all(|&(_, rows)| rows == CHUNK_ROWS));
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
    }

    #[test]
    fn state_ping_pong_chains_and_ends_in_the_persistent_slot() {
        for chunks in 1..=64 {
            // Where the live state sits before chunk 0: the slot, unless the
            // schedule seeds scratch with one copy.
            let mut live_in_scratch = reads_scratch(0, chunks);
            for index in 0..chunks {
                assert_eq!(reads_scratch(index, chunks), live_in_scratch, "{chunks}");
                live_in_scratch = !live_in_scratch;
            }
            assert!(!live_in_scratch, "{chunks} chunks must end in the slot");
        }
    }

    #[test]
    fn row_addresses_advance_by_row_bytes_and_reject_overflow() {
        assert_eq!(row_address(1000, 16, 8192).unwrap(), 1000 + 16 * 8192);
        assert!(row_address(u64::MAX, 1, 1).is_err());
    }

    #[test]
    fn scratch_sizes_follow_the_kernel_strides() {
        assert_eq!(
            buffers(&qwen()).unwrap(),
            [
                (STATE, 48 * 128 * 128 * 4),
                (COEFFICIENTS, 48 * 16 * 16 * 4),
                (RHS, 48 * 16 * 128 * 4),
                (DECAY_PRODUCTS, 48 * 16 * 17 * 4),
                (UPDATES, 48 * 16 * 128 * 4),
            ]
        );
    }

    #[test]
    fn unsupported_gdn_shapes_are_rejected_at_planning() {
        let rejects = |edit: fn(&mut Shapes)| {
            let mut shapes = qwen();
            edit(&mut shapes);
            buffers(&shapes).is_err()
        };
        assert!(rejects(|s| s.gdn_head_width = 96));
        assert!(rejects(|s| s.gdn_head_width = 256));
        assert!(rejects(|s| s.gdn_key_heads = 5));
        assert!(rejects(|s| s.gdn_value_heads = 257));
        assert!(!rejects(|_| {}));
    }

    #[test]
    fn chunked_plans_place_scratch_only_for_multi_row_forwards() {
        let base = 1_u64 << 40;
        for rows in [2, 16, 17, 512] {
            let specs = forward_program_with(
                &qwen(),
                rows,
                false,
                Schedule::Chunked,
                GatingSchedule::Split,
            )
            .unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            let scratch = Slots::resolve(&plan, base).unwrap().gdn_chunk.unwrap();
            let state = plan.get(STATE).unwrap();
            assert_eq!(scratch.state, base + u64::try_from(state.offset).unwrap());
            assert_eq!(state.bytes, 48 * 128 * 128 * 4);
            // Live at the same template step as the recurrence outputs.
            let recurrent = specs.iter().find(|s| s.name == "gdn.rec.values").unwrap();
            for name in [STATE, COEFFICIENTS, RHS, DECAY_PRODUCTS, UPDATES] {
                let spec = specs.iter().find(|s| s.name == name).unwrap();
                assert_eq!((spec.first, spec.last), (recurrent.first, recurrent.first));
            }
        }
        for (rows, schedule) in [
            (1, Schedule::Chunked),
            (2, Schedule::Recurrent),
            (512, Schedule::Recurrent),
        ] {
            let specs = forward_program_with(&qwen(), rows, false, schedule, GatingSchedule::Split)
                .unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            assert!(plan.offset(STATE).is_none());
            assert!(Slots::resolve(&plan, base).unwrap().gdn_chunk.is_none());
        }
    }
}
