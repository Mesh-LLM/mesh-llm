//! FP8 draft K/V: Hadamard-K append and grouped FP8 attention for rows 1..=5 (eager, default stream).
//!
//! Selected by the state layout (`mtp.attention.k_scale` present), never by the environment, so
//! allocation and use cannot disagree. The graph path binds the same entries in
//! `native_draft_graph/attention.rs`.
use super::{
    driver::{Buffer, Context, Module},
    resident_attention_core::{Input, Shape},
    resident_state::ResidentState,
};
use crate::kernels::{
    attention_v2_plan::{Plan, SCALE, validate_geometry},
    kv_dtype::{grouped, grouped_warp},
    mtp_draft_fp8_kv as layout,
};
use anyhow::{Result, ensure};
use std::ffi::c_void;

const PREFIX: &str = "mtp";

pub(super) fn selected(state: &ResidentState<'_>, prefix: &str) -> bool {
    prefix == PREFIX && state.layout().region(layout::K_SCALE).is_ok()
}

/// Device addresses of the K and V planes (index 0 = K, 1 = V).
#[derive(Clone, Copy)]
pub(super) struct Planes {
    pub(super) codes: [u64; 2],
    pub(super) scales: [u64; 2],
    pub(super) status: [u64; 2],
}

pub(super) fn planes(
    state: &ResidentState<'_>,
    capacity: usize,
    kv_heads: usize,
    width: usize,
) -> Result<Planes> {
    let extent = layout::extents(capacity, kv_heads, width)?;
    Ok(Planes {
        codes: [
            state.pointer(layout::K, extent.codes)?,
            state.pointer(layout::V, extent.codes)?,
        ],
        scales: [
            state.pointer(layout::K_SCALE, extent.scales)?,
            state.pointer(layout::V_SCALE, extent.scales)?,
        ],
        status: [
            state.pointer(layout::K_STATUS, extent.status)?,
            state.pointer(layout::V_STATUS, extent.status)?,
        ],
    })
}

fn drain(context: &Context, operation: &str, error: anyhow::Error) -> anyhow::Error {
    match context.synchronize() {
        Ok(()) => error.context(format!("{operation} launch failed")),
        Err(sync) => error.context(format!(
            "{operation} launch failed; CUDA synchronization also failed: {sync:#}"
        )),
    }
}

fn launch(
    function: &super::driver::Function<'_, '_>,
    geometry: ([u32; 3], u32, u32),
    pointers: &mut [u64],
    words: &mut [u32],
    scale: Option<&mut f32>,
) -> Result<()> {
    let (grid, threads, shared) = geometry;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .collect();
    args.extend(words.iter_mut().map(|w| std::ptr::from_mut(w).cast()));
    args.extend(scale.map(|s| std::ptr::from_mut(s).cast()));
    // SAFETY: Callers pass the exact entry ABI (pointers, u32 words, optional f32) with
    // allocations that stay live until their final drain.
    unsafe { function.launch(grid, [threads, 1, 1], shared, &mut args) }
}

/// Encode the prepared BF16 K (rotated) and V rows into cache rows `past..past + rows`.
pub(super) fn append(
    context: &Context,
    module: &Module<'_>,
    kv: [&Buffer<'_>; 2],
    state: &ResidentState<'_>,
    shape: &Shape,
) -> Result<()> {
    validate_geometry(shape.query_heads, shape.kv_heads, shape.width)?;
    ensure!(
        kv[0].belongs_to(context) && kv[1].belongs_to(context) && module.belongs_to(context),
        "FP8 draft append buffers and module must belong to one CUDA context"
    );
    let planes = planes(state, shape.capacity, shape.kv_heads, shape.width)?;
    let function = module.function(grouped::APPEND[0])?;
    let mut pointers = [
        kv[0].pointer(),
        kv[1].pointer(),
        planes.codes[0],
        planes.codes[1],
        planes.scales[0],
        planes.scales[1],
        planes.status[0],
        planes.status[1],
    ];
    let mut words = [
        u32::try_from(shape.rows)?,
        u32::try_from(shape.kv_heads)?,
        u32::try_from(shape.past)?,
        u32::try_from(shape.capacity)?,
    ];
    let grid = [u32::try_from(2 * shape.rows * shape.kv_heads)?, 1, 1];
    launch(
        &function,
        (grid, grouped::APPEND_THREADS, 0),
        &mut pointers,
        &mut words,
        None,
    )
    .map_err(|error| drain(context, "FP8 draft KV append", error))
}

/// Append this chunk, then attend with the grouped FP8 partial kernel and the BF16 reduce.
pub(super) fn run<'a>(
    context: &'a Context,
    module: &Module<'_>,
    input: Input<'_, '_>,
    state: &mut ResidentState<'_>,
    shape: &Shape,
) -> Result<Buffer<'a>> {
    validate_geometry(shape.query_heads, shape.kv_heads, shape.width)?;
    let plan = Plan::new(shape.rows, shape.past, shape.capacity, shape.capacity)?;
    grouped::ensure_launch(shape.rows, shape.past, shape.capacity, plan.split_slots)?;
    ensure!(
        input.q.belongs_to(context) && module.belongs_to(context) && state.belongs_to(context),
        "FP8 draft attention inputs, state and module must belong to one CUDA context"
    );
    let query_values = shape.rows * shape.query_heads * shape.width;
    ensure!(
        input.q.len() == query_values * 2,
        "FP8 draft attention query length mismatch"
    );
    let planes = planes(state, shape.capacity, shape.kv_heads, shape.width)?;
    let existing = grouped::KERNELS[grouped::kernel_index(shape.rows, false)];
    let partial = module.function(grouped_warp::entry(
        grouped_warp::selected()?,
        shape.rows,
        false,
        existing,
    ))?;
    let shared = grouped::shared_bytes(shape.rows);
    partial.set_max_dynamic_shared(shared)?;
    // `MESH_SPECIALIZE_ATTENTION_REDUCE` (default v2, bit-identical to v1; prefill-wave2 FP8 section).
    let reduce =
        module.function(crate::kernels::candidate_checks::attention_split_reduce::kernel()?)?;
    let workspace = Buffer::new(context, plan.workspace_bytes)?;
    let output = Buffer::new(context, query_values * 2)?;
    let raw = Buffer::new(context, query_values * 4)?;
    append(context, module, [input.k, input.v], state, shape)?;

    let mut pointers = [
        input.q.pointer(),
        planes.codes[0],
        planes.codes[1],
        planes.scales[0],
        planes.scales[1],
        workspace.pointer(),
    ];
    let mut words = plan.dimensions();
    let mut scale = SCALE;
    launch(
        &partial,
        (plan.partial_grid, grouped::THREADS, shared),
        &mut pointers,
        &mut words,
        Some(&mut scale),
    )
    .map_err(|error| drain(context, "FP8 draft grouped attention", error))?;
    let mut pointers = [workspace.pointer(), output.pointer(), raw.pointer()];
    let mut words = [u32::try_from(shape.rows)?, u32::try_from(plan.split_slots)?];
    launch(
        &reduce,
        (plan.reduce_grid, 256, 0),
        &mut pointers,
        &mut words,
        None,
    )
    .map_err(|error| drain(context, "FP8 draft split reduce", error))?;
    context.synchronize_unless_pooled()?;
    Ok(output)
}
