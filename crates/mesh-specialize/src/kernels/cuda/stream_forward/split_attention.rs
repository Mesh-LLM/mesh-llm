//! Persistent opt-in split attention state. No allocations, lookup or waits in enqueue.
//!
//! `MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE` picks the key granularity of
//! verify (rows > 1) splits: `split` gives each split at least 64 keys; `fine`
//! (default) gives each split one 16-key tile, up to 85 splits, so a 5-row
//! verify step over a short context fills more of the GPU. The split partition
//! changes the online-softmax merge order; `fine` passed the 2026-10-09 verify
//! quality gate. M=1 decode keeps the 64-key splits.
use super::{
    graph_position::split_dimensions,
    layers::Step,
    ops::{Args, Enqueue, to_u32},
    program::Shapes,
};
use crate::kernels::{
    attention_v2_plan::{
        MAX_SPLITS, PARTIAL_FLOATS, Plan, QUERY_HEADS, SCALE, persistent_workspace_bytes,
        split_count, validate_geometry,
    },
    cuda::driver::{Buffer, Context, Function, Module},
};
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Value, json};

/// Owned by StreamForward alongside its stream and arena. Handles retain the
/// module borrow, and the workspace retains the same CUDA context borrow.
/// StreamForward drains every successful/failed forward before any owner drops.
pub(super) struct SplitAttention<'m, 'ctx> {
    decode: Function<'m, 'ctx>,
    verify: Function<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
    workspace: Buffer<'ctx>,
    max_rows: usize,
    capacity: usize,
    split_slots: usize,
    /// `fine` verify kernels (eager, graph position) when that schedule is set.
    fine: Option<[Function<'m, 'ctx>; 2]>,
}

pub(super) const ENV: &str = "MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE";
const FINE_KEYS: usize = 16;
const FINE_KERNELS: [&str; 2] = [
    "attention_split_fine_bf16",
    "attention_split_fine_bf16_position",
];

/// `true` for `fine`, `false` for `split` or unset.
pub(super) fn fine_requested(value: Option<&str>) -> Result<bool> {
    match value {
        Some("split") => Ok(false),
        None | Some("fine") => Ok(true),
        Some(other) => bail!("{ENV} must be split or fine (found {other:?})"),
    }
}

/// Cap on verify splits under `fine`; 85 (default) matches the decode plan, larger
/// caps add CTAs at long context and change the merge order (quality-gated).
pub(super) const MAX_SPLITS_ENV: &str = "MESH_SPECIALIZE_VERIFY_ATTENTION_MAX_SPLITS";
const DEVICE_MAX_SPLITS: usize = 512;

fn parse_max_splits(value: Option<&str>) -> Result<usize> {
    match value {
        None => Ok(MAX_SPLITS),
        Some(text) => {
            let cap: usize = text
                .parse()
                .map_err(|_| anyhow!("{MAX_SPLITS_ENV} must be an integer (found {text:?})"))?;
            ensure!(
                (1..=DEVICE_MAX_SPLITS).contains(&cap),
                "{MAX_SPLITS_ENV} must be in 1..={DEVICE_MAX_SPLITS} (found {cap})"
            );
            Ok(cap)
        }
    }
}

fn max_splits() -> usize {
    static CAP: std::sync::OnceLock<Result<usize, String>> = std::sync::OnceLock::new();
    CAP.get_or_init(|| {
        parse_max_splits(std::env::var(MAX_SPLITS_ENV).ok().as_deref()).map_err(|e| e.to_string())
    })
    .clone()
    .unwrap_or(MAX_SPLITS)
}

/// Verify split count under `fine`: one 16-key tile per split, capped by `max_splits`.
pub(super) fn fine_slots(capacity: usize) -> usize {
    fine_slots_with(capacity, max_splits())
}

fn fine_slots_with(capacity: usize, cap: usize) -> usize {
    capacity.div_ceil(FINE_KEYS).min(cap)
}

impl<'m, 'ctx> SplitAttention<'m, 'ctx> {
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        shapes: &Shapes,
        max_rows: usize,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            module.belongs_to(context),
            "stream split attention module/context mismatch"
        );
        validate_geometry(shapes.query_heads, shapes.kv_heads, shapes.attention_width)?;
        let fine_value = std::env::var(ENV).ok();
        let fine = fine_requested(fine_value.as_deref())?
            .then(|| -> Result<_> {
                Ok([
                    module.function(FINE_KERNELS[0])?,
                    module.function(FINE_KERNELS[1])?,
                ])
            })
            .transpose()?;
        let mut bytes = persistent_workspace_bytes(max_rows, capacity)?;
        if fine.is_some() {
            let floats = max_rows.min(8) * QUERY_HEADS * fine_slots(capacity) * PARTIAL_FLOATS;
            bytes = bytes.max(floats * size_of::<f32>());
        }
        let split_slots = split_count(capacity)?;
        let decode = module.function("attention_split_decode_bf16")?;
        let verify = module.function("attention_split_bf16")?;
        let reduce = module.function("attention_split_reduce_bf16")?;
        let workspace = Buffer::new(context, bytes)?;
        Ok(Self {
            decode,
            verify,
            reduce,
            workspace,
            max_rows: max_rows.min(8),
            capacity,
            split_slots,
            fine,
        })
    }

    /// Q/K/V/BF16-out/FP32-out addresses are bounded live arena/state views under
    /// Enqueue's construction contract. KV append must already be enqueued on e.
    /// ActiveStream checks each handle's context against its entered stream; new
    /// checked that the owned workspace belongs to exactly that handle context.
    pub(super) fn enqueue(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        pointers: [u64; 5],
        step: &Step,
    ) -> Result<()> {
        let plan = self.plan(step)?;
        let fine = self.fine.as_ref().filter(|_| step.rows > 1);
        // Captured decode and verify read past on device. Grid and workspace stride
        // already cover capacity for every past; inactive splits write neutral records.
        let position = e.position;
        let arguments = split_dimensions(
            Args::new().ptrs(&[
                pointers[0],
                pointers[1],
                pointers[2],
                self.workspace.pointer(),
            ]),
            plan.dimensions(),
            position.map(|p| p.past),
        );
        let partial = match (position, fine) {
            (Some(_), Some(fine)) => &fine[1],
            (None, Some(fine)) => &fine[0],
            (Some(position), None) if step.rows == 1 => &position.split_decode,
            (Some(position), None) => &position.split_rows,
            (None, None) if step.rows == 1 => &self.decode,
            (None, None) => &self.verify,
        };
        e.launch(
            partial,
            plan.partial_grid,
            [192, 1, 1],
            arguments.f32(SCALE),
        )?;
        let arguments = Args::new()
            .ptrs(&[self.workspace.pointer(), pointers[3], pointers[4]])
            .u32(to_u32(step.rows)?)
            .u32(to_u32(plan.split_slots)?);
        e.launch(&self.reduce, plan.reduce_grid, [256, 1, 1], arguments)
    }

    /// Also called before the first forward enqueue, so admission failures cannot append KV.
    pub(super) fn plan(&self, step: &Step) -> Result<Plan> {
        ensure!(
            step.rows <= self.max_rows,
            "split attention rows exceed persistent workspace"
        );
        ensure!(
            step.capacity == self.capacity,
            "split attention session capacity differs from configured workspace"
        );
        let mut plan = Plan::new(step.rows, step.past, step.capacity, self.capacity)?;
        if self.fine.is_some() && step.rows > 1 {
            plan.split_slots = fine_slots(self.capacity);
            plan.partial_grid[1] = to_u32(plan.split_slots)?;
            plan.workspace_bytes =
                step.rows * QUERY_HEADS * plan.split_slots * PARTIAL_FLOATS * size_of::<f32>();
        }
        ensure!(
            plan.workspace_bytes <= self.workspace.len(),
            "split attention workspace extent mismatch"
        );
        Ok(plan)
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        self.workspace.len()
    }

    pub(super) fn report(&self) -> Value {
        json!({"workspace_bytes":self.workspace.len(),"max_rows":self.max_rows,
            "capacity":self.capacity,"split_slots":self.split_slots,
            "kernels":["attention_split_decode_bf16","attention_split_bf16","attention_split_reduce_bf16"],
            "prefill_kernel":"causal_attention_bf16","prefill_min_rows":9,
            "position_abi":"by-value u32 eagerly; device u32 (attention_split_decode_bf16_position) under M=1 graph decode, (attention_split_bf16_position) under verify graph replay",
            "verify_schedule":if self.fine.is_some() {"fine"} else {"split"},
            "fine_kernels":FINE_KERNELS,"fine_keys_per_split":FINE_KEYS,
            "status":"unqualified model opt-in"})
    }
}

#[cfg(test)]
mod tests {
    use super::{fine_requested, fine_slots, fine_slots_with, parse_max_splits};

    #[test]
    fn fine_schedule_is_opt_in_and_rejects_junk() {
        assert!(fine_requested(None).unwrap());
        assert!(!fine_requested(Some("split")).unwrap());
        assert!(fine_requested(Some("fine")).unwrap());
        for junk in ["", "FINE", "fine ", "ninfer"] {
            assert!(fine_requested(Some(junk)).is_err());
        }
    }

    #[test]
    fn fine_slots_use_one_tile_per_split_up_to_85() {
        assert_eq!(fine_slots(16), 1);
        assert_eq!(fine_slots(17), 2);
        assert_eq!(fine_slots(576), 36);
        assert_eq!(fine_slots(1360), 85);
        assert_eq!(fine_slots(40960), 85);
    }

    #[test]
    fn max_splits_defaults_to_85_and_bounds_overrides() {
        assert_eq!(parse_max_splits(None).unwrap(), 85);
        assert_eq!(parse_max_splits(Some("340")).unwrap(), 340);
        assert!(parse_max_splits(Some("0")).is_err());
        assert!(parse_max_splits(Some("513")).is_err());
        assert!(parse_max_splits(Some("x")).is_err());
        assert_eq!(fine_slots_with(8192, 340), 340);
        assert_eq!(fine_slots_with(2048, 340), 128);
    }
}
