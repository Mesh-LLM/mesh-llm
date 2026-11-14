//! Persistent opt-in split attention state. No allocations, lookup or waits in enqueue.
//!
//! `MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE` picks the key granularity of
//! verify (rows > 1) splits: `split` gives each split at least 64 keys; `fine`
//! (default) gives each split one 16-key tile, up to 85 splits, so a 5-row
//! verify step over a short context fills more of the GPU. The split partition
//! changes the online-softmax merge order; `fine` passed the 2026-10-09 verify
//! quality gate. M=1 decode defaults to v2 with BF16 KV and v1 with FP8 KV;
//! its selector is independent of verify.
mod canonical;
mod decode;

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
    kv_dtype, verify_attention_mma as mma, verify_attention_qcache as qcache,
};
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::cell::Cell;

/// Owned by StreamForward alongside its stream and arena. Handles retain the
/// module borrow, and the workspace retains the same CUDA context borrow.
/// StreamForward drains every successful/failed forward before any owner drops.
pub(super) struct SplitAttention<'m, 'ctx> {
    decode: decode::Decode<'m, 'ctx>,
    verify: Function<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
    workspace: Buffer<'ctx>,
    max_rows: usize,
    capacity: usize,
    split_slots: usize,
    /// `fine` verify kernels (eager, graph position) when that schedule is set.
    fine: Option<[Function<'m, 'ctx>; 2]>,
    /// Lane-parallel-key replacements for `fine` (eager, graph position); set only
    /// unless `KERNEL_ENV=v1`, when the schedule is `fine`. Same grid, block and workspace.
    v2: Option<[Function<'m, 'ctx>; 2]>,
    /// Shared-query-cache replacements for `v2` (eager, graph position); set only under
    /// `MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE=on`. Launched with dynamic shared.
    qcache: Option<[Function<'m, 'ctx>; 2]>,
    /// Grouped tensor-core replacements for the fine partial (eager, graph position) at
    /// rows 2..=5; set only under `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=on`. 128-thread block.
    mma: Option<[Function<'m, 'ctx>; 2]>,
    mma_reduce: Option<Function<'m, 'ctx>>,
    /// Verify enqueues that launched the MMA partial: eager launches and graph captures,
    /// not graph replays.
    mma_enqueues: Cell<u64>,
    canonical: Option<[Function<'m, 'ctx>; 2]>,
    canonical_enqueues: Cell<usize>,
    /// Exact shared-cache replacement of `canonical` for ordinary-exact verify rows.
    canonical_shared: Option<[Function<'m, 'ctx>; 2]>,
    canonical_shared_selection: crate::kernels::canonical_target::verify_shared::Selection,
    canonical_shared_enqueues: Cell<usize>,
}

pub(super) const ENV: &str = "MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE";
/// `v2` (default since score-w37 PASS) or `v1`: which partial kernel serves fine-schedule verify (rows > 1).
pub(super) const KERNEL_ENV: &str = "MESH_SPECIALIZE_VERIFY_ATTENTION_KERNEL";
const V2_KERNELS: [&str; 2] = [
    "attention_split_fine_bf16_v2",
    "attention_split_fine_bf16_v2_position",
];

/// `true` for `v2` or unset, `false` for `v1`.
pub(super) fn v2_requested(value: Option<&str>) -> Result<bool> {
    match value {
        Some("v1") => Ok(false),
        None | Some("v2") => Ok(true),
        Some(other) => bail!("{KERNEL_ENV} must be v1 or v2 (found {other:?})"),
    }
}

fn v2_from_env() -> Result<bool> {
    static REQUESTED: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();
    REQUESTED
        .get_or_init(|| {
            v2_requested(std::env::var(KERNEL_ENV).ok().as_deref()).map_err(|e| e.to_string())
        })
        .clone()
        .map_err(|e| anyhow!(e))
}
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
    /// `vf16`: `MESH_SPECIALIZE_KV_V_FP16=on`; every resolved V reader is its FP16-V form
    /// (`kv_v_format::stream_fp16`), and a selection with none is rejected.
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        shapes: &Shapes,
        (max_rows, capacity): (usize, usize),
        vf16: bool,
    ) -> Result<Self> {
        let vf16_name = |bf16: &'static str| -> Result<&'static str> {
            if vf16 {
                crate::kernels::kv_v_format::stream_fp16::split_entry(bf16)
            } else {
                Ok(bf16)
            }
        };
        ensure!(
            module.belongs_to(context),
            "stream split attention module/context mismatch"
        );
        validate_geometry(shapes.query_heads, shapes.kv_heads, shapes.attention_width)?;
        let fine_value = std::env::var(ENV).ok();
        if crate::kernels::kv_fp8_verify_mma::from_env()?
            == crate::kernels::kv_fp8_verify_mma::Mode::On
        {
            crate::kernels::kv_fp8_verify_mma::ensure_prerequisites(
                kv_dtype::current()?,
                fine_requested(fine_value.as_deref())?,
                kv_dtype::direct_requested()?,
            )?;
        }
        let fine = fine_requested(fine_value.as_deref())?
            .then(|| -> Result<_> {
                Ok([
                    module.function(FINE_KERNELS[0])?,
                    module.function(FINE_KERNELS[1])?,
                ])
            })
            .transpose()?;
        let v2 = (fine.is_some() && v2_from_env()?)
            .then(|| -> Result<_> {
                Ok([
                    module.function(vf16_name(V2_KERNELS[0])?)?,
                    module.function(vf16_name(V2_KERNELS[1])?)?,
                ])
            })
            .transpose()?;
        let qcache_on = qcache::from_env()? == qcache::Mode::On;
        let qcache = qcache_on
            .then(|| -> Result<_> {
                qcache::ensure_prerequisites(kv_dtype::current()?, fine.is_some(), v2.is_some())?;
                let functions = [
                    module.function(qcache::KERNELS[0])?,
                    module.function(qcache::KERNELS[1])?,
                ];
                for function in &functions {
                    function.set_max_dynamic_shared(qcache::SHARED_BYTES)?;
                }
                Ok(functions)
            })
            .transpose()?;
        let mma = mma::selected(
            mma::from_env()?,
            kv_dtype::current()?,
            fine.is_some(),
            qcache_on,
        )?
        .then(|| -> Result<_> {
            Ok([
                module.function(vf16_name(mma::KERNELS[0])?)?,
                module.function(vf16_name(mma::KERNELS[1])?)?,
            ])
        })
        .transpose()?;
        let decode = decode::Decode::new(module, capacity, vf16)?;
        let mma_reduce = mma
            .as_ref()
            .map(|_| module.function(mma::MERGE))
            .transpose()?;
        let mut bytes =
            persistent_workspace_bytes(max_rows, capacity)?.max(decode.workspace_bytes());
        if fine.is_some() {
            let floats = max_rows.min(8) * QUERY_HEADS * fine_slots(capacity) * PARTIAL_FLOATS;
            bytes = bytes.max(floats * size_of::<f32>());
        }
        let split_slots = split_count(capacity)?;
        let verify = module.function("attention_split_bf16")?;
        // G-1: same ABI/grid/block and output bits; `MESH_SPECIALIZE_ATTENTION_REDUCE`.
        let reduce =
            module.function(crate::kernels::candidate_checks::attention_split_reduce::kernel()?)?;
        let workspace = Buffer::new(context, bytes)?;
        let canonical = canonical::resolve(module)?;
        let canonical_shared_selection =
            crate::kernels::canonical_target::verify_shared::attention()?;
        let canonical_shared =
            canonical::resolve_shared(module, canonical.is_some(), canonical_shared_selection)?;
        Ok(Self {
            decode,
            verify,
            reduce,
            workspace,
            max_rows: max_rows.min(8),
            capacity,
            split_slots,
            fine,
            v2,
            qcache,
            mma,
            mma_reduce,
            mma_enqueues: Cell::new(0),
            canonical,
            canonical_enqueues: Cell::new(0),
            canonical_shared,
            canonical_shared_selection,
            canonical_shared_enqueues: Cell::new(0),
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
        if e.canonical || e.verify_attention(step.rows) {
            self.enqueue_canonical(e, pointers, step)?;
            if e.verify_attention(step.rows) {
                let k = e
                    .kernels
                    .gdn_input
                    .as_ref()
                    .ok_or_else(|| anyhow!("attention kernels missing"))?;
                k.attention_enqueues[4].set(k.attention_enqueues[4].get() + 1);
            }
            return Ok(());
        }
        let plan = self.plan(step)?;
        if step.rows == 1 {
            self.decode.validate_inputs(&pointers[..3])?;
        }
        let fine = self.fine.as_ref().filter(|_| step.rows > 1);
        // v2 shares the fine grid/workspace/reduce contract and the 192-thread block.
        let fine = fine.map(|fine| self.v2.as_ref().unwrap_or(fine));
        // A captured position graph always holds the qcache entry; the executor replays
        // it only where `qcache::graph_admits`, so eager forwards below the floor take v2.
        let cached = self
            .qcache
            .as_ref()
            .filter(|_| fine.is_some() && qcache::uses(step.rows, step.past, e.position.is_some()));
        let fine = fine.map(|fine| cached.unwrap_or(fine));
        if cached.is_some() {
            ensure!(
                pointers[..3]
                    .iter()
                    .all(|pointer| pointer.is_multiple_of(16)),
                "qcache verify attention inputs must be 16-byte aligned"
            );
        }
        // The MMA entry depends only on `rows`, so a captured graph and its eager twin agree.
        let grouped = self
            .mma
            .as_ref()
            .filter(|_| fine.is_some() && mma::uses(step.rows));
        let fine = fine.map(|fine| grouped.unwrap_or(fine));
        if grouped.is_some() {
            ensure!(
                pointers[..3]
                    .iter()
                    .all(|pointer| pointer.is_multiple_of(16)),
                "MMA verify attention inputs must be 16-byte aligned"
            );
            self.mma_enqueues.set(self.mma_enqueues.get() + 1);
        }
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
            (Some(_), None) if step.rows == 1 => self.decode.partial(e),
            (Some(position), None) => &position.split_rows,
            (None, None) if step.rows == 1 => self.decode.partial(e),
            (None, None) => &self.verify,
        };
        let shared = if cached.is_some() {
            qcache::SHARED_BYTES
        } else {
            0
        };
        let threads = if grouped.is_some() { mma::THREADS } else { 192 };
        e.launch_shared(
            partial,
            [plan.partial_grid, [threads, 1, 1]],
            shared,
            arguments.f32(SCALE),
        )?;
        let arguments = Args::new()
            .ptrs(&[self.workspace.pointer(), pointers[3], pointers[4]])
            .u32(to_u32(step.rows)?)
            .u32(to_u32(plan.split_slots)?);
        let reduce = if grouped.is_some() {
            self.mma_reduce.as_ref().unwrap_or(&self.reduce)
        } else {
            &self.reduce
        };
        e.launch(reduce, plan.reduce_grid, [256, 1, 1], arguments)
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
        let mut plan = if step.rows == 1 {
            self.decode.plan(step)?
        } else {
            Plan::new(step.rows, step.past, step.capacity, self.capacity)?
        };
        if self.fine.is_some() && step.rows > 1 {
            plan.split_slots = if self.mma.is_some() && mma::uses(step.rows) {
                mma::slots(self.capacity)
            } else {
                fine_slots(self.capacity)
            };
            plan.partial_grid[1] = to_u32(plan.split_slots)?;
            plan.workspace_bytes =
                step.rows * QUERY_HEADS * plan.split_slots * PARTIAL_FLOATS * size_of::<f32>();
        }
        ensure!(
            plan.workspace_bytes <= self.workspace.len(),
            "split attention workspace extent mismatch"
        );
        if self.qcache.is_some() && qcache::uses(step.rows, step.past, false) {
            qcache::ensure_launch(step.rows, step.past, step.capacity, plan.split_slots)?;
        }
        if self.mma.is_some() && self.fine.is_some() && mma::uses(step.rows) {
            mma::ensure_launch(step.rows, step.past, step.capacity, plan.split_slots)?;
        }
        Ok(plan)
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        self.workspace.len()
    }

    /// M=1 runs the v2 decode partial (the only decode reader with an FP16-V form).
    pub(super) fn vf16_decode(&self) -> bool {
        self.decode.is_v2()
    }

    /// Rows 2..=8 run the fine v2 partial (and the MMA partial at rows 2..=5 if selected).
    pub(super) fn vf16_verify(&self) -> bool {
        self.fine.is_some() && self.v2.is_some()
    }

    pub(super) fn qcache_selected(&self) -> bool {
        self.qcache.is_some()
    }

    /// The canonical lift (ordinary-exact verify) reads BF16 V.
    pub(super) fn canonical_selected(&self) -> bool {
        self.canonical.is_some()
    }

    /// Whether a verify forward may replay the graph captured with this partial kernel.
    pub(super) fn graph_admits(&self, rows: usize, past: usize) -> bool {
        self.qcache.is_none() || qcache::graph_admits(rows, past)
    }

    pub(super) fn report(&self) -> Value {
        json!({"workspace_bytes":self.workspace.len(),"max_rows":self.max_rows,
            "canonical_enqueues":self.canonical_enqueues.get(),
            "canonical_shared":canonical::shared_report(
                self.canonical_shared_selection,
                self.canonical_shared.is_some(),
                self.canonical_shared_enqueues.get(),
            ),
            "capacity":self.capacity,"split_slots":self.split_slots,
            "decode": self.decode.report(),
            "baseline_kernels":["attention_split_decode_bf16","attention_split_bf16","attention_split_reduce_bf16"],
            "reduce":{"env":crate::kernels::candidate_checks::attention_split_reduce::ENV,
                "kernel":crate::kernels::candidate_checks::attention_split_reduce::kernel().unwrap_or("invalid"),
                "class":"EXACT (G-1); v2 builds the softmax weights once per CTA"},
            "prefill_kernel":"causal_attention_bf16","prefill_min_rows":9,
            "position_abi":"by-value u32 eagerly; device u32 with the selected decode entry under M=1 graph decode and the selected verify entry under verify graph replay",
            "verify_schedule":if self.fine.is_some() {"fine"} else {"split"},
            "fine_kernels":FINE_KERNELS,"fine_keys_per_split":FINE_KEYS,
            "verify_attention_kernel":if self.mma.is_some() {"grouped_mma_v2"} else if self.qcache.is_some() {"v2_qcache"} else if self.v2.is_some() {"v2"} else {"v1"},
            "v2_kernels":V2_KERNELS,
            "verify_attention_mma":{"env":mma::ENV,"selected":self.mma.is_some(),
                "kernels":mma::KERNELS,"rows":[mma::MIN_ROWS,mma::MAX_ROWS],
                "merge":mma::MERGE,"arithmetic":"CHANGED",
                "split_target":mma::SPLIT_TARGET,"split_slots":mma::slots(self.capacity),
                "split_policy":"max(64, ceil(ceil(live/85)/32)*32); target pinned to RTX 5090",
                "probabilities":"BF16 high+low; V remains BF16",
                "threads":mma::THREADS,"dispatch_count":self.mma_enqueues.get(),
                "dispatch_count_scope":"enqueues that launched or captured the MMA partial; graph replays are not counted",
                "other_rows":"keep the selected v2/v1 partial"},
            "verify_attention_qcache":{"env":qcache::ENV,
                "selected":self.qcache.is_some(),"kernels":qcache::KERNELS,
                "min_past":qcache::MIN_PAST,"dynamic_shared_bytes":qcache::SHARED_BYTES,
                "graph":"replay only at past >= min_past; shorter forwards run eagerly on v2"},
            "status":"unqualified model opt-in"})
    }
}

#[cfg(test)]
mod tests {
    use super::{fine_requested, fine_slots, fine_slots_with, parse_max_splits, v2_requested};

    #[test]
    fn verify_kernel_defaults_to_v2_and_rejects_junk() {
        assert!(v2_requested(None).unwrap());
        assert!(!v2_requested(Some("v1")).unwrap());
        assert!(v2_requested(Some("v2")).unwrap());
        for junk in ["", "V2", "v2 ", "v3", "on"] {
            assert!(v2_requested(Some(junk)).is_err());
        }
    }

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
