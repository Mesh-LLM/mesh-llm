//! Direct FP8 KV attention for M=1 decode and 2..=8-row verify, graph-compatible.
//!
//! Append quantizes the prepared BF16 K/V rows straight into the persistent E4M3FN code
//! planes (`attention_kv_append_fp8[_position]`); attention then reads codes and FP16
//! scales in the split-KV partial kernels (`attention_split_*_fp8[_position]`), which
//! dequantize into the shared tile exactly as the stage-1 decode kernel does, and the
//! split reduce selected by `MESH_SPECIALIZE_ATTENTION_REDUCE` merges the partials. No BF16 prefix scratch
//! is written or read. Under graph capture the row position is a device u32 (the same
//! one the BF16 graph path uses); grids and the split workspace are fixed for every past.

mod verify;

use super::{
    super::{
        graph_position::{past_argument, split_dimensions},
        layers::Step,
        ops::{Args, Enqueue, to_u32},
        program::Shapes,
        split_attention::{ENV as FINE_ENV, fine_requested, fine_slots},
    },
    Binding,
};
use crate::kernels::{
    attention_v2_plan::{
        PARTIAL_FLOATS, Plan, QUERY_HEADS, SCALE, persistent_workspace_bytes, validate_geometry,
    },
    cuda::driver::{Buffer, Context, Function, Module},
    kv_dtype::grouped,
    kv_dtype::{self, DIRECT_APPEND_KERNELS, DIRECT_MAX_ROWS},
    kv_fp8_verify_mma as mma, kv_fp8_verify_v2 as v2,
};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::cell::Cell;

const APPEND_THREADS: u32 = 256;
const SPLIT_THREADS: u32 = 192;

impl Binding<'_, '_> {
    /// Tiled prompt ABI order: K codes, V codes, K scales, V scales.
    pub(in super::super) fn prompt_planes(&self) -> [u64; 4] {
        [
            self.key.codes,
            self.value.codes,
            self.key.scales,
            self.value.scales,
        ]
    }
}

/// Owned by `StreamForward`; present only when `kv_dtype::direct_active` holds.
pub(in super::super) struct Direct<'m, 'ctx> {
    append: [Function<'m, 'ctx>; 2],
    split: [Function<'m, 'ctx>; 6],
    split_names: [&'static str; 6],
    hw: bool,
    verify: verify::Verify<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
    /// `MESH_SPECIALIZE_ATTENTION_REDUCE` entry (default v2, bit-identical to v1).
    reduce_kernel: &'static str,
    workspace: Buffer<'ctx>,
    max_rows: usize,
    capacity: usize,
    fine: bool,
    launches: Cell<usize>,
    mma: Option<[Function<'m, 'ctx>; 2]>,
    mma_enqueues: Cell<u64>,
    grouped: Option<[Function<'m, 'ctx>; 4]>,
    grouped_enqueues: Cell<u64>,
    /// Verify v2 partial pair and its natural merge; present only under `KV_FP8_VERIFY_V2=on`.
    verify_v2: Option<([Function<'m, 'ctx>; 2], Function<'m, 'ctx>)>,
    verify_v2_enqueues: Cell<u64>,
    verify_vector: Option<&'static [&'static str; 2]>,
    canonical: Option<[Function<'m, 'ctx>; 2]>,
    canonical_enqueues: Cell<usize>,
}

fn resolve<'m, 'ctx, const N: usize>(
    module: &'m Module<'ctx>,
    names: &[&str; N],
) -> Result<[Function<'m, 'ctx>; N]> {
    names
        .iter()
        .map(|name| module.function(name))
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow!("direct FP8 KV kernel table has the wrong length"))
}

/// Index into `DIRECT_SPLIT_KERNELS` (and its `_HW` twin): decode, verify, fine, then device-position forms.
fn split_index(positional: bool, rows: usize, fine: bool) -> usize {
    let variant = if fine { 2 } else { usize::from(rows != 1) };
    variant + if positional { 3 } else { 0 }
}

impl<'m, 'ctx> Direct<'m, 'ctx> {
    /// `limits` is `(max_rows, capacity)` of the executor.
    pub(in super::super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        shapes: &Shapes,
        (max_rows, capacity): (usize, usize),
    ) -> Result<Self> {
        ensure!(
            module.belongs_to(context),
            "direct FP8 KV module/context mismatch"
        );
        validate_geometry(shapes.query_heads, shapes.kv_heads, shapes.attention_width)?;
        let fine = fine_requested(std::env::var(FINE_ENV).ok().as_deref())?;
        let hw = kv_dtype::hw_decode()?;
        let split_names = kv_dtype::direct_split_kernels()?;
        let grouped = (grouped::from_env()? == grouped::Mode::On)
            .then(|| {
                let functions = resolve(module, &grouped::KERNELS)?;
                for (index, function) in functions.iter().enumerate() {
                    function.set_max_dynamic_shared(grouped::shared_bytes(if index >= 2 {
                        1
                    } else {
                        5
                    }))?;
                }
                Ok::<_, anyhow::Error>(functions)
            })
            .transpose()?;
        let vector = v2::vector_from_env()?
            .then(v2::vector_kernels)
            .transpose()?;
        let reduce_kernel = crate::kernels::candidate_checks::attention_split_reduce::kernel()?;
        let verify_v2 = (v2::from_env()? == v2::Mode::On)
            .then(|| {
                v2::ensure_prerequisites(grouped.is_some(), mma::from_env()? == mma::Mode::On)?;
                let partial = resolve(module, vector.unwrap_or(&v2::KERNELS))?;
                for function in &partial {
                    function.set_max_dynamic_shared(v2::shared_bytes())?;
                }
                Ok::<_, anyhow::Error>((partial, module.function(v2::MERGE)?))
            })
            .transpose()?;
        let verify = verify::Verify::new(module, fine, hw)?;
        let mma = (mma::from_env()? == mma::Mode::On)
            .then(|| {
                mma::ensure_prerequisites(kv_dtype::current()?, fine, true)?;
                resolve(module, &mma::kernels(hw))
            })
            .transpose()?;
        let rows = max_rows.min(DIRECT_MAX_ROWS);
        let canonical = (crate::kernels::canonical_target::enabled()?
            || crate::kernels::canonical_target::verify_attention_enabled()?)
        .then(|| {
            ensure!(
                grouped.is_some(),
                "canonical target requires grouped FP8 decode"
            );
            let functions = resolve(module, &crate::kernels::canonical_fp8_attention::ENTRIES)?;
            for function in &functions {
                function.set_max_dynamic_shared(
                    crate::kernels::canonical_fp8_attention::SHARED_BYTES,
                )?;
            }
            Ok::<_, anyhow::Error>(functions)
        })
        .transpose()?;
        let mut bytes = persistent_workspace_bytes(rows, capacity)?;
        if fine {
            let floats = rows * QUERY_HEADS * fine_slots(capacity) * PARTIAL_FLOATS;
            bytes = bytes.max(floats * size_of::<f32>());
        }
        Ok(Self {
            append: resolve(
                module,
                if grouped.is_some() {
                    &grouped::APPEND
                } else {
                    &DIRECT_APPEND_KERNELS
                },
            )?,
            split: resolve(module, &split_names)?,
            split_names,
            hw,
            verify,
            reduce: module.function(reduce_kernel)?,
            reduce_kernel,
            workspace: Buffer::new_tagged(
                context,
                bytes,
                crate::kernels::driver_memory::Category::Arena,
            )?,
            max_rows: rows,
            capacity,
            fine,
            launches: Cell::new(0),
            mma,
            mma_enqueues: Cell::new(0),
            grouped,
            grouped_enqueues: Cell::new(0),
            verify_v2,
            verify_v2_enqueues: Cell::new(0),
            verify_vector: vector,
            canonical,
            canonical_enqueues: Cell::new(0),
        })
    }

    /// Whether a forward of `rows` rows takes the direct path (else stage 1 applies).
    pub(in super::super) fn admits(&self, rows: usize) -> bool {
        (1..=self.max_rows).contains(&rows) && (self.grouped.is_none() || grouped::uses(rows))
    }

    pub(in super::super) fn validate_input(&self, q: u64, step: &Step) -> Result<()> {
        self.verify.validate_input(q, step.rows, step.past)
    }

    pub(in super::super) fn graph_admits(&self, step: &Step) -> bool {
        if self.grouped.is_some() && grouped::uses(step.rows) {
            return true;
        }
        if self.mma.is_some() && mma::uses(step.rows) {
            return true;
        }
        self.verify.graph_admits(step.rows, step.past)
    }

    pub(in super::super) fn capture_past(&self, rows: usize, past: usize) -> usize {
        if self.grouped.is_some() && grouped::uses(rows) {
            return past;
        }
        if self.mma.is_some() && mma::uses(rows) {
            return past;
        }
        self.verify.capture_past(rows, past)
    }

    /// Same partition as `SplitAttention::plan`: grids and workspace cover every past.
    /// Also called before the first enqueue, so admission failures cannot append KV.
    pub(in super::super) fn plan(&self, step: &Step) -> Result<Plan> {
        ensure!(
            self.admits(step.rows),
            "direct FP8 KV rows exceed the persistent workspace"
        );
        ensure!(
            step.capacity == self.capacity,
            "direct FP8 KV session capacity differs from the configured workspace"
        );
        let mut plan = Plan::new(step.rows, step.past, step.capacity, self.capacity)?;
        if self.fine && step.rows > 1 {
            plan.split_slots = fine_slots(self.capacity);
            plan.partial_grid[1] = to_u32(plan.split_slots)?;
            plan.workspace_bytes =
                step.rows * QUERY_HEADS * plan.split_slots * PARTIAL_FLOATS * size_of::<f32>();
        }
        if self.verify_v2.is_some() && v2::uses(step.rows) {
            plan.split_slots = v2::slots(self.capacity, v2::SM_COUNT);
            plan.partial_grid[1] = to_u32(plan.split_slots)?;
            plan.workspace_bytes =
                step.rows * QUERY_HEADS * plan.split_slots * PARTIAL_FLOATS * size_of::<f32>();
        }
        ensure!(
            plan.workspace_bytes <= self.workspace.len(),
            "direct FP8 KV workspace extent mismatch"
        );
        Ok(plan)
    }

    /// Quantize `[k_prepared, v]` BF16 rows into cache rows `[past, past + rows)`.
    /// `Binding` already extent-checked every plane against the session capacity.
    pub(in super::super) fn append(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        binding: &Binding<'_, '_>,
        sources: [u64; 2],
        step: &Step,
    ) -> Result<()> {
        self.plan(step)?;
        let kv_heads = binding.kv.kv_heads;
        let args = Args::new()
            .ptrs(&sources)
            .ptrs(&[binding.key.codes, binding.value.codes])
            .ptrs(&[binding.key.scales, binding.value.scales])
            .ptrs(&[binding.key.status, binding.value.status])
            .u32(to_u32(step.rows)?)
            .u32(to_u32(kv_heads)?);
        let args = past_argument(args, e.position.map(|p| p.past), to_u32(step.past)?)
            .u32(to_u32(step.capacity)?);
        let function = &self.append[usize::from(e.position.is_some())];
        let grid = to_u32(2 * step.rows * kv_heads)?;
        let threads = if self.grouped.is_some() {
            grouped::APPEND_THREADS
        } else {
            APPEND_THREADS
        };
        e.launch(function, [grid, 1, 1], [threads, 1, 1], args)?;
        self.launches.set(self.launches.get().saturating_add(1));
        Ok(())
    }

    /// `pointers` is `[q_prepared, out_bf16, out_f32]`; the append must already be enqueued.
    pub(in super::super) fn attend(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        binding: &Binding<'_, '_>,
        pointers: [u64; 3],
        step: &Step,
    ) -> Result<()> {
        if e.canonical || e.verify_attention(step.rows) {
            self.attend_canonical(e, binding, pointers, step)?;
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
        self.validate_input(pointers[0], step)?;
        let fp8_grouped = self.grouped.as_ref();
        let verify_v2 = self.verify_v2.as_ref().filter(|_| v2::uses(step.rows));
        if verify_v2.is_some() {
            v2::ensure_launch(step.rows, step.past, step.capacity, plan.split_slots)?;
        }
        let grouped = self.mma.as_ref().filter(|_| mma::uses(step.rows));
        if fp8_grouped.is_some() {
            grouped::ensure_launch(step.rows, step.past, step.capacity, plan.split_slots)?;
        } else if grouped.is_some() {
            mma::ensure_launch(step.rows, step.past, step.capacity, plan.split_slots)?;
            ensure!(
                pointers[0].is_multiple_of(16),
                "FP8 MMA Q must be 16-byte aligned"
            );
        }
        let fine = self.fine && step.rows > 1;
        let position = e.position;
        let planes = [
            pointers[0],
            binding.key.codes,
            binding.value.codes,
            binding.key.scales,
            binding.value.scales,
            self.workspace.pointer(),
        ];
        let args = split_dimensions(
            Args::new().ptrs(&planes),
            plan.dimensions(),
            position.map(|p| p.past),
        );
        let selected = self
            .verify
            .partial(step.rows, step.past, position.is_some())?;
        let function = verify_v2
            .map(|(partial, _)| &partial[usize::from(position.is_some())])
            .or_else(|| {
                fp8_grouped
                    .map(|handles| &handles[grouped::kernel_index(step.rows, position.is_some())])
            })
            .or_else(|| grouped.map(|handles| &handles[usize::from(position.is_some())]))
            .or(selected)
            .unwrap_or(&self.split[split_index(position.is_some(), step.rows, fine)]);
        let threads = if verify_v2.is_some() {
            v2::THREADS
        } else if fp8_grouped.is_some() {
            grouped::THREADS
        } else if grouped.is_some() {
            mma::THREADS
        } else {
            SPLIT_THREADS
        };
        let shared = if verify_v2.is_some() {
            v2::shared_bytes()
        } else if fp8_grouped.is_some() {
            grouped::shared_bytes(step.rows)
        } else {
            0
        };
        e.launch_shared(
            function,
            [plan.partial_grid, [threads, 1, 1]],
            shared,
            args.f32(SCALE),
        )?;
        if verify_v2.is_some() {
            self.verify_v2_enqueues
                .set(self.verify_v2_enqueues.get().saturating_add(1));
        } else if fp8_grouped.is_some() {
            self.grouped_enqueues
                .set(self.grouped_enqueues.get().saturating_add(1));
        } else if grouped.is_some() {
            self.mma_enqueues
                .set(self.mma_enqueues.get().saturating_add(1));
        } else if selected.is_some() {
            self.verify.record_selected();
        }
        let reduce = Args::new()
            .ptrs(&[self.workspace.pointer(), pointers[1], pointers[2]])
            .u32(to_u32(step.rows)?)
            .u32(to_u32(plan.split_slots)?);
        let merge = verify_v2.map_or(&self.reduce, |(_, merge)| merge);
        e.launch(merge, plan.reduce_grid, [256, 1, 1], reduce)?;
        self.launches.set(self.launches.get().saturating_add(2));
        Ok(())
    }

    fn attend_canonical(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        binding: &Binding<'_, '_>,
        pointers: [u64; 3],
        step: &Step,
    ) -> Result<()> {
        let ordinary = Plan::new(1, step.past, step.capacity, self.capacity)?;
        let plan = crate::kernels::canonical_fp8_attention::Plan::new(
            step.rows,
            step.past,
            step.capacity,
            ordinary.split_slots,
        )?;
        ensure!(
            plan.partial_floats() * 4 <= self.workspace.len(),
            "canonical attention workspace too small"
        );
        let functions = self
            .canonical
            .as_ref()
            .ok_or_else(|| anyhow!("canonical attention unresolved"))?;
        let args = Args::new().ptrs(&[
            pointers[0],
            binding.key.codes,
            binding.value.codes,
            binding.key.scales,
            binding.value.scales,
            self.workspace.pointer(),
        ]);
        let args = split_dimensions(
            args,
            [
                to_u32(step.rows)?,
                24,
                4,
                256,
                to_u32(step.past)?,
                to_u32(step.capacity)?,
                to_u32(plan.slots)?,
            ],
            e.position.map(|p| p.past),
        );
        e.launch_shared(
            &functions[usize::from(e.position.is_some())],
            [plan.grid()?, [256, 1, 1]],
            crate::kernels::canonical_fp8_attention::SHARED_BYTES,
            args.f32(SCALE),
        )?;
        e.launch(
            &self.reduce,
            [to_u32(step.rows * 24)?, 1, 1],
            [256, 1, 1],
            Args::new()
                .ptrs(&[self.workspace.pointer(), pointers[1], pointers[2]])
                .u32(to_u32(step.rows)?)
                .u32(to_u32(plan.slots)?),
        )?;
        self.launches.set(self.launches.get().saturating_add(2));
        self.canonical_enqueues
            .set(self.canonical_enqueues.get() + 1);
        Ok(())
    }

    pub(in super::super) fn launches(&self) -> usize {
        self.launches.get()
    }

    pub(in super::super) fn report(&self) -> Value {
        json!({
            "env": kv_dtype::DIRECT_ENV,
            "canonical_enqueues":self.canonical_enqueues.get(),
            "append_kernels": DIRECT_APPEND_KERNELS,
            "split_kernels": self.split_names,
            "hw_decode": {"env": kv_dtype::HW_DECODE_ENV, "on": self.hw},
            "verify_kernel": self.verify.report(),
            "kv_fp8_grouped": {
                "env": grouped::ENV, "selected": self.grouped.is_some(),
                "kernels": grouped::KERNELS, "dispatch_count": self.grouped_enqueues.get(),
                "cache": "Hadamard K, unrotated V; FP8 QK and FP16 PV",
                "class": "CHANGED", "default": "on when direct FP8 split-decode is enabled"
            },
            "kv_fp8_verify_v2": {
                "env": v2::ENV, "selected": self.verify_v2.is_some(),
                "kernels": v2::KERNELS, "merge": v2::MERGE,
                "dispatch_count": self.verify_v2_enqueues.get(),
                "class": "CHANGED", "default": "on when grouped and verify MMA are enabled"
            },
            "kv_fp8_verify_vector": {
                "env": v2::VECTOR_ENV,
                "selected": self.verify_vector.is_some(),
                "kernels": self.verify_vector.unwrap_or(&v2::VECTOR_KERNELS), "merge": v2::MERGE,
                "hoist_env": v2::HOIST_ENV,
                "class": "EXACT", "default": "on when verify v2 is enabled"
            },
            "kv_fp8_verify_mma": {
                "env": mma::ENV, "selected": self.mma.is_some(),
                "kernels": mma::kernels(self.hw), "rows": [mma::MIN_ROWS, mma::MAX_ROWS],
                "threads": mma::THREADS, "dispatch_count": self.mma_enqueues.get(),
                "dispatch_count_scope": "host enqueues including capture, excluding graph replays"
            },
            "reduce_kernel": self.reduce_kernel,
            "rows": format!("1..={}; larger chunks use stage 1", self.max_rows),
            "verify_schedule": if self.fine { "fine" } else { "split" },
            "workspace_bytes": self.workspace.len(),
            "dequant": "E4M3FN code * FP16 scale in FP32, rounded to BF16, into the shared tile; equals stage-1 decode",
            "position_abi": "device u32 under graph capture; by-value u32 eagerly",
            "launch_counts_are": "host enqueue counts of GPU launches (append 1, attend 2)",
            "status": "unqualified opt-in; no Hadamard rotation",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::split_index;
    use crate::kernels::kv_dtype::DIRECT_SPLIT_KERNELS;

    #[test]
    fn split_index_matches_kernel_table_order() {
        let name =
            |positional, rows, fine| DIRECT_SPLIT_KERNELS[split_index(positional, rows, fine)];
        assert_eq!(name(false, 1, false), "attention_split_decode_fp8");
        assert_eq!(name(false, 5, false), "attention_split_fp8");
        assert_eq!(name(false, 5, true), "attention_split_fine_fp8");
        assert_eq!(name(true, 1, false), "attention_split_decode_fp8_position");
        assert_eq!(name(true, 5, false), "attention_split_fp8_position");
        assert_eq!(name(true, 5, true), "attention_split_fine_fp8_position");
    }

    #[test]
    fn canonical_fp8_existing_abi_keeps_planes_position_and_ordinary_stride() {
        use super::{Args, Plan, split_dimensions};
        use crate::kernels::canonical_fp8_attention::{Plan as Canonical, SHARED_BYTES};
        for rows in 2..=5 {
            let ordinary = Plan::new(1, 126, 2048, 2048).unwrap();
            let lift = Canonical::new(rows, 126, 2048, ordinary.split_slots).unwrap();
            assert_eq!(lift.slots, ordinary.split_slots);
            assert_eq!(
                lift.grid().unwrap(),
                [
                    4,
                    u32::try_from(lift.slots).unwrap(),
                    u32::try_from(rows).unwrap()
                ]
            );
            assert_eq!(lift.active(0), 1);
            assert_eq!(lift.active(2.min(rows - 1)), if rows == 2 { 1 } else { 2 });
            let dims = [
                u32::try_from(rows).unwrap(),
                24,
                4,
                256,
                126,
                2048,
                u32::try_from(lift.slots).unwrap(),
            ];
            // Q, K codes, V codes, K scales, V scales, partial workspace.
            let pointers = [1, 2, 3, 4, 5, 6];
            let eager = split_dimensions(Args::new().ptrs(&pointers), dims, None).f32(0.0625);
            let positional =
                split_dimensions(Args::new().ptrs(&pointers), dims, Some(0x1000)).f32(0.0625);
            assert_eq!(&eager.words()[..6], &pointers);
            assert_eq!(&positional.words()[..6], &pointers);
            assert_eq!(&eager.words()[6..13], &dims.map(u64::from));
            assert_eq!(
                &positional.words()[6..13],
                &[
                    0x1000,
                    u64::try_from(rows).unwrap(),
                    24,
                    4,
                    256,
                    2048,
                    u64::try_from(lift.slots).unwrap()
                ]
            );
            assert_eq!(eager.words()[13], u64::from(0.0625_f32.to_bits()));
            assert_eq!(positional.words()[13], eager.words()[13]);
        }
        assert_eq!(SHARED_BYTES, 40320);
    }
}
