//! Default NInfer prompt attention (`MESH_SPECIALIZE_PROMPT_ATTENTION=ninfer`) for
//! stream forwards above the split-decode row range. No workspace; one launch.
use super::{
    layers::Step,
    ops::{Args, Enqueue, to_u32},
    prefill_dispatch_table,
    program::Shapes,
    prompt_attention_schedule::{self as schedule, Schedule},
    prompt_attention_tiled_schedule as tiled_schedule,
};
use crate::kernels::kv_fp8_prompt_direct as fp8;
use crate::kernels::kv_fp8_prompt_mma as mma;
use crate::kernels::kv_fp8_prompt_mma_v2 as mma_v2;
use crate::kernels::kv_fp8_prompt_mma_v3 as mma_v3;
use crate::kernels::prefill_attn_split_loop as split_loop;
use crate::kernels::prefill_attn_vector_io as vio;
use crate::kernels::{
    cuda::driver::{Function, Module},
    kv_v_format::{CacheAccess, Reader, SessionVFormat},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::cell::Cell;

/// Q, K and V tiles: three swizzled [64, 256] two-byte tiles.
pub(in crate::kernels::cuda) const SHARED_BYTES: u32 = 3 * 64 * 256 * 2;
pub(in crate::kernels::cuda) const BLOCK: [u32; 3] = [128, 1, 1];
const TILE_ROWS: usize = 64;
const MAX_ROWS: usize = 2048;
pub(super) const MAX_CAPACITY: usize = 262_144;

/// Grid `[ceil(rows / 64), 24, 1]`.
pub(in crate::kernels::cuda) fn grid(rows: usize) -> Result<[u32; 3]> {
    Ok([to_u32(rows.div_ceil(TILE_ROWS))?, 24, 1])
}

/// Host admission mirroring the kernel's `valid_launch`; rejects before KV append.
pub(super) fn validate(rows: usize, past: usize, capacity: usize) -> Result<()> {
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "prompt attention rows must be in 1..={MAX_ROWS}"
    );
    ensure!(
        (1..=MAX_CAPACITY).contains(&capacity),
        "prompt attention capacity must be in 1..={MAX_CAPACITY}"
    );
    ensure!(
        past.checked_add(rows).is_some_and(|end| end <= capacity),
        "prompt attention chunk exceeds cache capacity"
    );
    Ok(())
}

/// `MESH_SPECIALIZE_PROMPT_ATTENTION_RAW`: `on` also stores the FP32 output
/// plane; `off` (default, token-identical in w27) passes null because no stream reader consumes `attn.o.raw`.
pub(super) const RAW_ENV: &str = "MESH_SPECIALIZE_PROMPT_ATTENTION_RAW";

fn parse_raw(value: Option<&str>) -> Result<bool> {
    match value {
        Some("on") => Ok(true),
        None | Some("off") => Ok(false),
        Some(other) => anyhow::bail!("{RAW_ENV} must be on or off, got {other:?}"),
    }
}

/// `MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE`: `on` (default) launches
/// the pipelined schedule, refined by tiled attention by default (same ABI, grid, block and shared bytes; token-identical,
/// +1.1% pg19-8k prefill in w30); `off` keeps `attention_prompt_bf16`.
pub(super) const PIPELINE_ENV: &str = "MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE";

fn parse_pipeline(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => anyhow::bail!("{PIPELINE_ENV} must be on or off, got {other:?}"),
    }
}

/// Which BF16 prompt kernel a session launches. `Tiled` is the default and
/// refines the pipelined schedule, so it is only admitted with `pipeline` on.
/// `MESH_SPECIALIZE_KV_V_FP16=on` binds only `attention_prompt_bf16_tiled_vf16`.
fn reader(pipeline: bool, tiled: bool) -> Result<Reader> {
    if crate::kernels::kv_v_format::stream_fp16::selected()? {
        ensure!(
            tiled && pipeline,
            "{}=on requires the tiled prompt attention (its FP16-V form)",
            crate::kernels::kv_v_format::stream_fp16::ENV
        );
        return Ok(Reader::PromptTiledVf16);
    }
    match (tiled, pipeline) {
        (true, true) => Ok(Reader::PromptTiledBf16),
        (true, false) => anyhow::bail!(
            "{}=on conflicts with {PIPELINE_ENV}=off: the tiled kernel replaces the pipelined one",
            tiled_schedule::ENV
        ),
        (false, true) => Ok(Reader::PromptPipelinedBf16),
        (false, false) => Ok(Reader::PromptBf16),
    }
}

pub(super) struct PromptAttention<'m, 'ctx> {
    mma: Option<[Function<'m, 'ctx>; 2]>,
    mma_v2: bool,
    mma_v3: bool,
    vio_mode: vio::Mode,
    vio: bool,
    mma_split: Option<Function<'m, 'ctx>>,
    split_loop: split_loop::Mode,
    split_loop_min_keys: usize,
    mma_enqueues: Cell<[u64; 2]>,
    function: Function<'m, 'ctx>,
    scale: f32,
    raw: bool,
    pipeline: bool,
    tiled: bool,
    tiled_choice: tiled_schedule::Schedule,
    kernel: &'static str,
    fp8: Option<Function<'m, 'ctx>>,
    fp8_enqueues: Cell<u64>,
}

impl<'m, 'ctx> PromptAttention<'m, 'ctx> {
    /// Resolve the handle and raise its dynamic shared limit once, when selected.
    pub(super) fn new(
        module: &'m Module<'ctx>,
        shapes: &Shapes,
        v_format: &SessionVFormat,
    ) -> Result<Option<Self>> {
        let tiled_choice = tiled_schedule::current()?;
        let prompt_schedule = schedule::current()?;
        let fp8_selected = fp8::from_env()? == fp8::Mode::On;
        let mma_selected = mma::from_env()? == mma::Mode::On;
        let mma_v2 = mma_v2::from_env()?;
        let mma_v3 = mma_v3::from_env()?;
        if mma_v3 {
            mma_v3::ensure_prerequisites(mma_selected)?;
        }
        let vio_mode = vio::current()?;
        let vio = vio_mode.resolve(mma_v3)?;
        let split_loop = split_loop::current()?.resolve(vio)?;
        // V3 supersedes V2 but shares its split count, grid, block and shared ABI.
        let mma_v2 = mma_v2 || mma_v3;
        if mma_v2 {
            mma_v2::ensure_prerequisites(mma_selected)?;
        }
        if mma_selected {
            mma::ensure_prerequisites(
                crate::kernels::kv_dtype::current()?,
                crate::kernels::kv_dtype::grouped::from_env()?
                    == crate::kernels::kv_dtype::grouped::Mode::On,
                fp8_selected,
                prompt_schedule == Schedule::Ninfer,
            )?;
        }
        if prompt_schedule != Schedule::Ninfer {
            if fp8_selected {
                fp8::ensure_prerequisites(crate::kernels::kv_dtype::current()?, false)?;
            }
            tiled_choice.resolve(prompt_schedule, false)?;
            return Ok(None);
        }
        ensure!(
            (shapes.query_heads, shapes.kv_heads, shapes.attention_width) == (24, 4, 256),
            "{}=ninfer requires 24 query heads, 4 KV heads and width 256",
            schedule::ENV
        );
        let raw = parse_raw(std::env::var(RAW_ENV).ok().as_deref())?;
        let pipeline = parse_pipeline(std::env::var(PIPELINE_ENV).ok().as_deref())?;
        let tiled = tiled_choice.resolve(prompt_schedule, pipeline)?;
        let mma = if mma_selected {
            mma::ensure_prerequisites(
                crate::kernels::kv_dtype::current()?,
                true,
                fp8_selected,
                tiled,
            )?;
            let (kernel, merge, shared) = if mma_v2 {
                (mma_v2::KERNEL, mma_v2::MERGE, mma_v2::SHARED)
            } else {
                (mma::KERNEL, mma::MERGE, mma::SHARED)
            };
            let partial = module.function(kernel)?;
            let (kernel, merge, shared) =
                vio::entries(vio, mma_v3::entries(mma_v3, (kernel, merge, shared)));
            let partial = if mma_v3 {
                module.function(kernel)?
            } else {
                partial
            };
            partial.set_max_dynamic_shared(shared)?;
            Some([partial, module.function(merge)?])
        } else {
            None
        };
        let mma_split = if split_loop == split_loop::Mode::Off {
            None
        } else {
            let function = module.function(split_loop::KERNEL)?;
            function.set_max_dynamic_shared(mma_v3::SHARED)?;
            Some(function)
        };
        let split_loop_min_keys = if split_loop == split_loop::Mode::Auto {
            prefill_dispatch_table::current()?.fp8_prompt_split_loop_min_keys
        } else {
            0
        };
        let kernel = v_format.entry(CacheAccess::Read(reader(pipeline, tiled)?))?;
        let function = module.function(kernel)?;
        function.set_max_dynamic_shared(SHARED_BYTES)?;
        let fp8 = fp8_selected
            .then(|| {
                fp8::ensure_prerequisites(crate::kernels::kv_dtype::current()?, tiled)?;
                let function = module.function(fp8::KERNEL)?;
                function.set_max_dynamic_shared(SHARED_BYTES)?;
                Ok::<_, anyhow::Error>(function)
            })
            .transpose()?;
        Ok(Some(Self {
            mma,
            mma_v2,
            mma_v3,
            vio_mode,
            vio,
            mma_split,
            split_loop,
            split_loop_min_keys,
            mma_enqueues: Cell::new([0, 0]),
            function,
            raw,
            pipeline,
            tiled,
            tiled_choice,
            kernel,
            fp8,
            fp8_enqueues: Cell::new(0),
            scale: 1.0 / (shapes.attention_width as f32).sqrt(),
        }))
    }

    /// The BF16 prompt reader is the FP16-V tiled entry and no FP8 prompt path is selected.
    pub(super) fn vf16(&self) -> bool {
        self.kernel == crate::kernels::kv_v_format::stream_fp16::PROMPT
            && self.fp8.is_none()
            && self.mma.is_none()
    }

    pub(super) fn admits(&self, rows: usize) -> bool {
        Schedule::Ninfer.uses_prompt(rows)
    }

    pub(super) fn plan(&self, step: &Step) -> Result<()> {
        validate(step.rows, step.past, step.capacity)
    }

    pub(super) fn fp8_direct(&self, rows: usize) -> bool {
        (self.fp8.is_some() || self.mma.is_some()) && fp8::uses(rows)
    }

    /// Encoded K/V include the new chunk, ordered after its encode on this stream.
    pub(super) fn enqueue_fp8(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        binding: &super::kv_fp8::Binding<'_, '_>,
        [q, output, raw]: [u64; 3],
        step: &Step,
    ) -> Result<()> {
        self.plan(step)?;
        ensure!(
            e.position.is_none(),
            "FP8 prompt attention has no graph position variant"
        );
        if let Some([partial, merge]) = &self.mma {
            // Rotated K for this chunk was already written once by the grouped
            // (m3) scratch encoder in `kv_fp8_store`; prompt_direct skips its decode.
            let visible_keys = step.past + step.rows;
            let split = self.mma_split.as_ref().filter(|_| {
                self.split_loop
                    .uses_split(visible_keys, self.split_loop_min_keys)
            });
            let partial = split.unwrap_or(partial);
            let splits = if self.mma_v2 {
                mma_v2::splits(step.rows, visible_keys)
            } else {
                mma::splits(step.rows, visible_keys)
            };
            let workspace = binding.mma_workspace()?;
            let args = Args::new()
                .ptr(q)
                .ptrs(&binding.prompt_planes())
                .ptr(workspace)
                .u32(to_u32(step.rows)?)
                .u32(to_u32(step.past)?)
                .u32(to_u32(step.capacity)?)
                .u32(to_u32(splits)?)
                .f32(self.scale);
            e.launch_shared(
                partial,
                [
                    [to_u32(step.rows.div_ceil(128))?, 24, to_u32(splits)?],
                    [256, 1, 1],
                ],
                if self.mma_v2 {
                    mma_v2::SHARED
                } else {
                    mma::SHARED
                },
                args,
            )?;
            let mut counts = self.mma_enqueues.get();
            let count = &mut counts[usize::from(split.is_some())];
            *count = count.saturating_add(1);
            self.mma_enqueues.set(counts);
            let args = Args::new()
                .ptrs(&[workspace, output, if self.raw { raw } else { 0 }])
                .u32(to_u32(step.rows)?)
                .u32(to_u32(splits)?)
                .f32(self.scale);
            let merge_grid = if self.mma_v2 {
                mma_v2::merge_grid(step.rows)?
            } else {
                [to_u32(step.rows)?, 24, 1]
            };
            e.launch(merge, merge_grid, [256, 1, 1], args)?;
            self.fp8_enqueues
                .set(self.fp8_enqueues.get().saturating_add(1));
            return Ok(());
        }
        let function = self
            .fp8
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("FP8 prompt kernel not selected"))?;
        let args = Args::new()
            .ptr(q)
            .ptrs(&binding.prompt_planes())
            .ptr(output)
            .ptr(if self.raw { raw } else { 0 })
            .u32(to_u32(step.rows)?)
            .u32(to_u32(step.past)?)
            .u32(to_u32(step.capacity)?)
            .f32(self.scale);
        e.launch_shared(function, [grid(step.rows)?, BLOCK], SHARED_BYTES, args)?;
        self.fp8_enqueues
            .set(self.fp8_enqueues.get().saturating_add(1));
        Ok(())
    }

    /// `[q, k_state, v_state, out_bf16, out_raw]`. KV append must already be enqueued.
    pub(super) fn enqueue(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        mut pointers: [u64; 5],
        step: &Step,
    ) -> Result<()> {
        if !self.raw {
            pointers[4] = 0;
        }
        ensure!(
            e.position.is_none(),
            "prompt attention has no graph position variant"
        );
        self.plan(step)?;
        let args = Args::new()
            .ptrs(&pointers)
            .u32(to_u32(step.rows)?)
            .u32(to_u32(step.past)?)
            .u32(to_u32(step.capacity)?)
            .f32(self.scale);
        e.launch_shared(
            &self.function,
            [grid(step.rows)?, BLOCK],
            SHARED_BYTES,
            args,
        )
    }

    pub(super) fn report(&self) -> Value {
        let report = mma_v3::report(
            self.mma_v3,
            json!({"env": schedule::ENV, "schedule": Schedule::Ninfer.name(), "kernel": self.kernel,
            "min_rows": schedule::MIN_ROWS, "block": BLOCK, "dynamic_shared_bytes": SHARED_BYTES,
            "source": "NInfer e31bc99 prompt_bf16.cuh, V rounded BF16->FP16 at stage",
            "raw": self.raw, "pipeline": self.pipeline, "pipeline_env": PIPELINE_ENV,
            "tiled": self.tiled, "tiled_env": self.tiled_choice.env_value(),
            "kv_fp8_prompt_direct": {
                "env": fp8::ENV, "selected": self.fp8.is_some(), "kernel": fp8::KERNEL,
                "rows": [9, 2048], "dispatch_count": self.fp8_enqueues.get(),
                "dispatch_count_scope": "host enqueues including capture, excluding graph replays"
            },
            "kv_fp8_prompt_mma": {
                "env": mma::ENV, "selected": self.mma.is_some(),
                "kernel": if self.mma_v2 { mma_v2::KERNEL } else { mma::KERNEL },
                "merge": if self.mma_v2 { mma_v2::MERGE } else { mma::MERGE },
                "v2_env": mma_v2::ENV, "v2_selected": self.mma_v2,
                "append": crate::kernels::kv_dtype::grouped::ENCODE,
                "k_rotated": true, "class": "CHANGED",
                "dynamic_shared_bytes": if self.mma_v2 { mma_v2::SHARED } else { mma::SHARED },
                "partition_target_sms": 170, "qualification": "Carrack pending"
            },
            "status": "default; qualification evidence 15f65bfbe"}),
        );
        split_loop::report(
            self.mma_enqueues.get(),
            vio::report(self.vio_mode, self.vio, report),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_and_admission_match_kernel_contract() {
        assert_eq!(grid(9).unwrap(), [1, 24, 1]);
        assert_eq!(grid(64).unwrap(), [1, 24, 1]);
        assert_eq!(grid(65).unwrap(), [2, 24, 1]);
        assert_eq!(grid(512).unwrap(), [8, 24, 1]);
        assert!(validate(512, 0, 512).is_ok());
        assert!(validate(100, 412, 512).is_ok());
        assert!(validate(100, 413, 512).is_err());
        assert!(validate(0, 0, 8).is_err());
        assert!(validate(2049, 0, 4096).is_err());
        assert_eq!(SHARED_BYTES, 98_304);
    }

    #[test]
    fn raw_plane_defaults_off_and_rejects_junk() {
        assert!(!parse_raw(None).unwrap());
        assert!(parse_raw(Some("on")).unwrap());
        assert!(parse_raw(Some("1")).is_err());
    }

    #[test]
    fn pipeline_defaults_on_and_rejects_junk() {
        assert!(parse_pipeline(None).unwrap());
        assert!(!parse_pipeline(Some("off")).unwrap());
        assert!(parse_pipeline(Some("on")).unwrap());
        assert!(parse_pipeline(Some("1")).is_err());
    }

    #[test]
    fn reader_selects_kernel_and_rejects_tiled_without_pipeline() {
        let entry = |reader: Reader| CacheAccess::Read(reader).entry();
        let selected = |pipeline, tiled| reader(pipeline, tiled).map(entry).ok();
        assert_eq!(
            selected(true, false),
            Some("attention_prompt_bf16_pipelined")
        );
        assert_eq!(selected(false, false), Some("attention_prompt_bf16"));
        assert_eq!(selected(true, true), Some("attention_prompt_bf16_tiled"));
        assert_eq!(selected(false, true), None);
    }
}
