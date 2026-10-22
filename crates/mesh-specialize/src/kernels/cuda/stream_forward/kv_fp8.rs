//! Opt-in FP8 KV storage (`MESH_SPECIALIZE_KV_DTYPE=fp8`) for the eager stream forward.
//!
//! Persistent state holds E4M3FN code planes `[capacity, kv_heads, 256]` in the
//! `attention.k`/`.v` regions, plus per-row FP16 `_scale` and u32 `_status` planes.
//! For each attention layer, `attention_kv_append` writes the new BF16 rows into
//! one BF16 scratch `[capacity, kv_heads, 256]` per K and V, shared by all layers.
//! The new rows are then encoded into state, and the live prefix `[0, past + rows)`
//! is decoded back into the scratch that the unchanged attention kernels read, so
//! every row attention consumes has round-tripped through FP8. Both codec kernels
//! come from `kernels/nvptx/kv_fp8.rs`; no other kernel is involved.
//!
//! With `MESH_SPECIALIZE_KV_FP8_DIRECT` on (default) and split-decode attention, forwards
//! of 1..=8 rows skip the scratch entirely and use [`direct`]; the scratch path above
//! remains for `...DIRECT=off`, other attention profiles and prompt chunks over 8 rows.
//! `MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT=on` retains append/encode for prompt chunks
//! but skips prefix decode; the tiled prompt kernel reads encoded state directly.

pub(super) mod direct;

pub(super) fn resolve_hadamard<'m, 'ctx>(
    module: &'m crate::kernels::cuda::driver::Module<'ctx>,
) -> anyhow::Result<[Option<crate::kernels::cuda::driver::Function<'m, 'ctx>>; 2]> {
    let enabled = crate::kernels::kv_dtype::grouped::from_env()?
        == crate::kernels::kv_dtype::grouped::Mode::On;
    if enabled {
        crate::kernels::kv_dtype::grouped::ensure_prerequisites(
            crate::kernels::kv_dtype::current()?,
            crate::kernels::kv_dtype::direct_requested()?,
            crate::kernels::attention_profile::current()?
                == crate::kernels::attention_profile::Profile::SplitDecode,
            crate::kernels::kv_fp8_prompt_direct::from_env()?
                == crate::kernels::kv_fp8_prompt_direct::Mode::On,
        )?;
    }
    Ok([
        enabled
            .then(|| module.function(crate::kernels::kv_dtype::grouped::ENCODE))
            .transpose()?,
        enabled
            .then(|| module.function(crate::kernels::kv_dtype::grouped::DECODE))
            .transpose()?,
    ])
}

use super::{
    layers::Step,
    ops::{Args, Enqueue, to_u32},
    program::Shapes,
    weights::AttentionWeights,
};
use crate::kernels::{
    cuda::{
        driver::{Buffer, Context},
        resident_state::ResidentState,
    },
    kv_dtype::{
        self, MAX_LAUNCH_ROWS, ROW_WIDTH, STATUS_NONFINITE_BF16, STATUS_SCALE_OUT_OF_RANGE,
    },
};
use anyhow::{Context as _, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    ops::Range,
};

const THREADS: u32 = 256;
const BF16_ROW_BYTES: usize = ROW_WIDTH * 2;
const CODE_ROW_BYTES: usize = ROW_WIDTH;
const SCALE_BYTES: usize = 2;
const STATUS_BYTES: usize = 4;

type CachedStatusPlanes = Option<((u64, usize), Vec<StatusPlane>)>;

/// Scratch and launch counters owned by `StreamForward`; the codec handles live in
/// `Functions`. Every forward synchronizes its stream before these buffers are
/// reused or released.
pub(super) struct KvFp8<'ctx> {
    prompt_mma_workspace: Option<Buffer<'ctx>>,
    key_scratch: Buffer<'ctx>,
    value_scratch: Buffer<'ctx>,
    decode_status: Buffer<'ctx>,
    kv_heads: usize,
    capacity: usize,
    encode_launches: Cell<usize>,
    decode_launches: Cell<usize>,
    /// State extent for which every layer's planes passed `bind`.
    validated: Cell<Option<(u64, usize)>>,
    /// Status planes in layer order (key, then value) for the extent in the pair.
    status_planes: RefCell<CachedStatusPlanes>,
    /// Device staging for one forward's statuses, plane-major, grown on demand.
    status_staging: RefCell<Option<Buffer<'ctx>>>,
    context: &'ctx Context,
}

/// One cache's persistent FP8 planes in session state.
#[derive(Clone, Copy)]
struct Planes {
    codes: u64,
    scales: u64,
    status: u64,
}

/// One cache's status plane: the cache name for errors and the state region to read.
struct StatusPlane {
    cache: String,
    region: String,
}

impl StatusPlane {
    /// Key and value status planes of one attention layer, in encode order.
    fn for_layer(w: &AttentionWeights) -> [Self; 2] {
        [&w.key_state, &w.value_state].map(|cache| Self {
            cache: cache.clone(),
            region: status_region(cache),
        })
    }
}

/// One attention layer's state planes, bound to this executor's scratch.
pub(super) struct Binding<'a, 'ctx> {
    kv: &'a KvFp8<'ctx>,
    key: Planes,
    value: Planes,
}

impl<'ctx> KvFp8<'ctx> {
    pub(super) fn new(context: &'ctx Context, shapes: &Shapes, capacity: usize) -> Result<Self> {
        ensure!(
            shapes.attention_width == ROW_WIDTH,
            "{}=fp8 requires attention width {ROW_WIDTH} (found {})",
            kv_dtype::ENV,
            shapes.attention_width
        );
        let rows = capacity
            .checked_mul(shapes.kv_heads)
            .context("FP8 KV row count overflows usize")?;
        ensure!(rows > 0, "FP8 KV storage needs at least one cache row");
        let scratch_bytes = rows
            .checked_mul(BF16_ROW_BYTES)
            .context("FP8 KV scratch extent overflows usize")?;
        Ok(Self {
            prompt_mma_workspace: (crate::kernels::kv_fp8_prompt_mma::from_env()?
                == crate::kernels::kv_fp8_prompt_mma::Mode::On)
                .then(|| {
                    Buffer::new_tagged(
                        context,
                        crate::kernels::kv_fp8_prompt_mma::workspace_bytes(2048),
                        crate::kernels::driver_memory::Category::Arena,
                    )
                })
                .transpose()?,
            key_scratch: Buffer::new_tagged(
                context,
                scratch_bytes,
                crate::kernels::driver_memory::Category::TargetKv,
            )?,
            value_scratch: Buffer::new_tagged(
                context,
                scratch_bytes,
                crate::kernels::driver_memory::Category::TargetKv,
            )?,
            decode_status: Buffer::new_tagged(
                context,
                rows * STATUS_BYTES,
                crate::kernels::driver_memory::Category::TargetKv,
            )?,
            kv_heads: shapes.kv_heads,
            capacity,
            encode_launches: Cell::new(0),
            decode_launches: Cell::new(0),
            validated: Cell::new(None),
            status_planes: RefCell::new(None),
            status_staging: RefCell::new(None),
            context,
        })
    }

    /// Validate every layer's planes once per state extent, and cache the status
    /// regions the encode check reads. Capacity is still checked on every call.
    pub(super) fn validate_once<'w>(
        &self,
        state: &ResidentState<'_>,
        layers: impl Iterator<Item = &'w AttentionWeights>,
        step: &Step,
    ) -> Result<()> {
        ensure!(
            step.capacity == self.capacity,
            "FP8 KV session capacity differs from the configured scratch"
        );
        let extent = state.extent();
        if self.validated.get() == Some(extent) {
            return Ok(());
        }
        let mut planes = Vec::new();
        for w in layers {
            self.bind(state, w, step)?;
            planes.extend(StatusPlane::for_layer(w));
        }
        *self.status_planes.borrow_mut() = Some((extent, planes));
        self.validated.set(Some(extent));
        Ok(())
    }

    /// Resolve and extent-check one layer's planes. Also used before the first
    /// enqueue, so a BF16 layout or foreign capacity is rejected before any launch.
    pub(super) fn bind<'a>(
        &'a self,
        state: &ResidentState<'_>,
        w: &AttentionWeights,
        step: &Step,
    ) -> Result<Binding<'a, 'ctx>> {
        ensure!(
            step.capacity == self.capacity,
            "FP8 KV session capacity differs from the configured scratch"
        );
        let rows = self.rows(self.capacity)?;
        let planes = |name: &str| -> Result<Planes> {
            Ok(Planes {
                codes: state.pointer(name, rows * CODE_ROW_BYTES)?,
                scales: state.pointer(&scale_region(name), rows * SCALE_BYTES)?,
                status: state.pointer(&status_region(name), rows * STATUS_BYTES)?,
            })
        };
        Ok(Binding {
            kv: self,
            key: planes(w.key_state.as_str())?,
            value: planes(w.value_state.as_str())?,
        })
    }

    /// Fail the forward when any row appended by `step` reported an encode error.
    /// Called after the stream synchronizes and before the cursor commits.
    pub(super) fn check_encode_status<'w>(
        &self,
        state: &ResidentState<'_>,
        layers: impl Iterator<Item = &'w AttentionWeights>,
        step: &Step,
    ) -> Result<()> {
        let first = self.rows(step.past)?;
        let count = self.rows(step.rows)?;
        let extent = state.extent();
        let stale = self.status_planes.borrow().as_ref().map(|(e, _)| *e) != Some(extent);
        if stale {
            let planes = layers.flat_map(StatusPlane::for_layer).collect();
            *self.status_planes.borrow_mut() = Some((extent, planes));
        }
        let cached = self.status_planes.borrow();
        let (_, planes) = cached
            .as_ref()
            .context("FP8 KV status planes were not cached")?;
        // Gather every plane's rows into one device staging buffer, plane-major, with
        // device copies on the legacy stream, then read it back once: the synchronous
        // download orders after the copies, which order after the synchronized forward.
        let total = plane_span(planes.len(), count)?.start;
        let mut bytes = vec![0_u8; total];
        if total > 0 {
            let mut staging = self.status_staging.borrow_mut();
            if staging.as_ref().is_none_or(|buffer| buffer.len() < total) {
                *staging = Some(Buffer::new_tagged(
                    self.context,
                    total,
                    crate::kernels::driver_memory::Category::TargetKv,
                )?);
            }
            let staging = staging
                .as_ref()
                .context("FP8 KV status staging is missing")?;
            for (index, plane) in planes.iter().enumerate() {
                let span = plane_span(index, count)?;
                state.copy_region_to(
                    &plane.region,
                    first * STATUS_BYTES,
                    staging,
                    span.start,
                    span.len(),
                )?;
            }
            staging.download_at(0, &mut bytes)?;
        }
        if let Some((plane, index, status)) = first_encode_failure(&bytes, count) {
            let cache = &planes
                .get(plane)
                .context("FP8 KV status plane index out of range")?
                .cache;
            let row = first + index;
            bail!(
                "FP8 KV encode failed for {cache} token {} head {}: status {status:#x} ({})",
                row / self.kv_heads,
                row % self.kv_heads,
                describe(status)
            );
        }
        Ok(())
    }

    pub(super) fn encode_launches(&self) -> usize {
        self.encode_launches.get()
    }

    pub(super) fn decode_launches(&self) -> usize {
        self.decode_launches.get()
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        self.key_scratch.len()
            + self.value_scratch.len()
            + self.decode_status.len()
            + self.prompt_mma_workspace.as_ref().map_or(0, Buffer::len)
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "env": kv_dtype::ENV,
            "kernels": [kv_dtype::ENCODE_KERNEL, kv_dtype::decode_kernel().unwrap_or(kv_dtype::DECODE_KERNEL)],
            "hw_decode": {"env": kv_dtype::HW_DECODE_ENV, "on": kv_dtype::hw_decode().unwrap_or(false)},
            "state_layout": "attention.{k,v}: E4M3FN codes [capacity,kv_heads,256]; _scale: FP16 [capacity,kv_heads]; _status: u32 [capacity,kv_heads]",
            "scratch": "one BF16 [capacity,kv_heads,256] per K and V, shared by all attention layers",
            "order": "append BF16 rows to scratch, encode appended rows, decode [0,past+rows) into scratch, attention on scratch",
            "encode_status": "every appended row checked after synchronize, before commit; nonzero fails the forward",
            "decode_status": "written to one shared scratch per launch; not checked",
            "workspace_bytes": self.workspace_bytes(),
            "capacity": self.capacity,
            "launch_counts_are": "host enqueue counts of GPU launches; graph capture is rejected",
            "status": "unqualified opt-in; no Hadamard rotation",
            "grouped_hadamard": kv_dtype::grouped::from_env().is_ok_and(|mode| mode == kv_dtype::grouped::Mode::On),
        })
    }

    fn rows(&self, tokens: usize) -> Result<usize> {
        tokens
            .checked_mul(self.kv_heads)
            .context("FP8 KV row index overflows usize")
    }

    fn count(counter: &Cell<usize>) {
        counter.set(counter.get().saturating_add(1));
    }
}

impl Binding<'_, '_> {
    pub(super) fn mma_workspace(&self) -> Result<u64> {
        Ok(self
            .kv
            .prompt_mma_workspace
            .as_ref()
            .context("FP8 prompt MMA workspace missing")?
            .pointer())
    }

    pub(super) fn rotated_prompt_args(&self, step: &Step) -> Result<Args> {
        let first = self.kv.rows(step.past)?;
        Ok(Args::new()
            .ptrs(&[
                offset(self.key_scratch(), first, BF16_ROW_BYTES)?,
                offset(self.key.codes, first, CODE_ROW_BYTES)?,
                offset(self.key.scales, first, SCALE_BYTES)?,
                offset(self.key.status, first, STATUS_BYTES)?,
            ])
            .u32(to_u32(self.kv.rows(step.rows)?)?))
    }
    pub(super) fn key_scratch(&self) -> u64 {
        self.kv.key_scratch.pointer()
    }

    pub(super) fn value_scratch(&self) -> u64 {
        self.kv.value_scratch.pointer()
    }
}

impl Enqueue<'_, '_, '_, '_> {
    /// After `attention_kv_append` wrote rows `[past, past + rows)` into the BF16
    /// scratch: encode those rows into state, then decode the live prefix
    /// `[0, past + rows)` back into the scratch. Encode reads scratch and writes
    /// state; decode reads state and writes scratch plus the decode-status buffer;
    /// every pair of arguments therefore lies in distinct allocations.
    pub(super) fn kv_fp8_store(
        &self,
        binding: &Binding<'_, '_>,
        step: &Step,
        prompt_direct: bool,
    ) -> Result<()> {
        let kv = binding.kv;
        let encode = self
            .kernels
            .kv_fp8_encode
            .as_ref()
            .context("FP8 KV encode handle was not resolved")?;
        let decode = self
            .kernels
            .kv_fp8_decode
            .as_ref()
            .context("FP8 KV decode handle was not resolved")?;
        let first = kv.rows(step.past)?;
        let count = kv.rows(step.rows)?;
        let live = first
            .checked_add(count)
            .context("FP8 KV live row count overflows usize")?;
        ensure!(
            live <= kv.rows(kv.capacity)?,
            "FP8 KV rows exceed configured capacity"
        );
        ensure!(
            (1..=MAX_LAUNCH_ROWS).contains(&count),
            "FP8 KV encode rows must be in 1..={MAX_LAUNCH_ROWS}"
        );
        let caches = [
            (kv.key_scratch.pointer(), binding.key),
            (kv.value_scratch.pointer(), binding.value),
        ];
        for (scratch, planes) in caches {
            let rotated = kv_dtype::grouped::from_env()? == kv_dtype::grouped::Mode::On
                && scratch == kv.key_scratch.pointer();
            let encode = if rotated {
                self.kernels.kv_fp8_hadamard[0]
                    .as_ref()
                    .context("Hadamard K encode handle was not resolved")?
            } else {
                encode
            };
            let args = Args::new()
                .ptrs(&[
                    offset(scratch, first, BF16_ROW_BYTES)?,
                    offset(planes.codes, first, CODE_ROW_BYTES)?,
                    offset(planes.scales, first, SCALE_BYTES)?,
                    offset(planes.status, first, STATUS_BYTES)?,
                ])
                .u32(to_u32(count)?);
            self.launch(
                encode,
                [to_u32(count)?, 1, 1],
                [if rotated { 128 } else { THREADS }, 1, 1],
                args,
            )?;
            KvFp8::count(&kv.encode_launches);
        }
        if prompt_direct {
            return Ok(());
        }
        for (scratch, planes) in caches {
            let rotated = kv_dtype::grouped::from_env()? == kv_dtype::grouped::Mode::On
                && scratch == kv.key_scratch.pointer();
            let decode = if rotated {
                self.kernels.kv_fp8_hadamard[1]
                    .as_ref()
                    .context("Hadamard K decode handle was not resolved")?
            } else {
                decode
            };
            let mut start = 0;
            while start < live {
                let rows = (live - start).min(MAX_LAUNCH_ROWS);
                let args = Args::new()
                    .ptrs(&[
                        offset(planes.codes, start, CODE_ROW_BYTES)?,
                        offset(planes.scales, start, SCALE_BYTES)?,
                        offset(scratch, start, BF16_ROW_BYTES)?,
                        offset(kv.decode_status.pointer(), start, STATUS_BYTES)?,
                    ])
                    .u32(to_u32(rows)?);
                self.launch(
                    decode,
                    [to_u32(rows)?, 1, 1],
                    [if rotated { 128 } else { THREADS }, 1, 1],
                    args,
                )?;
                KvFp8::count(&kv.decode_launches);
                start += rows;
            }
        }
        Ok(())
    }
}

fn scale_region(cache: &str) -> String {
    format!("{cache}_scale")
}

fn status_region(cache: &str) -> String {
    format!("{cache}_status")
}

fn offset(base: u64, row: usize, row_bytes: usize) -> Result<u64> {
    let bytes = row
        .checked_mul(row_bytes)
        .context("FP8 KV byte offset overflows usize")?;
    base.checked_add(u64::try_from(bytes)?)
        .context("FP8 KV address overflow")
}

/// Byte range of plane `index` in a plane-major buffer of `count` rows per plane.
fn plane_span(index: usize, count: usize) -> Result<Range<usize>> {
    let plane_bytes = count
        .checked_mul(STATUS_BYTES)
        .context("FP8 KV status plane size overflows usize")?;
    let start = index
        .checked_mul(plane_bytes)
        .context("FP8 KV status plane offset overflows usize")?;
    let end = start
        .checked_add(plane_bytes)
        .context("FP8 KV status plane end overflows usize")?;
    Ok(start..end)
}

/// First nonzero status in a plane-major buffer of `count` rows per plane, as
/// `(plane, row within plane, status)`.
fn first_encode_failure(bytes: &[u8], count: usize) -> Option<(usize, usize, u32)> {
    if count == 0 {
        return None;
    }
    bytes
        .as_chunks::<STATUS_BYTES>()
        .0
        .iter()
        .enumerate()
        .find_map(|(index, word)| {
            let status = u32::from_le_bytes(*word);
            (status != 0).then_some((index / count, index % count, status))
        })
}

fn describe(status: u32) -> &'static str {
    match status {
        STATUS_NONFINITE_BF16 => "nonfinite BF16 input",
        STATUS_SCALE_OUT_OF_RANGE => "row maximum needs a scale above FP16 range",
        _ => "unknown encode status bits",
    }
}

#[cfg(test)]
mod tests {
    use super::{describe, first_encode_failure, offset, plane_span, scale_region, status_region};

    #[test]
    fn plane_names_extend_the_cache_region_name() {
        assert_eq!(
            scale_region("layers.03.attention.k"),
            "layers.03.attention.k_scale"
        );
        assert_eq!(
            status_region("layers.03.attention.v"),
            "layers.03.attention.v_status"
        );
    }

    #[test]
    fn offsets_scale_by_row_bytes_and_reject_overflow() {
        assert_eq!(offset(0x1000, 3, 512).unwrap(), 0x1000 + 1536);
        assert!(offset(u64::MAX - 1, 1, 4).is_err());
        assert!(offset(0, usize::MAX, 2).is_err());
    }

    #[test]
    fn encode_status_bits_are_described() {
        assert_eq!(describe(1), "nonfinite BF16 input");
        assert_eq!(describe(2), "row maximum needs a scale above FP16 range");
        assert_eq!(describe(3), "unknown encode status bits");
    }

    #[test]
    fn staging_plane_offsets_are_plane_major() {
        assert_eq!(plane_span(0, 3).unwrap(), 0..12);
        assert_eq!(plane_span(2, 3).unwrap(), 24..36);
        assert_eq!(plane_span(1, 0).unwrap(), 0..0);
        assert!(plane_span(usize::MAX, 2).is_err());
    }

    #[test]
    fn first_encode_failure_reports_plane_and_row() {
        // Two planes of three rows; the only nonzero status is plane 1, row 1.
        let mut bytes = vec![0_u8; 2 * 3 * 4];
        assert_eq!(first_encode_failure(&bytes, 3), None);
        let at = plane_span(1, 3).unwrap().start + 4;
        bytes[at..at + 4].copy_from_slice(&2_u32.to_le_bytes());
        assert_eq!(first_encode_failure(&bytes, 3), Some((1, 1, 2)));
        // An earlier failure in plane 0 wins over the later one.
        bytes[8..12].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(first_encode_failure(&bytes, 3), Some((0, 2, 1)));
        assert_eq!(first_encode_failure(&bytes, 0), None);
    }
}
