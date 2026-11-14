//! Allocation-free kernel argument packing and shared operation enqueues.
//!
//! Every launch mirrors the legacy host operation it replaces: same kernel, same
//! pointer/scalar order, same grid and block. Only the storage behind the pointers
//! (planned arena slots instead of fresh allocations) and the stream differ.

use super::{
    functions::Functions,
    gdn_record::GdnRecord,
    graph_position::Position,
    program::{NormSlots, ProjectionSlots},
    weights::{Arithmetic, ProjectionWeights},
};
use crate::kernels::{
    cuda::driver::{Function, graph::ActiveStream},
    fp8_quantize_schedule::Schedule as Fp8QuantizeSchedule,
};
use anyhow::{Result, ensure};
use std::{ffi::c_void, ptr};

const MAX_ARGS: usize = 20;
pub(super) const EPSILON: f32 = 1.0e-6;

// Scalars are stored in the low bytes of 8-byte slots; CUDA reads each parameter's
// own size from its slot, which is only the value itself on little-endian hosts.
const _: () = assert!(cfg!(target_endian = "little"));

/// Kernel parameters in declaration order, held on the stack.
#[derive(Clone)]
pub(super) struct Args {
    storage: [u64; MAX_ARGS],
    len: usize,
    overflow: bool,
}

impl Args {
    pub(super) fn new() -> Self {
        Self {
            storage: [0; MAX_ARGS],
            len: 0,
            overflow: false,
        }
    }
    fn push(mut self, value: u64) -> Self {
        if self.len < MAX_ARGS {
            self.storage[self.len] = value;
            self.len += 1;
        } else {
            self.overflow = true;
        }
        self
    }
    pub(super) fn ptr(self, address: u64) -> Self {
        self.push(address)
    }
    pub(super) fn ptrs(self, addresses: &[u64]) -> Self {
        addresses
            .iter()
            .fold(self, |args, &address| args.push(address))
    }
    pub(super) fn u32(self, value: u32) -> Self {
        self.push(u64::from(value))
    }
    pub(super) fn f32(self, value: f32) -> Self {
        self.push(u64::from(value.to_bits()))
    }

    #[cfg(test)]
    pub(super) fn words(&self) -> &[u64] {
        assert!(!self.overflow);
        &self.storage[..self.len]
    }
}

pub(super) fn to_u32(value: usize) -> Result<u32> {
    Ok(u32::try_from(value)?)
}

/// FP8 linear kernel choice under the default exact profile (split-K off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fp8Kernel {
    Exact,
    Exact4,
    Verify,
    Prefill,
}

/// Mirror of `resident_fp8::Projection::run`: `(kernel, tile_rows, tile_columns, threads)`.
pub(super) fn fp8_schedule(rows: usize, channels: usize) -> (Fp8Kernel, usize, usize, u32) {
    if rows >= 16 {
        (Fp8Kernel::Prefill, 16, 8, 32)
    } else if rows >= 4 && channels >= 16_384 {
        (Fp8Kernel::Verify, 8, 16, 32)
    } else if rows >= 4 {
        (Fp8Kernel::Exact4, 4, 4, 128)
    } else {
        (Fp8Kernel::Exact, 1, 4, 128)
    }
}

/// Mirror of the baseline NVFP4 schedule: `(decode_exact, tile_rows, tile_columns, threads)`.
pub(super) fn nvfp4_schedule(rows: usize) -> (bool, usize, usize, u32) {
    if rows == 1 {
        (true, 1, 4, 128)
    } else {
        (false, 16, 8, 32)
    }
}

/// Stream enqueue context for one forward.
pub(super) struct Enqueue<'a, 's, 'm, 'ctx> {
    pub(super) fquant_mlp: Option<(&'a super::weights::MlpWeights, &'a super::program::Slots)>,
    pub(super) fquant_ready: std::cell::Cell<bool>,
    /// E-2: a deferred FP8-MLP residual add (`residual_fold`); flushed before any other use.
    pub(super) pending_add: std::cell::Cell<Option<super::residual_fold::Pending>>,
    pub(super) canonical: bool,
    pub(super) verify: bool,
    pub(super) prefill: bool,
    active: &'a ActiveStream<'s, 'ctx>,
    pub(super) kernels: &'a Functions<'m, 'ctx>,
    pub(super) position: Option<&'a Position<'m, 'ctx>>,
    /// GDN record and the current GDN layer's ordinal; set only for recorded verify forwards.
    pub(super) record: Option<(&'a GdnRecord<'m, 'ctx>, usize)>,
    /// Tensor maps for the TMA SwiGLU prefill; set only when that schedule is selected.
    pub(super) tma: Option<&'a super::nvfp4_swiglu_tma::Tma<'m, 'ctx>>,
    /// FP8 A8 prefill TMA route; set only when that schedule is selected.
    pub(super) fp8_tma: Option<&'a super::fp8_prefill_tma::Fp8Tma<'m, 'ctx>>,
    /// FP8 A8 SwiGLU prefill TMA route; set under `MESH_SPECIALIZE_FP8_SWIGLU_TMA=on|bulk`.
    pub(super) fp8_swiglu_tma: Option<&'a super::fp8_swiglu_prefill_tma::SwigluTma<'m, 'ctx>>,
}

impl<'a, 's, 'm, 'ctx> Enqueue<'a, 's, 'm, 'ctx> {
    /// # Safety
    /// Every address later passed to this context's operations must lie inside a
    /// live allocation of the stream's context with the extent the operation uses
    /// (arena slots planned for at least the forward's rows, resident weights, and
    /// session state), and all of them must outlive completion of the stream. The
    /// caller synchronizes the stream before releasing or reusing any of them.
    pub(super) unsafe fn new(
        active: &'a ActiveStream<'s, 'ctx>,
        kernels: &'a Functions<'m, 'ctx>,
    ) -> Self {
        Self {
            fquant_mlp: None,
            fquant_ready: std::cell::Cell::new(false),
            pending_add: std::cell::Cell::new(None),
            canonical: false,
            verify: false,
            prefill: false,
            active,
            kernels,
            position: None,
            tma: None,
            fp8_tma: None,
            fp8_swiglu_tma: None,
            record: None,
        }
    }

    pub(super) fn launch(
        &self,
        function: &Function<'_, '_>,
        grid: [u32; 3],
        block: [u32; 3],
        args: Args,
    ) -> Result<()> {
        self.launch_shared(function, [grid, block], 0, args)
    }

    /// `launch` with dynamic shared bytes; the handle's attribute must admit them.
    pub(super) fn launch_shared(
        &self,
        function: &Function<'_, '_>,
        [grid, block]: [[u32; 3]; 2],
        shared_bytes: u32,
        args: Args,
    ) -> Result<()> {
        ensure!(!args.overflow, "kernel argument list exceeds {MAX_ARGS}");
        let mut storage = args.storage;
        let mut pointers = [ptr::null_mut::<c_void>(); MAX_ARGS];
        for (pointer, value) in pointers.iter_mut().zip(storage.iter_mut()) {
            *pointer = ptr::from_mut(value).cast();
        }
        // SAFETY: `storage` outlives the driver call and holds each parameter in
        // declaration order (8-byte pointers; 4-byte scalars in little-endian low
        // bytes). Device-address validity and retention are this context's
        // construction contract; the caller mirrors the legacy kernel signature.
        unsafe {
            self.active.launch_shared(
                function,
                grid,
                block,
                shared_bytes,
                &mut pointers[..args.len],
            )
        }
    }

    /// Stream-ordered device copy between disjoint ranges covered by the contract.
    pub(super) fn copy(&self, destination: u64, source: u64, bytes: usize) -> Result<()> {
        // SAFETY: Both ranges are live, disjoint allocations under the construction contract.
        unsafe { self.active.copy_device(destination, source, bytes) }
    }

    /// `embedding_norm_bf16`: gather `ids` rows from `table`, normalize with `weight`.
    /// Decode/verify rows use the bit-identical `embedding_norm_bf16_wide` when
    /// `MESH_SPECIALIZE_DECODE_NORM` admits them (same ABI, grid and block).
    /// `MESH_SPECIALIZE_NORM_KERNEL=v2` instead selects `embedding_norm_bf16_v2`
    /// (same ABI and grid, 512 threads, `raw` not written) when it admits the launch.
    pub(super) fn embedding_norm(
        &self,
        [table, ids, weight]: [u64; 3],
        out: &NormSlots,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let shape = super::prefill_residual_norm::Shape {
            rows,
            width,
            keep_copy: false,
        };
        if self.prefill_embedding_norm([table, ids, weight], [out.copy, out.out, out.raw], shape)? {
            return Ok(());
        }
        self.embedding_norm_v2([table, ids, weight], out, rows, width)
    }

    /// Entry norm: its residual copy becomes `hidden` and is live, so the prefill kernel keeps it.
    pub(super) fn embedding_norm_entry(
        &self,
        [table, ids, weight]: [u64; 3],
        out: &NormSlots,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let shape = super::prefill_residual_norm::Shape {
            rows,
            width,
            keep_copy: true,
        };
        if self.prefill_embedding_norm([table, ids, weight], [out.copy, out.out, out.raw], shape)? {
            return Ok(());
        }
        self.embedding_norm_v2([table, ids, weight], out, rows, width)
    }

    /// The `embedding_norm_bf16` family launch without the prefill-norm hook.
    pub(super) fn embedding_norm_v2(
        &self,
        [table, ids, weight]: [u64; 3],
        out: &NormSlots,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let args = Args::new()
            .ptrs(&[table, ids, weight, out.copy, out.out, out.raw])
            .u32(to_u32(width)?)
            .f32(EPSILON);
        let (function, threads) =
            self.kernels
                .embedding_norm_launch(rows, width, &[table, weight, out.copy, out.out]);
        self.launch(function, [to_u32(rows)?, 1, 1], [threads, 1, 1], args)
    }

    /// `residual_norm_bf16`: outputs `[sum, normalized, raw]`. Under
    /// `MESH_SPECIALIZE_NORM_KERNEL=v2`, `residual_norm_bf16_v2` (same ABI and grid,
    /// 512 threads, `raw` not written) when it admits the launch.
    pub(super) fn residual_norm(
        &self,
        [residual, branch, weight]: [u64; 3],
        outputs: [u64; 3],
        rows: usize,
        width: usize,
    ) -> Result<()> {
        if self.fused_quant_mlp([residual, branch, weight], outputs, rows, width)? {
            return Ok(());
        }
        let shape = super::prefill_residual_norm::Shape {
            rows,
            width,
            keep_copy: true,
        };
        if self.prefill_residual_norm([residual, branch, weight], outputs, shape)? {
            return Ok(());
        }
        let args = Args::new()
            .ptrs(&[residual, branch, weight])
            .ptrs(&outputs)
            .u32(to_u32(width)?)
            .f32(EPSILON);
        let [sum, normalized, _raw] = outputs;
        let (function, threads) = self
            .kernels
            .residual_norm_launch(width, &[residual, branch, weight, sum, normalized]);
        self.launch(function, [to_u32(rows)?, 1, 1], [threads, 1, 1], args)
    }

    pub(super) fn residual_add(
        &self,
        left: u64,
        right: u64,
        output: u64,
        count: usize,
    ) -> Result<()> {
        let count = to_u32(count)?;
        let args = Args::new().ptrs(&[left, right, output]).u32(count);
        self.launch(
            &self.kernels.residual_add,
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            args,
        )
    }

    /// `bf16_linear_decode`: outputs `[values, raw]`.
    pub(super) fn bf16_linear(
        &self,
        [input, weight]: [u64; 2],
        outputs: [u64; 2],
        rows: usize,
        [channels, width]: [usize; 2],
    ) -> Result<()> {
        let args = Args::new()
            .ptrs(&[input, weight])
            .ptrs(&outputs)
            .u32(to_u32(rows)?)
            .u32(to_u32(channels)?)
            .u32(to_u32(width)?);
        self.launch(
            &self.kernels.bf16_linear_decode,
            [to_u32(channels.div_ceil(4))?, to_u32(rows)?, 1],
            [128, 1, 1],
            args,
        )
    }

    /// `mlp_silu_product`: outputs `[values, silu, activated, raw]`.
    pub(super) fn silu_product(
        &self,
        gate: u64,
        up: u64,
        outputs: [u64; 4],
        count: usize,
    ) -> Result<()> {
        let count = to_u32(count)?;
        let args = Args::new().ptrs(&[gate, up]).ptrs(&outputs).u32(count);
        self.launch(
            &self.kernels.mlp_silu_product,
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            args,
        )
    }

    /// Quantize `rows` BF16 input rows and run the default-profile projection.
    pub(super) fn projection(
        &self,
        weights: &ProjectionWeights,
        input: u64,
        slots: &ProjectionSlots,
        rows: usize,
    ) -> Result<()> {
        match weights.arithmetic {
            Arithmetic::Fp8 => {
                let shared = self.fp8_group_input(input, slots, rows, weights.width, None)?;
                self.fp8_projection_with_input(weights, input, slots, rows, shared)
            }
            Arithmetic::Nvfp4 {
                input_scale,
                factor,
                ..
            } => self.nvfp4_projection(weights, input, slots, rows, [input_scale, factor]),
        }
    }

    pub(super) fn projection_with_input(
        &self,
        weights: &ProjectionWeights,
        input: u64,
        slots: &ProjectionSlots,
        rows: usize,
        quantized: Option<[u64; 2]>,
    ) -> Result<()> {
        match weights.arithmetic {
            Arithmetic::Fp8 => self.fp8_projection_with_input(
                weights,
                input,
                slots,
                rows,
                self.fp8_group_input(input, slots, rows, weights.width, quantized)?,
            ),
            Arithmetic::Nvfp4 {
                input_scale,
                factor,
                ..
            } => self.nvfp4_projection(weights, input, slots, rows, [input_scale, factor]),
        }
    }

    pub(super) fn quantize_fp8_input(
        &self,
        input: u64,
        codes: u64,
        scales: u64,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        self.launch(
            self.fp8_quantizer(width),
            [to_u32(rows)?, 1, 1],
            [256, 1, 1],
            Args::new()
                .ptrs(&[input, codes, scales])
                .u32(to_u32(width)?),
        )
    }

    pub(super) fn prepare_fp8_input(
        &self,
        input: u64,
        codes: u64,
        scales: u64,
        rows: usize,
        width: usize,
    ) -> Result<Option<[u64; 2]>> {
        if self.kernels.fp8_quantize_schedule != Fp8QuantizeSchedule::ReuseInput {
            return Ok(None);
        }
        self.quantize_fp8_input(input, codes, scales, rows, width)?;
        Ok(Some([codes, scales]))
    }

    pub(super) fn prepare_projection_input(
        &self,
        weights: &ProjectionWeights,
        input: u64,
        slots: &ProjectionSlots,
        rows: usize,
    ) -> Result<Option<[u64; 2]>> {
        match weights.arithmetic {
            Arithmetic::Fp8 => {
                self.prepare_fp8_input(input, slots.codes, slots.scales, rows, weights.width)
            }
            Arithmetic::Nvfp4 { .. } => Ok(None),
        }
    }

    fn fp8_group_input(
        &self,
        input: u64,
        slots: &ProjectionSlots,
        rows: usize,
        width: usize,
        shared: Option<[u64; 2]>,
    ) -> Result<Option<[u64; 2]>> {
        if shared.is_some() && self.fused_quant_admits(rows, width)? {
            return Ok(shared);
        }
        if self.kernels.fp8_quantize_schedule != Fp8QuantizeSchedule::ReuseInput {
            return Ok(None);
        }
        if let Some(shared) = shared {
            return Ok(Some(shared));
        }
        self.prepare_fp8_input(input, slots.codes, slots.scales, rows, width)
    }

    fn fp8_projection_with_input(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
        quantized: Option<[u64; 2]>,
    ) -> Result<()> {
        if self.canonical_projection(w, input, s, rows)? {
            return Ok(());
        }
        if self.verify_fp8(w, input, s, rows)? {
            return Ok(());
        }
        // Sliced-K reads the BF16 input. Fused prefill quantization may publish codes without
        // writing BF16 rows (attention Q/K/V, fused SwiGLU), so only route when the codes
        // were not handed in.
        if quantized.is_none() && self.fp8_prefill_sliced(w, input, s, rows)? {
            return Ok(());
        }
        if self.fp8_a16_projection(w, input, s, rows)? {
            return Ok(());
        }
        let (codes, scales) = if let Some([codes, scales]) = quantized {
            (codes, scales)
        } else {
            let (codes, scales) = (s.codes, s.scales);
            self.launch(
                self.fp8_quantizer(w.width),
                [to_u32(rows)?, 1, 1],
                [256, 1, 1],
                Args::new()
                    .ptrs(&[input, codes, scales])
                    .u32(to_u32(w.width)?),
            )?;
            (codes, scales)
        };
        let ninfer = self
            .kernels
            .fp8_a8_prefill([rows, w.channels, w.width], [codes, w.weight, s.values]);
        let (kernel, mut tile_rows, mut tile_columns, mut threads) = match ninfer {
            Some(_) => (Fp8Kernel::Prefill, 64, 128, 256),
            None => fp8_schedule(rows, w.channels),
        };
        let function = match (kernel, &self.kernels.fp8_prefill_native) {
            (Fp8Kernel::Exact, _) => self.kernels.fp8_decode(rows, w.width, [codes, w.weight])?,
            (Fp8Kernel::Exact4, _) => &self.kernels.fp8_linear_exact4,
            (Fp8Kernel::Verify, _) => &self.kernels.fp8_verify_exact,
            (Fp8Kernel::Prefill, Some(native)) => match ninfer {
                Some(function) => function,
                None => {
                    (tile_rows, tile_columns, threads) = (32, 64, 128);
                    native
                }
            },
            (Fp8Kernel::Prefill, None) => &self.kernels.fp8_prefill_exact,
        };
        let linear = Args::new()
            .ptrs(&[codes, w.weight, scales, w.scale, s.values, s.raw])
            .u32(to_u32(rows)?)
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?);
        if let (Some(_), Some(tma)) = (ninfer, self.fp8_tma)
            && let Some(splitk) = &tma.splitk
            && w.channels == super::fp8_prefill_tma::SPLITK_CHANNELS
        {
            let bytes = 4 * splitk.splits as usize * rows * w.channels;
            let workspace = splitk.workspace(tma.context(), bytes)?;
            let maps = [
                tma.map(codes, rows, w.width, 128)?,
                tma.map(w.weight, w.channels, w.width, 128)?,
            ];
            let tiles = (w.channels / 128) * rows.div_ceil(128);
            let args = linear.ptrs(&maps).ptr(workspace).u32(splitk.splits);
            let grid = [to_u32(tiles)?, splitk.splits, 1];
            self.launch_shared(&splitk.partial, [grid, [256, 1, 1]], splitk.shared(), args)?;
            let args = Args::new()
                .ptrs(&[workspace, scales, w.scale, s.values, s.raw])
                .u32(to_u32(rows)?)
                .u32(to_u32(w.channels)?)
                .u32(splitk.splits);
            let grid = [to_u32((rows * w.channels).div_ceil(1024))?, 1, 1];
            return self.launch(&splitk.reduce, grid, [256, 1, 1], args);
        }
        // The 128x256 tile (opt-in) takes large chunks; otherwise the configured tile.
        if let (Some(_), Some(tma)) = (ninfer, self.fp8_tma)
            && let Some(tile) = tma.tile(rows, w.channels, w.width)
        {
            if self.fp8_tail(
                tma,
                tile,
                super::fp8_gemm_tail::Projection {
                    matrices: &[(w, s)],
                    input: [codes, scales],
                    rows,
                },
            )? {
                return Ok(());
            }
            let maps = [
                tma.map(codes, rows, w.width, to_u32(tile.tokens)?)?,
                tma.map(w.weight, w.channels, w.width, to_u32(tile.rows)?)?,
            ];
            let tiles = tile.tiles(rows, w.channels);
            let block = [tile.threads, 1, 1];
            let raw = if tma.raw { s.raw } else { 0 };
            let args = Args::new()
                .ptrs(&[codes, w.weight, scales, w.scale, s.values, raw])
                .u32(to_u32(rows)?)
                .u32(to_u32(w.channels)?)
                .u32(to_u32(w.width)?)
                .ptrs(&maps);
            let grid = [to_u32(tiles)?, 1, 1];
            return self.launch_shared(tile.function, [grid, block], tile.shared, args);
        }
        let grid = match ninfer {
            Some(_) => [to_u32((w.channels / 128) * rows.div_ceil(64))?, 1, 1],
            None => [
                to_u32(w.channels.div_ceil(tile_columns))?,
                to_u32(rows.div_ceil(tile_rows))?,
                1,
            ],
        };
        self.launch(function, grid, [threads, 1, 1], linear)
    }

    fn nvfp4_projection(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
        [input_scale, factor]: [f32; 2],
    ) -> Result<()> {
        if self.verify_nvfp4(w, input, s, rows)? {
            return Ok(());
        }
        ensure!(
            s.effective != 0,
            "NVFP4 projection lacks an effective-scale slot"
        );
        self.nvfp4_quantize(
            [input, s.codes, s.scales, s.effective],
            rows,
            w.width,
            input_scale,
        )?;
        let (decode, mut tile_rows, mut tile_columns, mut threads) = nvfp4_schedule(rows);
        let mut shared_bytes = 0;
        let mut function = if decode {
            &self.kernels.nvfp4_decode_exact
        } else {
            &self.kernels.nvfp4_linear
        };
        // Rows 513..=2048: wide prefill has no row cap in its device code, so the
        // stream path admits it through `schedule_wide`; tiled prefill keeps 512 and
        // falls back to `nvfp4_linear` (m<=2048). FP8 quantize, NVFP4 quantize,
        // native/exact FP8 prefill, and every elementwise or norm launch below take
        // m<=2048 from their device contracts; grid y = ceil(rows/tile) <= 128.
        if let Some(prefill) = &self.kernels.nvfp4_prefill {
            let selected = self
                .kernels
                .nvfp4_profile
                .schedule_wide(rows, w.channels, w.width);
            if !decode && selected.kernel != "nvfp4_linear" {
                (function, tile_rows, tile_columns, threads) = (
                    prefill,
                    selected.tile_rows,
                    selected.tile_columns,
                    selected.threads,
                );
            }
        }
        let linear = Args::new()
            .ptrs(&[s.codes, w.weight, s.scales, w.scale, s.values, s.raw])
            .u32(to_u32(rows)?)
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .f32(factor);
        if self
            .kernels
            .nvfp4_prefill_schedule
            .admits([rows, w.channels, w.width])
            && let Some(prefill) = &self.kernels.nvfp4_a4_prefill
        {
            (function, tile_rows, tile_columns, threads) = (prefill, 256, 128, 256);
            shared_bytes = super::nvfp4_prefill_schedule::SHARED_BYTES;
            let tile = &self.kernels.nvfp4_a4_tile;
            if let Some(t128) = tile.select(&tile.prefill, rows) {
                (function, tile_rows) = (t128, 128);
                shared_bytes = super::nvfp4_a4_tile::SHARED_BYTES_T128;
            }
        }
        let grid = [
            to_u32(w.channels.div_ceil(tile_columns))?,
            to_u32(rows.div_ceil(tile_rows))?,
            1,
        ];
        self.launch_shared(function, [grid, [threads, 1, 1]], shared_bytes, linear)
    }

    /// `greedy_bf16_tiles` then `greedy_bf16_finish` into a 16-byte result.
    pub(super) fn greedy(
        &self,
        logits: u64,
        partials: u64,
        result: u64,
        vocabulary: usize,
    ) -> Result<()> {
        let vocabulary = to_u32(vocabulary)?;
        let tiles = vocabulary.div_ceil(1024);
        let tile_args = Args::new().ptrs(&[logits, partials]).u32(vocabulary);
        self.launch(
            &self.kernels.greedy_tiles,
            [tiles, 1, 1],
            [128, 1, 1],
            tile_args,
        )?;
        let finish_args = Args::new().ptrs(&[partials, result]).u32(tiles);
        self.launch(
            &self.kernels.greedy_finish,
            [1, 1, 1],
            [128, 1, 1],
            finish_args,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{Args, Fp8Kernel, MAX_ARGS, fp8_schedule, nvfp4_schedule};

    #[test]
    fn fp8_schedule_matches_the_default_exact_profile() {
        assert_eq!(fp8_schedule(1, 248_320), (Fp8Kernel::Exact, 1, 4, 128));
        assert_eq!(fp8_schedule(3, 5120), (Fp8Kernel::Exact, 1, 4, 128));
        assert_eq!(fp8_schedule(4, 5120), (Fp8Kernel::Exact4, 4, 4, 128));
        assert_eq!(fp8_schedule(15, 16_383), (Fp8Kernel::Exact4, 4, 4, 128));
        assert_eq!(fp8_schedule(4, 17_408), (Fp8Kernel::Verify, 8, 16, 32));
        assert_eq!(fp8_schedule(16, 5120), (Fp8Kernel::Prefill, 16, 8, 32));
        assert_eq!(fp8_schedule(512, 17_408), (Fp8Kernel::Prefill, 16, 8, 32));
    }

    #[test]
    fn nvfp4_schedule_matches_the_baseline_profile() {
        assert_eq!(nvfp4_schedule(1), (true, 1, 4, 128));
        assert_eq!(nvfp4_schedule(2), (false, 16, 8, 32));
        assert_eq!(nvfp4_schedule(512), (false, 16, 8, 32));
        assert_eq!(nvfp4_schedule(2048), (false, 16, 8, 32));
    }

    #[test]
    fn wide_nvfp4_prefill_is_admitted_to_2048_rows_only_through_schedule_wide() {
        use crate::kernels::nvfp4_profile::Profile;
        let wide = Profile::WidePrefill;
        assert_eq!(
            wide.schedule_wide(2048, 17408, 5120).kernel,
            "nvfp4_prefill_wide"
        );
        assert_eq!(
            wide.schedule_wide(513, 5120, 17408).kernel,
            "nvfp4_prefill_wide"
        );
        assert_eq!(wide.schedule_wide(2049, 17408, 5120).kernel, "nvfp4_linear");
        assert_eq!(wide.schedule(513, 17408, 5120).kernel, "nvfp4_linear");
        let tiled = Profile::TiledPrefill;
        assert_eq!(tiled.schedule_wide(513, 17408, 5120).kernel, "nvfp4_linear");
    }

    #[test]
    fn position_abi_retains_full_device_address_and_scalar_order() {
        use super::super::graph_position::past_argument;
        let address = 0x1234_5678_9abc_def0;
        let initial = || Args::new().ptr(11).ptr(22).u32(1).u32(8);
        let eager = past_argument(initial(), None, 17).u32(64);
        let graph = past_argument(initial(), Some(address), 17).u32(64);
        assert_eq!(&eager.storage[..4], &graph.storage[..4]);
        assert_eq!(eager.storage[4], 17);
        assert_eq!(graph.storage[4], address);
        assert_eq!(eager.storage[5], graph.storage[5]);
        assert_eq!(graph.len, eager.len);
        let prepare = (0..14)
            .fold(Args::new(), |args, i| args.u32(i))
            .ptr(address);
        assert_eq!(prepare.len, 15);
        assert_eq!(prepare.storage[14], address);
        assert!(!prepare.overflow);
    }

    #[test]
    fn split_position_abi_moves_past_to_a_pointer_after_the_workspace() {
        use super::super::graph_position::split_dimensions;
        let address = 0x0bad_cafe_0000_0100;
        let dims = [1, 24, 4, 256, 777, 8192, 85];
        let pointers = || Args::new().ptrs(&[1, 2, 3, 4]);
        let eager = split_dimensions(pointers(), dims, None).f32(0.0625);
        let graph = split_dimensions(pointers(), dims, Some(address)).f32(0.0625);
        assert_eq!(eager.len, 12);
        assert_eq!(graph.len, 12);
        assert_eq!(&eager.storage[4..11], &[1, 24, 4, 256, 777, 8192, 85]);
        assert_eq!(graph.storage[4], address);
        assert_eq!(&graph.storage[5..11], &[1, 24, 4, 256, 8192, 85]);
        assert_eq!(eager.storage[11], graph.storage[11]);
    }

    #[test]
    fn scalar_arguments_occupy_low_bytes_and_overflow_is_tracked() {
        let args = Args::new().ptr(7).u32(0xdead_beef).f32(1.5);
        assert_eq!(args.len, 3);
        assert_eq!(
            args.storage[1].to_le_bytes()[..4],
            0xdead_beef_u32.to_le_bytes()
        );
        assert_eq!(args.storage[2], u64::from(1.5_f32.to_bits()));
        let full = (0..=MAX_ARGS).fold(Args::new(), |args, value| args.ptr(value as u64));
        assert!(full.overflow);
    }
}
