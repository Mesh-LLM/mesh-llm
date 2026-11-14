//! Opt-in legacy-stream split attention. Prepared before KV append; retained to final drain.
use super::{
    driver::{Buffer, Context, Function, Module},
    resident_attention_core::Shape,
};
use crate::kernels::attention_v2_plan::{
    MAX_SPLITS, PARTIAL_FLOATS, Plan, QUERY_HEADS, SCALE, validate_geometry,
};
use crate::kernels::kv_v_format::{CacheAccess, Reader, SessionVFormat};
use anyhow::{Result, bail, ensure};
use std::ffi::c_void;
use std::sync::OnceLock;

/// `v2` (default since w38: identical tokens, 8K draft prefill 1.22 s -> 0.77 s) or `v1`: partial kernel for multi-row resident (native MTP draft) attention.
/// `v2` reuses the lane-parallel fine-split verify kernel with 16-key slots.
const KERNEL_ENV: &str = "MESH_SPECIALIZE_DRAFT_ATTENTION_KERNEL";
const FINE_KEYS: usize = 16;

fn parse_v2(value: Option<&str>) -> Result<bool> {
    match value {
        Some("v1") => Ok(false),
        None | Some("v2") => Ok(true),
        Some(other) => bail!("{KERNEL_ENV} must be v1 or v2 (found {other:?})"),
    }
}

fn v2_enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_v2(std::env::var(KERNEL_ENV).ok().as_deref()).map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// The split workspace stays a per-call pooled `Buffer`: with the pool on, `new`
/// takes a parked allocation without a driver call, and a persistent owner would
/// need a session handle threaded through callers outside this module.
///
/// Module and allocation owners can have distinct borrow lifetimes. Their actual
/// CUDA context identity is checked in `new`; the caller retains all source/state
/// and output allocations and drains the stream before dropping this object.
pub(super) struct Prepared<'m, 'module_ctx, 'workspace> {
    partial: Function<'m, 'module_ctx>,
    reduce: Function<'m, 'module_ctx>,
    workspace: Buffer<'workspace>,
    plan: Plan,
    threads: u32,
}

impl<'m, 'module_ctx, 'workspace> Prepared<'m, 'module_ctx, 'workspace> {
    pub(super) fn new(
        context: &'workspace Context,
        module: &'m Module<'module_ctx>,
        shape: &Shape,
        v_format: &SessionVFormat,
        native_mtp: bool,
    ) -> Result<Self> {
        ensure!(
            module.belongs_to(context),
            "split attention module/context mismatch"
        );
        validate_geometry(shape.query_heads, shape.kv_heads, shape.width)?;
        let mut plan = Plan::new(shape.rows, shape.past, shape.capacity, shape.capacity)?;
        let mode = crate::kernels::mtp_ops::attention()?;
        let eligible = native_mtp && shape.rows <= 5;
        let reader = if shape.rows > 1 && v2_enabled()? {
            plan.split_slots = shape.capacity.div_ceil(FINE_KEYS).min(MAX_SPLITS);
            plan.partial_grid[1] = u32::try_from(plan.split_slots)?;
            plan.workspace_bytes = shape.rows * QUERY_HEADS * plan.split_slots * PARTIAL_FLOATS * 4;
            Reader::SplitFineBf16V2
        } else {
            match shape.rows {
                1 => Reader::SplitDecodeBf16,
                _ => Reader::SplitBf16,
            }
        };
        let bf16_v = eligible
            && mode != crate::kernels::mtp_ops::Mode::Off
            && v_format.entry(CacheAccess::Read(reader))?
                == match reader {
                    Reader::SplitDecodeBf16 => "attention_split_decode_bf16",
                    Reader::SplitFineBf16V2 => "attention_split_fine_bf16_v2",
                    _ => "attention_split_bf16",
                };
        let candidate = crate::kernels::mtp_ops::attention_selected(mode, eligible, bf16_v)?;
        if native_mtp {
            crate::kernels::mtp_ops::record_attention(candidate);
        }
        let entry = if candidate {
            plan.split_slots = crate::kernels::verify_attention_mma::slots(shape.capacity);
            plan.partial_grid[1] = u32::try_from(plan.split_slots)?;
            plan.workspace_bytes = shape.rows * QUERY_HEADS * plan.split_slots * PARTIAL_FLOATS * 4;
            "attention_split_fine_bf16_mma"
        } else {
            v_format.entry(CacheAccess::Read(reader))?
        };
        let partial = module.function(entry)?;
        let reduce = module.function(crate::kernels::mtp_ops::merge_entry(candidate)?)?;
        let workspace = Buffer::new(context, plan.workspace_bytes)?;
        Ok(Self {
            partial,
            reduce,
            workspace,
            plan,
            threads: if candidate { 128 } else { 192 },
        })
    }

    /// # Safety
    /// Pointers are Q, initialized K cache, initialized V cache, BF16 output, FP32
    /// output, with exact extents already validated by resident_attention_core.
    /// They belong to the workspace context, are disjoint and remain live until
    /// the caller drains the default stream, including if either launch fails.
    /// KV append is ordered before this call. The caller must retain `self` too.
    pub(super) unsafe fn launch(&self, pointers: [u64; 5]) -> Result<()> {
        let mut partial_pointers = [
            pointers[0],
            pointers[1],
            pointers[2],
            self.workspace.pointer(),
        ];
        let mut dimensions = self.plan.dimensions();
        let mut scale = SCALE;
        let [p0, p1, p2, p3] = &mut partial_pointers;
        let [d0, d1, d2, d3, d4, d5, d6] = &mut dimensions;
        let mut arguments: [*mut c_void; 12] = [
            (p0 as *mut u64).cast(),
            (p1 as *mut u64).cast(),
            (p2 as *mut u64).cast(),
            (p3 as *mut u64).cast(),
            (d0 as *mut u32).cast(),
            (d1 as *mut u32).cast(),
            (d2 as *mut u32).cast(),
            (d3 as *mut u32).cast(),
            (d4 as *mut u32).cast(),
            (d5 as *mut u32).cast(),
            (d6 as *mut u32).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        // SAFETY: Prepared plan fixes the four-pointer/seven-u32/FP32 ABI. Sources
        // and workspace satisfy the caller's launch/lifetime contract above.
        unsafe {
            self.partial.launch(
                self.plan.partial_grid,
                [self.threads, 1, 1],
                0,
                &mut arguments,
            )?;
        }
        let mut reduce_pointers = [self.workspace.pointer(), pointers[3], pointers[4]];
        let mut dimensions = [self.plan.rows as u32, self.plan.split_slots as u32];
        let [p0, p1, p2] = &mut reduce_pointers;
        let [d0, d1] = &mut dimensions;
        let mut arguments: [*mut c_void; 5] = [
            (p0 as *mut u64).cast(),
            (p1 as *mut u64).cast(),
            (p2 as *mut u64).cast(),
            (d0 as *mut u32).cast(),
            (d1 as *mut u32).cast(),
        ];
        // SAFETY: All slots are overwritten by the stream-ordered partial launch;
        // caller retains both outputs and this workspace through final drain.
        unsafe {
            self.reduce
                .launch(self.plan.reduce_grid, [256, 1, 1], 0, &mut arguments)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_v2;

    #[test]
    fn draft_kernel_defaults_to_v2_and_rejects_junk() {
        assert!(parse_v2(None).unwrap());
        assert!(!parse_v2(Some("v1")).unwrap());
        assert!(parse_v2(Some("v2")).unwrap());
        for junk in ["", "V2", "on"] {
            assert!(parse_v2(Some(junk)).is_err());
        }
    }
}
