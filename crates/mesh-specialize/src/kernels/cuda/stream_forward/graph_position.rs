//! Resolved position-only kernels, used only during graph capture (M=1 decode
//! and 2..=5-row verify).
//!
//! Prepare, append and exact attention entries call the same shared bodies as
//! their by-value entries, which index rows generically; only `past` moves to a
//! pointer (and RoPE to base tables offset by `past` on device). Their device
//! doc comments describe the M=1 decode use; the verify graph launches them with
//! the eager multi-row grids. The split partial has a dedicated multi-row entry.

use super::ops::Args;
use crate::kernels::cuda::driver::{Function, Module};
use anyhow::Result;

pub(super) struct Position<'m, 'ctx> {
    pub(super) prepare: Function<'m, 'ctx>,
    pub(super) append: Function<'m, 'ctx>,
    pub(super) attention: Function<'m, 'ctx>,
    pub(super) split_decode: Function<'m, 'ctx>,
    /// `attention_split_bf16_position`: rows 1..=8, same ABI as `split_decode`.
    pub(super) split_rows: Function<'m, 'ctx>,
    pub(super) past: u64,
}

impl<'m, 'ctx> Position<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>, past: u64) -> Result<Self> {
        Ok(Self {
            prepare: module.function("attention_qk_prepare_position")?,
            append: module.function("attention_kv_append_position")?,
            attention: module.function("causal_attention_bf16_position")?,
            split_decode: module.function("attention_split_decode_bf16_position")?,
            split_rows: module.function("attention_split_bf16_position")?,
            past,
        })
    }
}

/// The exact append/attention ABI replaces the by-value u32 at its original
/// position with a pointer. Preparation instead appends a fifteenth parameter.
pub(super) fn past_argument(args: Args, position: Option<u64>, past: u32) -> Args {
    match position {
        Some(address) => args.ptr(address),
        None => args.u32(past),
    }
}

/// Index of `past` in `attention_v2_plan::Plan::dimensions`.
const SPLIT_PAST: usize = 4;

/// Split partial ABI after q/k/v/workspace. By value: the seven plan dimensions.
/// Device position: the pointer first, then the dimensions without `past`
/// (`attention_split_decode_bf16_position`, KNOWLEDGE/optimizations/attention-v2.md).
pub(super) fn split_dimensions(args: Args, dimensions: [u32; 7], position: Option<u64>) -> Args {
    let args = match position {
        Some(address) => args.ptr(address),
        None => args,
    };
    dimensions
        .iter()
        .enumerate()
        .filter(|&(index, _)| position.is_none() || index != SPLIT_PAST)
        .fold(args, |args, (_, &value)| args.u32(value))
}
