//! `MESH_SPECIALIZE_KV_V_FP16=on` (default `off`): FP16 V cache for the BF16-KV stream
//! forward, bit-identical to the BF16 cache for every reader the stream can launch
//! (`kv_v_format::stream_fp16`, finding `prefill-wave3-vf16-20261114`).
//!
//! This owns the guarded append handles and the device counter of V elements whose FP16 word
//! does not read back as their BF16 value. The counter is never reset: once nonzero, every
//! later forward of the forward object fails before its cursor commits, because the BF16
//! source of a rounded V element no longer exists and no reader may silently consume it.
use super::{
    graph_position::past_argument,
    ops::{Args, to_u32},
    split_attention::SplitAttention,
};
use super::{layers::Step, ops::Enqueue, prompt_attention::PromptAttention};
use crate::kernels::{
    attention_profile::Profile,
    cuda::driver::{Buffer, Context, Function, Module},
    kv_v_format::{CacheAccess, SessionVFormat, Writer, stream_fp16},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

/// Process-fixed selector (errors on malformed values).
pub(super) fn selected() -> Result<bool> {
    Ok(stream_fp16::selected()?)
}

/// The constructed attention readers whose V contract `on` must cover.
pub(super) struct Selection<'a, 'm, 'ctx> {
    pub(super) profile: Profile,
    pub(super) split: Option<&'a SplitAttention<'m, 'ctx>>,
    pub(super) prompt: Option<&'a PromptAttention<'m, 'ctx>>,
}

pub(super) struct Vf16<'m, 'ctx> {
    /// Guarded append, `[by value, device position]`.
    append: [Function<'m, 'ctx>; 2],
    /// One u32: V elements appended so far whose FP16 readback differs from BF16.
    inexact: Buffer<'ctx>,
}

impl<'m, 'ctx> Vf16<'m, 'ctx> {
    /// `None` under `off`. Under `on`, checks the whole reader stack before any allocation
    /// of session state can receive this format.
    pub(super) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        v_format: &SessionVFormat,
        selection: Selection<'_, '_, '_>,
    ) -> Result<Option<Self>> {
        if !selected()? {
            return Ok(None);
        }
        let split = selection.split;
        stream_fp16::Stack {
            bf16_kv: crate::kernels::kv_dtype::current()?
                == crate::kernels::kv_dtype::KvDtype::Bf16,
            split_decode_profile: selection.profile == Profile::SplitDecode && split.is_some(),
            decode_v2: split.is_some_and(SplitAttention::vf16_decode),
            verify_fine_v2: split.is_some_and(SplitAttention::vf16_verify),
            verify_qcache: split.is_some_and(SplitAttention::qcache_selected),
            canonical_verify: split.is_some_and(SplitAttention::canonical_selected),
            prompt_tiled_ninfer: selection.prompt.is_some_and(PromptAttention::vf16),
        }
        .ensure()?;
        let append = [
            module.function(v_format.entry(CacheAccess::Write(Writer::AppendFp16Guarded))?)?,
            module
                .function(v_format.entry(CacheAccess::Write(Writer::AppendFp16GuardedPosition))?)?,
        ];
        let inexact = Buffer::new(context, 4)?;
        inexact.upload(&[0; 4])?;
        Ok(Some(Self { append, inexact }))
    }

    /// The append launch: `attention_kv_append[_position]`'s ABI plus the counter.
    pub(super) fn append(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        [k, v, key_state, value_state]: [u64; 4],
        [rows, kv_heads, width]: [usize; 3],
        step: &Step,
    ) -> Result<()> {
        let args = Args::new()
            .ptrs(&[k, v, key_state, value_state])
            .u32(to_u32(rows)?)
            .u32(to_u32(kv_heads)?)
            .u32(to_u32(width)?);
        let args = past_argument(args, e.position.map(|p| p.past), to_u32(step.past)?)
            .u32(to_u32(step.capacity)?)
            .ptr(self.inexact.pointer());
        e.launch(
            &self.append[usize::from(e.position.is_some())],
            [to_u32((rows * kv_heads * width).div_ceil(256))?, 1, 1],
            [256, 1, 1],
            args,
        )
    }

    /// After a forward completed and before its cursor commits.
    pub(super) fn check(&self) -> Result<()> {
        let count = self.count()?;
        ensure!(
            count == 0,
            "{}=on: {count} appended V value(s) are not exact in FP16 (|v| >= 65536, \
             BF16 subnormal-range bits FP16 cannot hold, or NaN); FP16-V readers would \
             differ from BF16, so this forward is not committed",
            stream_fp16::ENV
        );
        Ok(())
    }

    fn count(&self) -> Result<u32> {
        let mut bytes = [0; 4];
        self.inexact.download(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub(super) fn report(this: Option<&Self>) -> Value {
        json!({"env": stream_fp16::ENV, "selected": this.is_some(),
            "append": stream_fp16::APPEND, "prompt": stream_fp16::PROMPT,
            "split": stream_fp16::SPLIT, "mma": stream_fp16::MMA,
            "inexact_values": this.map(|v| v.count().ok()),
            "class": "EXACT while inexact_values == 0; a nonzero count fails the forward before commit",
            "kv_bytes": "unchanged: FP16 and BF16 are both two bytes"})
    }
}
