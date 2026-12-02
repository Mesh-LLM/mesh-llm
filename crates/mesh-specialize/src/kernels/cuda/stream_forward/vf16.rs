//! `MESH_SPECIALIZE_KV_V_FP16=on|round` (default `off`): FP16 V cache for the BF16-KV stream
//! forward, bit-identical to the BF16 cache for every reader the stream can launch
//! (`kv_v_format::stream_fp16`, finding `prefill-wave3-vf16-20261114`).
//!
//! Owns classified append handles and cumulative overflow, subnormal-loss, and NaN counters.
//! `on` rejects all counts; `round` accepts subnormal loss. Rejection precedes cursor commit.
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
    /// Three cumulative u32 counters: overflow (including infinity), subnormal loss, NaN.
    inexact: Buffer<'ctx>,
    policy: stream_fp16::Policy,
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
        let inexact = Buffer::new(context, 12)?;
        inexact.upload(&[0; 12])?;
        Ok(Some(Self {
            append,
            inexact,
            policy: stream_fp16::policy()?,
        }))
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
        let counts = self.counts()?;
        ensure!(
            !self.policy.rejects(counts),
            "{}={:?}: appended FP16 V counts: overflow={}, subnormal_loss={}, nan={}; \
             this forward is not committed",
            stream_fp16::ENV,
            self.policy,
            counts[0],
            counts[1],
            counts[2]
        );
        Ok(())
    }

    fn counts(&self) -> Result<[u32; 3]> {
        let mut bytes = [0; 12];
        self.inexact.download(&mut bytes)?;
        Ok(std::array::from_fn(|i| {
            let start = i * 4;
            u32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ])
        }))
    }

    pub(super) fn report(this: Option<&Self>) -> Value {
        let counts = this.map(|v| v.counts()).transpose();
        json!({"env": stream_fp16::ENV, "selected": this.is_some(),
            "policy": this.map(|v| format!("{:?}", v.policy).to_lowercase()),
            "append": stream_fp16::APPEND, "prompt": stream_fp16::PROMPT,
            "split": stream_fp16::SPLIT, "mma": stream_fp16::MMA,
            "overflow_values": counts.as_ref().ok().and_then(|c| c.map(|c| c[0])),
            "subnormal_loss_values": counts.as_ref().ok().and_then(|c| c.map(|c| c[1])),
            "nan_values": counts.as_ref().ok().and_then(|c| c.map(|c| c[2])),
            "counter_error": counts.err().map(|e| e.to_string()),
            "class": "on rejects every counted value; round accepts subnormal loss and rejects overflow or NaN before commit",
            "kv_bytes": "unchanged: FP16 and BF16 are both two bytes"})
    }
}
