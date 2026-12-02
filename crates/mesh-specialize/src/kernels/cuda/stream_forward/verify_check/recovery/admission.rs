use super::super::super::{
    StreamForward,
    gdn_record::{GdnRecord, SPLIT_STATE_ENV},
    weights::Block,
};
use crate::kernels::stream_verify_check::recovery_capture_contract::Width;
use crate::kernels::{cuda::resident_model::Session, kv_dtype::KvDtype};
use anyhow::{Result, ensure};

pub(super) fn admit(
    stream: &StreamForward<'_, '_, '_>,
    base: &Session<'_>,
    width: Width,
) -> Result<()> {
    let shape = &stream.shapes;
    ensure!(
        [
            shape.hidden,
            shape.gdn_key_heads,
            shape.gdn_value_heads,
            shape.gdn_head_width
        ] == [5120, 16, 48, 128],
        "recovery gate GDN geometry unsupported"
    );
    ensure!(
        shape.kv_heads == 4 && shape.attention_width == 256 && shape.query_heads == 24,
        "recovery gate KV geometry unsupported"
    );
    ensure!(
        shape.vocabulary == 248320,
        "recovery gate vocabulary unsupported"
    );
    ensure!(
        base.cursor.past() == 106
            && base.cursor.capacity() == width.capacity()
            && !base.cursor.is_poisoned()
            && stream.rope.positions == width.capacity()
            && stream.max_rows == 106,
        "recovery gate requires unpoisoned base106 and matched physical-width capacity/RoPE"
    );
    ensure!(
        stream.kv_dtype == KvDtype::Bf16
            && base.state.belongs_to(stream.context)
            && stream.arena.belongs_to(stream.context),
        "recovery gate storage/context unsupported"
    );
    stream.v_format.ensure_same_storage(base.state.v_format())?;
    ensure!(
        stream.decode_graph.is_none() && stream.verify_graph.is_none(),
        "recovery gate requires effective eager execution"
    );
    let kernels = &stream.kernels;
    if width == Width::Five {
        ensure!(
            !stream
                .record
                .as_ref()
                .is_some_and(GdnRecord::has_split_record),
            "N5 requires {SPLIT_STATE_ENV}=off to preserve its frozen production record allocation"
        );
        ensure!(
            kernels.norm_kernel_schedule == super::super::super::norm_kernel::Schedule::V2
                && kernels.verify.schedule().is_ninfer()
                && kernels.gdn_fusion_schedule().is_ninfer()
                && kernels.gdn_gating_schedule.applies(shape, width.rows())
                && kernels.gdn_gating_ninfer.is_some()
                && stream.slots.gdn_gating.is_some(),
            "N5 requires frozen effective norm/projection/gating preparation"
        );
        ensure!(
            base.state.extent().1 == 161218560 && stream.gdn_record_bytes() == 170105856,
            "N5 persistent session/production record exceeds frozen allocation contract"
        );
        let verify = kernels.verify.report();
        ensure!(
            verify["handles_resolved"] == true && verify["fp8_pair"]["resolved"] == true,
            "N5 requires resolved frozen paired verify projection"
        );
    }
    ensure!(
        !super::super::super::gdn_fusion_schedule::verify_rows(width.rows())?,
        "recovery gate requires frozen separate verify preparation"
    );
    let prefill = kernels.gdn_prefill_schedule.select(width.rows());
    ensure!(
        !prefill.is_chunked()
            && !prefill.is_ninfer()
            && kernels.gdn_decode_schedule.uses_ninfer(width.rows(), 128)
            && kernels.gdn_recurrent_ninfer.is_some(),
        "recovery gate requires effective selected width128 recurrence"
    );
    ensure!(
        stream
            .record
            .as_ref()
            .is_some_and(|record| record.recovery_admitted()),
        "recovery gate requires effective fused record/batched FMA fold"
    );
    ensure!(
        stream.bound.layers.len() == 64 && base.state.layout().regions.len() == 128,
        "recovery gate requires complete 64-layer/128-region model"
    );
    for (physical, layer) in stream.bound.layers.iter().enumerate() {
        match &layer.block {
            Block::Gdn(weights) => {
                if width == Width::Five {
                    ensure!(
                        weights.f32_params,
                        "N5 requires frozen FP32 gate parameters"
                    );
                    preparation(stream, weights)?;
                }
                ensure!(
                    physical % 4 != 3
                        && weights.history == format!("layers.{physical:02}.gdn.history")
                        && weights.recurrent == format!("layers.{physical:02}.gdn.recurrent"),
                    "wrong GDN layer identity"
                );
                base.state.pointer(&weights.history, 61440)?;
                base.state.pointer(&weights.recurrent, 3145728)?;
            }
            Block::Attention(weights) => {
                ensure!(
                    physical % 4 == 3
                        && weights.key_state == format!("layers.{physical:02}.attention.k")
                        && weights.value_state == format!("layers.{physical:02}.attention.v"),
                    "wrong attention layer identity"
                );
                base.state
                    .pointer(&weights.key_state, width.capacity() * 2048)?;
                base.state
                    .pointer(&weights.value_state, width.capacity() * 2048)?;
            }
        }
    }
    Ok(())
}

fn preparation(
    stream: &StreamForward<'_, '_, '_>,
    weights: &super::super::super::weights::GdnWeights,
) -> Result<()> {
    use super::super::super::{
        verify_schedule::{Kernel, Pointers},
        weights::Arithmetic,
    };
    let slots = &stream.slots.gdn;
    ensure!(
        stream
            .kernels
            .norm_kernel_schedule
            .admits(5120, &[stream.slots.hidden, weights.norm, slots.norm.out]),
        "N5 norm preparation would fall back"
    );
    for (weight, slot, channels) in [
        (&weights.qkv, &slots.qkv, 10240),
        (&weights.z, &slots.z, 6144),
    ] {
        ensure!(
            matches!(weight.arithmetic, Arithmetic::Fp8)
                && weight.width == 5120
                && weight.channels == channels,
            "N5 requires frozen FP8 QKV/Z geometry"
        );
        let pointers = Pointers {
            input: slots.norm.out,
            weight: weight.weight,
            scale: weight.scale,
            values: slot.values,
            raw: slot.raw,
        };
        ensure!(
            stream.kernels.verify.schedule().admit_fp8(
                5,
                [weight.width, weight.channels],
                &pointers
            ) == Some(Kernel::Fp8W16S1),
            "N5 QKV/Z preparation would fall back"
        );
    }
    Ok(())
}
