use super::super::super::{StreamForward, weights::Block};
use crate::kernels::{cuda::resident_model::Session, kv_dtype::KvDtype};
use anyhow::{Result, ensure};

pub(super) fn admit(stream: &StreamForward<'_, '_, '_>, base: &Session<'_>) -> Result<()> {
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
            && base.cursor.capacity() == 108
            && !base.cursor.is_poisoned()
            && stream.rope.positions == 108
            && stream.max_rows == 106,
        "recovery gate requires unpoisoned base106/capacity108"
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
    ensure!(
        !super::super::super::gdn_fusion_schedule::verify_rows(2)?,
        "recovery gate requires frozen separate M2 preparation"
    );
    let prefill = kernels.gdn_prefill_schedule.select(2);
    ensure!(
        !prefill.is_chunked()
            && !prefill.is_ninfer()
            && kernels.gdn_decode_schedule.uses_ninfer(2, 128)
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
                base.state.pointer(&weights.key_state, 108 * 2048)?;
                base.state.pointer(&weights.value_state, 108 * 2048)?;
            }
        }
    }
    Ok(())
}
