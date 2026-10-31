use super::{ops::Enqueue, program::AttentionSlots, weights::AttentionWeights};
use anyhow::Result;

pub(super) fn enqueue(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &AttentionWeights,
    a: &AttentionSlots,
    rows: usize,
    first: Option<[u64; 2]>,
) -> Result<()> {
    let triple = [(&w.q, &a.q), (&w.k, &a.k), (&w.v, &a.v)];
    if e.fp8_prefill_triple(triple, a.norm.out, rows, first)?
        || e.verify_fiverow(&triple, a.norm.out, rows)?
    {
        return Ok(());
    }
    if !e.verify_attention_w4(&w.q, a.norm.out, &a.q, rows)? {
        e.projection_with_input(&w.q, a.norm.out, &a.q, rows, first)?;
    }
    let fused_quant = e.fused_quant_admits(rows, w.q.width)?;
    let shared = first.filter(|_| fused_quant || e.kernels.fp8_quantize_schedule.reuses_inputs());
    let pair = [(&w.k, &a.k), (&w.v, &a.v)];
    if !e.verify_fp8_pair(pair, a.norm.out, rows)?
        && !e.fp8_prefill_pair(pair, a.norm.out, rows, shared)?
        && !e.fp8_a16_pair(pair, a.norm.out, rows)?
    {
        e.projection_with_input(&w.k, a.norm.out, &a.k, rows, shared)?;
        e.projection_with_input(&w.v, a.norm.out, &a.v, rows, shared)?;
    }
    Ok(())
}
