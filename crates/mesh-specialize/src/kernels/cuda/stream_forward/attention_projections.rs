use super::{
    fp8_prefill_sliced,
    ops::Enqueue,
    program::{AttentionSlots, ProjectionSlots},
    weights::{AttentionWeights, ProjectionWeights},
};
use anyhow::{Result, bail};
use std::sync::OnceLock;

const SLICED_ENV: &str = "MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED";

fn parse_sliced(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(value) => bail!("{SLICED_ENV} must be on or off, got {value:?}"),
    }
}

fn sliced_enabled() -> Result<bool> {
    static ENABLED: OnceLock<Result<bool, String>> = OnceLock::new();
    match ENABLED.get_or_init(|| match std::env::var(SLICED_ENV) {
        Ok(value) => parse_sliced(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(enabled) => Ok(*enabled),
        Err(error) => bail!("{error}"),
    }
}

fn sliced_admits(
    enabled: bool,
    canonical: bool,
    resolved: bool,
    matrices: [(&ProjectionWeights, &ProjectionSlots); 3],
    input: u64,
    rows: usize,
) -> bool {
    enabled
        && !canonical
        && (9..=11).contains(&rows)
        && matrices.into_iter().any(|(weight, slots)| {
            fp8_prefill_sliced::admitted(resolved, weight, input, slots, rows).is_some()
        })
}

/// Request BF16 from the norm producer before any opted-in sliced consumer is enqueued.
pub(super) fn retain_for_sliced(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &AttentionWeights,
    a: &AttentionSlots,
    rows: usize,
) -> Result<bool> {
    Ok(sliced_admits(
        sliced_enabled()?,
        e.canonical,
        e.kernels.fp8_prefill_sliced.is_some(),
        [(&w.q, &a.q), (&w.k, &a.k), (&w.v, &a.v)],
        a.norm.out,
        rows,
    ))
}

pub(super) fn enqueue(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &AttentionWeights,
    a: &AttentionSlots,
    rows: usize,
    first: Option<[u64; 2]>,
    retained_for_sliced: bool,
) -> Result<()> {
    let triple = [(&w.q, &a.q), (&w.k, &a.k), (&w.v, &a.v)];
    if e.fp8_prefill_triple(triple, a.norm.out, rows, first)?
        || e.verify_fiverow(&triple, a.norm.out, rows)?
    {
        return Ok(());
    }
    // Shared codes may coexist with BF16 only after the producer honored retention.
    if !(retained_for_sliced
        && !e.canonical
        && e.fp8_prefill_sliced(&w.q, a.norm.out, &a.q, rows)?)
    {
        e.projection_with_input(&w.q, a.norm.out, &a.q, rows, first)?;
    }
    let fused_quant = e.fused_quant_admits(rows, w.q.width)?;
    let shared = first.filter(|_| fused_quant || e.kernels.fp8_quantize_schedule.reuses_inputs());
    let pair = [(&w.k, &a.k), (&w.v, &a.v)];
    if !e.verify_fp8_pair(pair, a.norm.out, rows)?
        && !e.fp8_prefill_pair(pair, a.norm.out, rows, shared)?
        && !e.fp8_a16_pair(pair, a.norm.out, rows)?
    {
        for (weight, slots) in pair {
            if !(retained_for_sliced
                && !e.canonical
                && e.fp8_prefill_sliced(weight, a.norm.out, slots, rows)?)
            {
                e.projection_with_input(weight, a.norm.out, slots, rows, shared)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::stream_forward::weights::Arithmetic;

    #[test]
    fn sliced_attention_is_opt_in() {
        assert!(!parse_sliced(None).unwrap());
        assert!(!parse_sliced(Some("off")).unwrap());
        assert!(parse_sliced(Some("on")).unwrap());
        for value in ["", "ON", "true", "1", "invalid"] {
            assert!(parse_sliced(Some(value)).is_err());
        }
    }

    #[test]
    fn retention_matches_shared_admission_only_in_the_attention_window() {
        let weights = [12288, 1024, 1024].map(|channels| ProjectionWeights {
            weight: 16,
            scale: 32,
            width: 5120,
            channels,
            arithmetic: Arithmetic::Fp8,
        });
        let slots = ProjectionSlots {
            codes: 64,
            scales: 80,
            effective: 0,
            values: 96,
            raw: 112,
        };
        let matrices = weights.each_ref().map(|weight| (weight, &slots));
        for rows in 0..=25 {
            let retained = sliced_admits(true, false, true, matrices, 128, rows);
            assert_eq!(retained, (9..=11).contains(&rows), "rows={rows}");
            if retained {
                for (weight, slots) in matrices {
                    assert!(fp8_prefill_sliced::admitted(true, weight, 128, slots, rows).is_some());
                }
            }
            assert!(!sliced_admits(false, false, true, matrices, 128, rows));
            assert!(!sliced_admits(true, true, true, matrices, 128, rows));
            assert!(!sliced_admits(true, false, false, matrices, 128, rows));
            assert!(!sliced_admits(true, false, true, matrices, 129, rows));
        }
    }

    #[test]
    fn retention_is_required_when_any_one_consumer_admits() {
        let unsupported = ProjectionWeights {
            weight: 16,
            scale: 32,
            width: 5120,
            channels: 17408,
            arithmetic: Arithmetic::Fp8,
        };
        let admitted = ProjectionWeights {
            channels: 1024,
            ..unsupported
        };
        let slots = ProjectionSlots {
            codes: 64,
            scales: 80,
            effective: 0,
            values: 96,
            raw: 112,
        };
        for rows in 9..=11 {
            let mut matrices = [(&unsupported, &slots); 3];
            assert!(!sliced_admits(true, false, true, matrices, 128, rows));
            for index in 0..3 {
                matrices[index] = (&admitted, &slots);
                assert!(sliced_admits(true, false, true, matrices, 128, rows));
                matrices[index] = (&unsupported, &slots);
            }
        }
    }
}
