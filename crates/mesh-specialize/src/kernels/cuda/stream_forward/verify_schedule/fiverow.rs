//! `MESH_SPECIALIZE_FIVEROW_PROJ=on`: one EXACT segmented launch for the five-row GDN
//! `qkv`+`z` and attention `q`+gate/`k`/`v` projections (see
//! `kernels/verify_fiverow_projection.rs`). Every segment must be the K=5120 sliced-K
//! selection it replaces, so outputs equal `fp8_a16_small_t_w16s1` bit for bit.
use super::super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::{Arithmetic, ProjectionWeights},
};
use super::{Kernel, Pointers, Schedule};
use crate::kernels::{
    cuda::driver::{Function, Module},
    verify_fiverow_projection as selection,
};
use anyhow::{Context as _, Result};
use serde_json::{Value, json};
use std::cell::Cell;

pub(super) struct Fiverow<'m, 'ctx> {
    requested: bool,
    function: Option<Function<'m, 'ctx>>,
    gdn: Cell<usize>,
    attention: Cell<usize>,
}

impl<'m, 'ctx> Fiverow<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>, schedule: Schedule) -> Result<Self> {
        let requested = selection::current()?;
        let function = (requested && schedule.is_ninfer())
            .then(|| module.function(selection::KERNEL))
            .transpose()
            .context("resolve five-row projection kernel")?;
        Ok(Self {
            requested,
            function,
            gdn: Cell::new(0),
            attention: Cell::new(0),
        })
    }

    pub(super) fn report(&self) -> Result<Value> {
        Ok(json!({
            "env": selection::ENV, "requested": if self.requested { "on" } else { "off" },
            "classification": "EXACT", "kernel": selection::KERNEL,
            "resolved": self.function.is_some(),
            "gdn_enqueues": self.gdn.get(), "attention_enqueues": self.attention.get(),
            "counts_are": "successful host enqueues including capture, excluding graph replays",
            "live_scope": "noncanonical ninfer verify, FP8, T5, K5120: GDN [10240,6144] and attention [12288,1024,1024] where every segment selects fp8_a16_small_t_w16s1",
            "block": [selection::THREADS, 1, 1], "grid": "[sum(N)/16,1,1]", "static_shared_bytes": 8192,
            "resources": self.function.as_ref().map(Function::resources).transpose()?,
        }))
    }
}

type Segment<'a> = (&'a ProjectionWeights, &'a ProjectionSlots);

impl Enqueue<'_, '_, '_, '_> {
    /// Launch all segments in one grid when admitted, and report whether it did.
    pub(in crate::kernels::cuda::stream_forward) fn verify_fiverow(
        &self,
        segments: &[Segment<'_>],
        input: u64,
        rows: usize,
    ) -> Result<bool> {
        let verify = &self.kernels.verify;
        let candidate = &verify.fiverow;
        let Some(function) = candidate.function.as_ref() else {
            return Ok(false);
        };
        let channels: Vec<usize> = segments.iter().map(|(w, _)| w.channels).collect();
        let attention = segments.len() == selection::ATTENTION.len();
        if self.canonical
            || segments.len() > selection::MAX_SEGMENTS
            || (attention && verify.attention_w4.requested)
            || !selection::admits(candidate.requested, rows, segments[0].0.width, &channels)
        {
            return Ok(false);
        }
        let admitted = |(w, s): &Segment<'_>| {
            matches!(w.arithmetic, Arithmetic::Fp8)
                && w.width == segments[0].0.width
                && !verify.gdn_projection.selected(verify.schedule, rows, w)
                && verify.schedule.admit_fp8(
                    rows,
                    [w.width, w.channels],
                    &Pointers {
                        input,
                        weight: w.weight,
                        scale: w.scale,
                        values: s.values,
                        raw: s.raw,
                    },
                ) == Some(Kernel::Fp8W16S1)
        };
        if !segments.iter().all(admitted) {
            return Ok(false);
        }
        let mut args = Args::new().ptr(input);
        for index in 0..selection::MAX_SEGMENTS {
            args = match segments.get(index) {
                Some((w, s)) => args
                    .ptrs(&[w.weight, w.scale, s.values, s.raw])
                    .u32(to_u32(w.channels)?),
                None => args.ptrs(&[0, 0, 0, 0]).u32(0),
            };
        }
        let args = args.u32(to_u32(segments[0].0.width)?).u32(to_u32(rows)?);
        let grid = to_u32(channels.iter().sum::<usize>() / selection::ROWS_PER_CTA)?;
        self.launch(function, [grid, 1, 1], [selection::THREADS, 1, 1], args)?;
        let counter = if attention {
            &candidate.attention
        } else {
            &candidate.gdn
        };
        counter.set(counter.get().saturating_add(1));
        Ok(true)
    }
}

/// Outputs the segmented launch writes at the first segment's template step.
const EARLY_OUTPUTS: [(&str, &[&str]); 2] = [
    ("gdn.qkv.values", &["gdn.z.values", "gdn.z.raw"]),
    (
        "attn.q.values",
        &["attn.k.values", "attn.k.raw", "attn.v.values", "attn.v.raw"],
    ),
];

/// The segmented launch writes later segments' outputs at the first segment's step,
/// earlier than the template ops that first wrote them; start their intervals there so
/// nothing live at that step can alias them. Its only input (the shared norm output) is
/// already read through the last segment's step. Lifetimes only grow; every name is
/// validated before any mutation.
pub(super) fn prepare_selected(specs: &mut [super::BufferSpec]) -> Result<()> {
    if selection::current()? {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

fn extend_lifetimes(specs: &mut [super::BufferSpec]) -> Result<()> {
    let first = |specs: &[super::BufferSpec], name: &str| {
        specs
            .iter()
            .find(|spec| spec.name == name)
            .map(|spec| spec.first)
            .with_context(|| format!("five-row projection plan is missing {name}"))
    };
    let mut steps = Vec::new();
    for (anchor, outputs) in EARLY_OUTPUTS {
        let step = first(specs, anchor)?;
        for name in outputs {
            first(specs, name)?;
            steps.push((*name, step));
        }
    }
    for (name, step) in steps {
        for spec in specs.iter_mut().filter(|spec| spec.name == name) {
            spec.first = spec.first.min(step);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::{
        plan::ArenaPlan,
        program::{Shapes, forward_program},
    };
    use super::*;

    fn qwen() -> Shapes {
        Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248_320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        }
    }

    #[test]
    fn early_outputs_are_disjoint_from_everything_live_at_their_write_step() {
        for rows in [2, 5, 16, 512] {
            let original = forward_program(&qwen(), rows, false).unwrap();
            let mut specs = original.clone();
            extend_lifetimes(&mut specs).unwrap();
            for (before, after) in original.iter().zip(&specs) {
                assert!(after.first <= before.first && after.last == before.last);
            }
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            let find = |name: &str| specs.iter().find(|s| s.name == name).unwrap();
            for (anchor, outputs) in EARLY_OUTPUTS {
                let step = find(anchor).first;
                let input = find(if anchor.starts_with("gdn") {
                    "gdn.norm.out"
                } else {
                    "attn.norm.out"
                });
                assert!(input.first <= step);
                for name in outputs {
                    let output = find(name);
                    assert!(input.last >= output.first.max(step), "{name}");
                    assert_eq!(output.first, step, "{name} at {rows}");
                    for other in specs
                        .iter()
                        .filter(|s| s.name != *name && s.first <= step && step <= s.last)
                    {
                        let (a, b) = (plan.get(name).unwrap(), plan.get(&other.name).unwrap());
                        assert!(
                            a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset,
                            "{name} aliases {} at {rows}",
                            other.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn missing_buffer_is_rejected_before_any_mutation() {
        for missing in [
            "gdn.qkv.values",
            "gdn.z.raw",
            "attn.q.values",
            "attn.v.values",
        ] {
            let mut specs = forward_program(&qwen(), 5, false).unwrap();
            specs.retain(|spec| spec.name != missing);
            let before = specs.clone();
            assert!(extend_lifetimes(&mut specs).is_err(), "{missing}");
            assert_eq!(specs, before, "{missing}");
        }
    }
}
