use super::super::resident_model::Session;
use super::{
    super::driver::{Function, Module},
    ops::Enqueue,
};
use super::{Head, StreamForward, StreamOutput};
use anyhow::Result;

#[path = "prefill_fp8_quantize.rs"]
mod fp8_selection;

pub(super) fn report(enabled: bool) -> serde_json::Value {
    // Resolution rejects either parser error before a stream can be reported.
    let small = matches!(crate::kernels::prefill_small::enabled(), Ok(true));
    let quantize = match fp8_selection::current() {
        Ok(mode) => serde_json::json!({
            "env": fp8_selection::ENV,
            "mode": format!("{mode:?}"),
            "arithmetic": if mode == fp8_selection::Mode::Reciprocal { "CHANGED" } else { "EXACT" },
            "selected_entries": ([5120, 6144, 17408].map(|width| serde_json::json!({
                "width": width, "entry": fp8_selection::entry(mode, small, true, width),
            }))),
            "other_widths_entry": "fp8_quantize_bf16",
            "decode_verify_entry": "fp8_quantize_bf16",
        }),
        Err(error) => serde_json::json!({"error": error.to_string()}),
    };
    serde_json::json!({
        "env": crate::kernels::prefill_small::ENV,
        "enabled": enabled && small,
        "fp8_quantize": quantize,
        "selection": crate::kernels::prefill_small::ALL.map(|op| {
            serde_json::json!({
                "op": format!("{op:?}"),
                "row_kernel": match op {
                    crate::kernels::prefill_small::SubOp::Fp8Quantize =>
                        quantize["selected_entries"][0]["entry"].clone(),
                    _ => serde_json::json!(crate::kernels::prefill_small::selected(op, small)),
                },
            })
        }),
        "scope": "explicit prefill chunks only; decode/verify and vocabulary head unchanged",
    })
}

/// Whether prefill FP8 activation quantization keeps the exact `div.rn` arithmetic
/// (not the CHANGED reciprocal candidate); fused quantizers require it.
pub(super) fn fp8_quantize_exact() -> Result<bool> {
    Ok(fp8_selection::current()? == fp8_selection::Mode::Exact)
}

impl StreamForward<'_, '_, '_> {
    /// Target MTP chunk forward. A skipped head has no selected token, but the
    /// completed forward still commits its cursor and makes hidden rows exportable.
    pub(super) fn forward_mtp_prompt_chunk(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        final_chunk: bool,
    ) -> Result<Option<StreamOutput>> {
        let policy = if super::head_schedule::mtp_chunk_head()?.mtp_selects_head(false) {
            crate::kernels::prefill_boundary_check::ChunkHead::Run
        } else {
            crate::kernels::prefill_boundary_check::ChunkHead::Skip
        };
        self.forward_mtp_prompt_chunk_with_head(tokens, session, final_chunk, policy)
    }

    pub(super) fn forward_mtp_prompt_chunk_with_head(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        final_chunk: bool,
        policy: crate::kernels::prefill_boundary_check::ChunkHead,
    ) -> Result<Option<StreamOutput>> {
        if policy.selects(final_chunk) {
            return self.forward_prompt_chunk(tokens, session, false).map(Some);
        }
        // Discarded uses the same prefill body as Prefill, not the generic
        // forward's decode/verify body. Neither selection nor logits are read.
        self.execute(tokens, session, Head::Discarded, |_| Ok(()))?;
        Ok(None)
    }

    /// Prompt chunk forward used by every prefill caller. It runs the prefill head variant when
    /// any prefill-only kernel family is loaded (small row kernels, fused attention prep, prefill
    /// residual norm), so those launches can select their candidates; with all three flags off it is
    /// exactly `forward`.
    pub(super) fn forward_prompt_chunk(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        return_logits: bool,
    ) -> Result<StreamOutput> {
        let k = &self.kernels;
        if k.small.is_none()
            && k.attn_prep.is_none()
            && k.prefill_norm.is_none()
            && !k.ninfer_quant.as_ref().is_some_and(|k| k.full.is_some())
        {
            return self.forward(tokens, session, return_logits);
        }
        let ((token, logits), past) = self.execute(tokens, session, Head::Prefill, |forward| {
            Ok((
                forward.read_selection()?,
                return_logits
                    .then(|| forward.download_logits())
                    .transpose()?,
            ))
        })?;
        Ok(StreamOutput {
            token,
            past,
            logits,
        })
    }
}

pub(super) struct Kernels<'m, 'ctx> {
    pub(super) quantize: Function<'m, 'ctx>,
    pub(super) gdn: Function<'m, 'ctx>,
    small_enabled: bool,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        use crate::kernels::prefill_small::SubOp;
        use crate::kernels::prefill_small::selected;
        let small = crate::kernels::prefill_small::enabled()?;
        let mode = fp8_selection::current()?;
        if !small && mode == fp8_selection::Mode::Exact {
            return Ok(None);
        }
        let named =
            |op| selected(op, true).ok_or_else(|| anyhow::anyhow!("{op:?} has no row kernel"));
        Ok(Some(Self {
            quantize: module.function(fp8_selection::entry(mode, small, true, 5120))?,
            gdn: module.function(if small {
                named(SubOp::GdnQkNorm)?
            } else {
                "gdn_qk_norm"
            })?,
            small_enabled: small,
        }))
    }
}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn small(&self) -> Option<&Kernels<'_, '_>> {
        self.prefill
            .then_some(self.kernels.small.as_ref())
            .flatten()
            .filter(|k| k.small_enabled)
    }
    pub(super) fn fp8_quantizer(&self, width: usize) -> &Function<'_, '_> {
        if let Some(kernel) = self.ninfer_fp8_quantizer(width) {
            return kernel;
        }
        match self
            .kernels
            .small
            .as_ref()
            .filter(|_| self.prefill)
            .filter(|_| matches!(width, 5120 | 6144 | 17408))
        {
            Some(k) => &k.quantize,
            None => &self.kernels.fp8_quantize,
        }
    }
}
