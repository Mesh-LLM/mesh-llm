use super::super::resident_model::Session;
use super::{
    super::driver::{Function, Module},
    ops::Enqueue,
};
use super::{Head, StreamForward, StreamOutput};
use anyhow::Result;

pub(super) fn report(enabled: bool) -> serde_json::Value {
    serde_json::json!({
        "env": crate::kernels::prefill_small::ENV,
        "enabled": enabled,
        "selection": crate::kernels::prefill_small::ALL.map(|op| {
            serde_json::json!({
                "op": format!("{op:?}"),
                "row_kernel": crate::kernels::prefill_small::selected(op, true),
            })
        }),
        "scope": "explicit prefill chunks only; decode/verify and vocabulary head unchanged",
    })
}

impl StreamForward<'_, '_, '_> {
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
        if k.small.is_none() && k.attn_prep.is_none() && k.prefill_norm.is_none() {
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
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        use crate::kernels::prefill_small::{SubOp, selected};
        if !crate::kernels::prefill_small::enabled()? {
            return Ok(None);
        }
        let named =
            |op| selected(op, true).ok_or_else(|| anyhow::anyhow!("{op:?} has no row kernel"));
        Ok(Some(Self {
            quantize: module.function(named(SubOp::Fp8Quantize)?)?,
            gdn: module.function(named(SubOp::GdnQkNorm)?)?,
        }))
    }
}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn small(&self) -> Option<&Kernels<'_, '_>> {
        self.prefill
            .then_some(self.kernels.small.as_ref())
            .flatten()
    }
    pub(super) fn fp8_quantizer(&self, width: usize) -> &Function<'_, '_> {
        match self
            .small()
            .filter(|_| matches!(width, 5120 | 6144 | 17408))
        {
            Some(k) => &k.quantize,
            None => &self.kernels.fp8_quantize,
        }
    }
}
