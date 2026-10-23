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
        "scope": "explicit prefill chunks only; decode/verify and vocabulary head unchanged",
    })
}

impl StreamForward<'_, '_, '_> {
    pub(super) fn forward_prefill(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        return_logits: bool,
    ) -> Result<StreamOutput> {
        if self.kernels.small.is_none() {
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
    pub(super) prepare: Function<'m, 'ctx>,
    pub(super) gate: Function<'m, 'ctx>,
    pub(super) norm: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        if !crate::kernels::prefill_small::enabled()? {
            return Ok(None);
        }
        let [q, g, p, a, n] = crate::kernels::prefill_small::NAMES;
        Ok(Some(Self {
            quantize: module.function(q)?,
            gdn: module.function(g)?,
            prepare: module.function(p)?,
            gate: module.function(a)?,
            norm: module.function(n)?,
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
