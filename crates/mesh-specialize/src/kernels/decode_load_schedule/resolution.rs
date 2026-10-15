use super::Symbols;
use anyhow::Result;

#[derive(Clone, Copy)]
pub(crate) struct Admission {
    pub(crate) fp8_pair: bool,
    pub(crate) linear_add: bool,
    pub(crate) static_add: bool,
    pub(crate) gdn_conv: bool,
    pub(crate) nvfp4_swiglu: bool,
}

pub(crate) struct Handles<F> {
    pub(crate) fp8_pair: Option<F>,
    pub(crate) linear_add: Option<F>,
    pub(crate) static_add: Option<Vec<F>>,
    pub(crate) gdn_conv: Option<F>,
    pub(crate) nvfp4_swiglu: Option<F>,
}

impl Symbols {
    pub(crate) fn resolve_functions<F>(
        self,
        admission: Admission,
        mut get: impl FnMut(&str) -> Result<F>,
    ) -> Result<Handles<F>> {
        Ok(Handles {
            fp8_pair: admission.fp8_pair.then(|| get(self.fp8_pair)).transpose()?,
            linear_add: admission
                .linear_add
                .then(|| get(self.dynamic_add))
                .transpose()?,
            static_add: admission
                .static_add
                .then(|| {
                    ["fp8_a16_linear_add_decode_k6144", self.add_k17408]
                        .into_iter()
                        .map(&mut get)
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?,
            gdn_conv: admission.gdn_conv.then(|| get(self.gdn_conv)).transpose()?,
            nvfp4_swiglu: admission
                .nvfp4_swiglu
                .then(|| get(self.nvfp4_swiglu))
                .transpose()?,
        })
    }
}

#[cfg(test)]
mod tests;
