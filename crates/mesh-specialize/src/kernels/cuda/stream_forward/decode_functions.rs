use super::{fp8_a16, fp8_residual_schedule, gdn_fusion_schedule};
use crate::kernels::{
    decode_load_schedule::{
        Symbols,
        resolution::{Admission, Handles},
    },
    fp8_decode_schedule::{self, Schedule},
    nvfp4_swiglu_schedule,
};
use anyhow::Result;

pub(super) struct DecodeFunctions<F> {
    pub(super) symbols: Symbols,
    pub(super) handles: Handles<F>,
    pub(super) fp8_decode_schedule: Schedule,
    pub(super) vector16: Option<F>,
    pub(super) a16: Option<F>,
    pub(super) fp8_residual_schedule: fp8_residual_schedule::Schedule,
    pub(super) fp8_add_decode: fp8_a16::AddDecode,
    pub(super) gdn_fusion_schedule: gdn_fusion_schedule::Schedule,
    pub(super) gdn_norm_gating: Option<F>,
    pub(super) nvfp4_swiglu_schedule: nvfp4_swiglu_schedule::Schedule,
}

impl<F> DecodeFunctions<F> {
    pub(super) fn resolve(mut get: impl FnMut(&str) -> Result<F>) -> Result<Self> {
        let symbols = Symbols::current()?;
        let fp8_decode_schedule = fp8_decode_schedule::current()?;
        let fp8_residual_schedule = fp8_residual_schedule::current()?;
        let fp8_add_decode = fp8_a16::add_decode()?;
        let gdn_fusion_schedule = gdn_fusion_schedule::current()?;
        let nvfp4_swiglu_schedule = nvfp4_swiglu_schedule::current()?;
        let admission = Admission {
            fp8_pair: fp8_decode_schedule == Schedule::A16 && fp8_a16::pair_enabled()?,
            linear_add: fp8_residual_schedule.is_fused(),
            static_add: fp8_residual_schedule.is_fused()
                && fp8_add_decode == fp8_a16::AddDecode::Static,
            gdn_conv: gdn_fusion_schedule.is_ninfer(),
            nvfp4_swiglu: nvfp4_swiglu_schedule == nvfp4_swiglu_schedule::Schedule::A16,
        };
        let handles = symbols.resolve_functions(admission, &mut get)?;
        let vector16 = (fp8_decode_schedule == Schedule::Vector16)
            .then(|| get(fp8_decode_schedule::VECTOR16_KERNEL))
            .transpose()?;
        let a16 = (fp8_decode_schedule == Schedule::A16)
            .then(|| get(fp8_decode_schedule::A16_KERNEL))
            .transpose()?;
        let gdn_norm_gating = gdn_fusion_schedule
            .is_ninfer()
            .then(|| get(gdn_fusion_schedule::NORM_GATING_KERNEL))
            .transpose()?;
        Ok(Self {
            symbols,
            handles,
            fp8_decode_schedule,
            vector16,
            a16,
            fp8_residual_schedule,
            fp8_add_decode,
            gdn_fusion_schedule,
            gdn_norm_gating,
            nvfp4_swiglu_schedule,
        })
    }
}
