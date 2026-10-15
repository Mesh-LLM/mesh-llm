//! Independent, process-fixed load scheduling experiments for decode kernels.
//! SwiGLU and FP8 pair default to loads-first when their prerequisites admit it;
//! GDN convolution and K17408 add default to baseline. Explicit choices never fall back.

use super::decode_codegen::{self, Codegen, Silu};
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

#[cfg(any(target_os = "linux", test))]
pub(crate) mod resolution;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Default,
    Baseline,
    LoadsFirst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    AddK17408,
    GdnConv,
    Fp8Pair,
    Nvfp4Swiglu,
}

const KERNELS: [Kernel; 4] = [
    Kernel::AddK17408,
    Kernel::GdnConv,
    Kernel::Fp8Pair,
    Kernel::Nvfp4Swiglu,
];

impl Kernel {
    fn env(self) -> &'static str {
        match self {
            Self::AddK17408 => "MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN",
            Self::GdnConv => "MESH_SPECIALIZE_GDN_CONV_CODEGEN",
            Self::Fp8Pair => "MESH_SPECIALIZE_FP8_PAIR_CODEGEN",
            Self::Nvfp4Swiglu => "MESH_SPECIALIZE_NVFP4_SWIGLU_CODEGEN",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::AddK17408 => 0,
            Self::GdnConv => 1,
            Self::Fp8Pair => 2,
            Self::Nvfp4Swiglu => 3,
        }
    }

    fn parse(self, value: Option<&str>) -> Result<Schedule> {
        match value {
            None => Ok(Schedule::Default),
            Some("baseline") => Ok(Schedule::Baseline),
            Some("loads-first") => Ok(Schedule::LoadsFirst),
            Some(other) => bail!(
                "{} must be baseline or loads-first (found {other:?})",
                self.env()
            ),
        }
    }

    fn baseline(self, arithmetic: Arithmetic) -> &'static str {
        match self {
            Self::AddK17408 => "fp8_a16_linear_add_decode_k17408",
            Self::Fp8Pair => "fp8_a16_decode_pair",
            Self::GdnConv => arithmetic.symbol("fp8_a16_gdn_conv_decode"),
            Self::Nvfp4Swiglu => arithmetic.symbol("nvfp4_swiglu_a16_act"),
        }
    }

    fn loads_first(self, arithmetic: Arithmetic) -> Result<&'static str> {
        match self {
            Self::AddK17408 => Ok("fp8_a16_linear_add_decode_k17408_loads_first"),
            Self::Fp8Pair => Ok("fp8_a16_decode_pair_loads_first"),
            Self::GdnConv | Self::Nvfp4Swiglu
                if arithmetic.codegen != Codegen::V1 || arithmetic.silu == Silu::Repo =>
            {
                bail!(
                    "{}=loads-first requires {}=v1 and {}=ninfer or decode",
                    self.env(),
                    decode_codegen::ENV,
                    decode_codegen::SILU_ENV
                )
            }
            Self::GdnConv => Ok("fp8_a16_gdn_conv_decode_ninfer_silu_loads_first"),
            Self::Nvfp4Swiglu => Ok("nvfp4_swiglu_a16_act_ninfer_silu_loads_first"),
        }
    }
}

#[derive(Clone, Copy)]
struct Arithmetic {
    codegen: Codegen,
    silu: Silu,
    fp8_pair: bool,
}

impl Arithmetic {
    fn symbol(self, name: &'static str) -> &'static str {
        decode_codegen::symbol_with(name, self.codegen, self.silu)
    }
}

#[derive(Clone, Copy)]
struct Choices([Schedule; 4]);

impl Choices {
    fn parse(values: [Option<&str>; 4]) -> Result<Self> {
        let mut schedules = [Schedule::Baseline; 4];
        for kernel in KERNELS {
            schedules[kernel.index()] = kernel.parse(values[kernel.index()])?;
        }
        Ok(Self(schedules))
    }

    fn resolve(self, arithmetic: Arithmetic) -> Result<Symbols> {
        let Self([add_k17408, gdn_conv, fp8_pair, nvfp4_swiglu]) = self;
        let symbol = |kernel: Kernel| -> Result<&'static str> {
            let schedule = match kernel {
                Kernel::AddK17408 => add_k17408,
                Kernel::GdnConv => gdn_conv,
                Kernel::Fp8Pair => fp8_pair,
                Kernel::Nvfp4Swiglu => nvfp4_swiglu,
            };
            match schedule {
                Schedule::Default => match kernel {
                    Kernel::Fp8Pair if arithmetic.fp8_pair => kernel.loads_first(arithmetic),
                    Kernel::Nvfp4Swiglu
                        if arithmetic.codegen == Codegen::V1 && arithmetic.silu != Silu::Repo =>
                    {
                        kernel.loads_first(arithmetic)
                    }
                    Kernel::AddK17408 | Kernel::GdnConv | Kernel::Fp8Pair | Kernel::Nvfp4Swiglu => {
                        Ok(kernel.baseline(arithmetic))
                    }
                },
                Schedule::Baseline => Ok(kernel.baseline(arithmetic)),
                Schedule::LoadsFirst => kernel.loads_first(arithmetic),
            }
        };
        Ok(Symbols {
            add_k17408: symbol(Kernel::AddK17408)?,
            gdn_conv: symbol(Kernel::GdnConv)?,
            fp8_pair: symbol(Kernel::Fp8Pair)?,
            nvfp4_swiglu: symbol(Kernel::Nvfp4Swiglu)?,
            dynamic_add: arithmetic.symbol("fp8_a16_linear_add_decode"),
        })
    }
}

/// Exact names resolved by a stream executor, including disabled baselines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Symbols {
    pub add_k17408: &'static str,
    pub gdn_conv: &'static str,
    pub fp8_pair: &'static str,
    pub nvfp4_swiglu: &'static str,
    pub dynamic_add: &'static str,
}

impl Symbols {
    pub fn current() -> Result<Self> {
        static CHOICES: OnceLock<Result<Choices, String>> = OnceLock::new();
        static PAIR_ENABLED: OnceLock<bool> = OnceLock::new();
        let choices = CHOICES.get_or_init(|| {
            let mut values = [None, None, None, None];
            for kernel in KERNELS {
                values[kernel.index()] = match std::env::var(kernel.env()) {
                    Ok(value) => Some(value),
                    Err(std::env::VarError::NotPresent) => None,
                    Err(error) => return Err(error.to_string()),
                };
            }
            Choices::parse(values.each_ref().map(|value| value.as_deref()))
                .map_err(|error| error.to_string())
        });
        match choices {
            Ok(choices) => choices.resolve(Arithmetic {
                codegen: decode_codegen::current()?,
                silu: decode_codegen::current_silu()?,
                fp8_pair: super::fp8_decode_schedule::current()?
                    == super::fp8_decode_schedule::Schedule::A16
                    // The executor's pair_enabled() still owns selector validation.
                    && *PAIR_ENABLED.get_or_init(|| {
                        std::env::var("MESH_SPECIALIZE_DECODE_FP8_PAIR").as_deref() != Ok("off")
                    }),
            }),
            Err(error) => Err(anyhow!(error.clone())),
        }
    }
}

#[cfg(test)]
mod tests;
