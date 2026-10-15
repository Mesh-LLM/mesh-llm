//! Private native-MTP norm routing contract, not device or numerical qualification.
//! No allocation, upload, pointer dereference, or enqueue occurs in this module.

use std::ffi::{OsStr, OsString};
use std::sync::OnceLock;

mod admission;
pub(crate) use admission::{Error, Launch, Operands, Parameters, Shape};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_MTP_NORM_KERNEL";

/// Explicit draft choice; neither variant certifies native-MTP execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kernel {
    Legacy,
    V2,
}

/// The raw FP32 ABI slot's device behavior, not proof of successful execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RawOutput {
    Written,
    Ignored,
}

impl Kernel {
    fn parse(value: Option<&OsStr>) -> Result<Self, Error> {
        match value {
            None => Ok(Self::Legacy),
            Some(value) => match value.to_str() {
                Some("legacy") => Ok(Self::Legacy),
                Some("v2") => Ok(Self::V2),
                Some(_) => Err(Error::UnknownSelection),
                None => Err(Error::NonUnicodeSelection),
            },
        }
    }

    /// Existing embedding entry name only; GPU/numerical qualification remains open.
    pub(crate) const fn embedding_symbol(self) -> &'static str {
        match self {
            Self::Legacy => "embedding_norm_bf16",
            Self::V2 => "embedding_norm_bf16_v2",
        }
    }

    /// Existing residual entry name only; GPU/numerical qualification remains open.
    pub(crate) const fn residual_symbol(self) -> &'static str {
        match self {
            Self::Legacy => "residual_norm_bf16",
            Self::V2 => "residual_norm_bf16_v2",
        }
    }

    /// Required CTA size; this does not qualify a device launch.
    pub(crate) const fn threads(self) -> u32 {
        match self {
            Self::Legacy => 256,
            Self::V2 => 512,
        }
    }

    /// V2 ignores raw FP32 output entirely; never certify that slot as written.
    pub(crate) const fn raw_output(self) -> RawOutput {
        match self {
            Self::Legacy => RawOutput::Written,
            Self::V2 => RawOutput::Ignored,
        }
    }

    /// Check scalar admission before allocation; data, ownership and GPU remain unqualified.
    ///
    /// # Errors
    /// Rejects invalid rows, width or epsilon, without falling back to legacy.
    pub(crate) fn parameters(self, shape: Shape) -> Result<Parameters, Error> {
        Parameters::new(self, shape)
    }
}

fn fixed_choice(
    cache: &OnceLock<Result<Kernel, Error>>,
    read: impl FnOnce() -> Option<OsString>,
) -> Result<Kernel, Error> {
    *cache.get_or_init(|| Kernel::parse(read().as_deref()))
}

/// Read only this selector once, caching success or failure for the process.
/// No MTP input, teacher, Q8, borrowed-row or GPU behavior is qualified here.
///
/// # Errors
/// Unknown and non-Unicode values remain errors for the process lifetime.
pub(crate) fn current() -> Result<Kernel, Error> {
    static CHOICE: OnceLock<Result<Kernel, Error>> = OnceLock::new();
    fixed_choice(&CHOICE, || std::env::var_os(ENV))
}

#[cfg(test)]
mod tests;
