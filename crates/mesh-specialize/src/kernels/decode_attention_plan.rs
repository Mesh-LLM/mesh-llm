//! Host-only BF16 M=1 launch planning. No CUDA dispatch or arithmetic oracle.
//! Unset selects v2 with BF16 KV and falls back to v1 with FP8 KV. Explicit v2
//! requires BF16 KV. The requested selection, including errors, is process-fixed.
use super::attention_v2_plan::{self, MAX_SPLITS, PARTIAL_FLOATS, QUERY_HEADS};
use super::kv_dtype::KvDtype;
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kernel {
    V1,
    V2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Schedule {
    Default,
    V1,
    V2,
}

impl Schedule {
    pub(crate) fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value {
            None => Ok(Self::Default),
            Some(value) => match value.to_str() {
                Some("v1") => Ok(Self::V1),
                Some("v2") => Ok(Self::V2),
                Some(other) => bail!("{ENV} must be v1 or v2 (found {other:?})"),
                None => bail!("{ENV} must be Unicode v1 or v2"),
            },
        }
    }

    /// Resolve the requested schedule without changing explicit-v2 admission.
    pub(crate) fn resolve(self, kv: KvDtype) -> Result<Kernel> {
        match (self, kv) {
            (Self::Default, KvDtype::Bf16) | (Self::V2, KvDtype::Bf16) => Ok(Kernel::V2),
            (Self::Default, KvDtype::Fp8) | (Self::V1, _) => Ok(Kernel::V1),
            (Self::V2, KvDtype::Fp8) => bail!("{ENV}=v2 requires BF16 KV"),
        }
    }
}

impl Kernel {
    #[cfg(target_os = "linux")]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V2 => "v2",
        }
    }
}

/// Freeze success or failure on first access; never consult the verify selector.
#[cfg(target_os = "linux")]
pub(crate) fn from_env() -> Result<Schedule> {
    static SELECTED: OnceLock<Result<Schedule, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || {
        Schedule::parse(std::env::var_os(ENV).as_deref())
    })
}

fn fixed_selection(
    selected: &OnceLock<Result<Schedule, String>>,
    read: impl FnOnce() -> Result<Schedule>,
) -> Result<Schedule> {
    match selected.get_or_init(|| read().map_err(|error| error.to_string())) {
        Ok(kernel) => Ok(*kernel),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Replay positions are `past..max_length`; lengths are positions plus one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReplayInterval {
    pub past: usize,
    pub capacity: usize,
    pub max_length: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Position {
    Eager,
    Device,
}

/// Immutable M=1 wrapper; the returned base-plan copy cannot change this stride.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    kernel: Kernel,
    interval: ReplayInterval,
    launch: attention_v2_plan::Plan,
}

impl Plan {
    pub(crate) fn new(kernel: Kernel, interval: ReplayInterval) -> Result<Self> {
        let mut launch =
            attention_v2_plan::Plan::new(1, interval.past, interval.capacity, interval.max_length)?;
        match kernel {
            Kernel::V1 => {}
            Kernel::V2 => {
                let slots = interval.max_length.div_ceil(16).min(MAX_SPLITS);
                launch.split_slots = slots;
                launch.partial_grid = [4, u32::try_from(slots)?, 1];
                launch.workspace_bytes = QUERY_HEADS
                    .checked_mul(slots)
                    .and_then(|count| count.checked_mul(PARTIAL_FLOATS))
                    .and_then(|count| count.checked_mul(size_of::<f32>()))
                    .ok_or_else(|| anyhow!("decode attention workspace overflow"))?;
            }
        }
        Ok(Self {
            kernel,
            interval,
            launch,
        })
    }

    #[cfg(target_os = "linux")]
    pub(crate) const fn kernel(self) -> Kernel {
        self.kernel
    }

    pub(crate) const fn launch_plan(self) -> attention_v2_plan::Plan {
        self.launch
    }

    pub(crate) fn dimensions(self) -> [u32; 7] {
        self.launch.dimensions()
    }

    pub(crate) const fn partial_kernel(self, position: Position) -> &'static str {
        match (self.kernel, position) {
            (Kernel::V1, Position::Eager) => "attention_split_decode_bf16",
            (Kernel::V1, Position::Device) => "attention_split_decode_bf16_position",
            (Kernel::V2, Position::Eager) => "attention_split_fine_bf16_v2",
            (Kernel::V2, Position::Device) => "attention_split_fine_bf16_v2_position",
        }
    }

    pub(crate) const fn partial_block(self) -> [u32; 3] {
        [192, 1, 1]
    }

    pub(crate) const fn reduce_kernel(self) -> &'static str {
        "attention_split_reduce_bf16"
    }

    pub(crate) const fn reduce_block(self) -> [u32; 3] {
        [256, 1, 1]
    }

    /// Validate a replay before enqueue; the device entry reads the actual position.
    /// Slots beyond this count must be overwritten with [-inf, 0, 0..] every launch.
    pub(crate) fn active_splits(self, past: usize) -> Result<usize> {
        let length = past
            .checked_add(1)
            .ok_or_else(|| anyhow!("length overflow"))?;
        ensure!(
            past >= self.interval.past && length <= self.interval.max_length,
            "decode attention position outside frozen replay interval"
        );
        match self.kernel {
            Kernel::V1 => attention_v2_plan::split_count(length),
            Kernel::V2 => Ok(length.div_ceil(32).min(self.launch.split_slots)),
        }
    }
}

#[cfg(test)]
#[path = "decode_attention_plan/tests.rs"]
mod tests;
