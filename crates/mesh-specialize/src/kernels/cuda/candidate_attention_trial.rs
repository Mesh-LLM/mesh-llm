use super::driver::{Context, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

mod buffers;
mod execution;
mod fixture;
mod launch;
mod partial;
#[cfg(test)]
mod tests;

pub(super) const CAPACITY: usize = 40960;
pub(super) const SLOTS: usize = if CAPACITY.div_ceil(16) < 85 {
    CAPACITY.div_ceil(16)
} else {
    85
};

#[derive(Clone, Copy, Debug)]
pub(super) enum Candidate {
    M1,
    Fp8,
}

impl Candidate {
    pub(super) const fn entries(self) -> [&'static str; 3] {
        match self {
            Self::M1 => ["attention_split_fine_bf16_v2",
                "attention_split_fine_bf16_v2_position", "attention_split_reduce_bf16"],
            Self::Fp8 => ["attention_split_fine_fp8_v2",
                "attention_split_fine_fp8_v2_position", "attention_split_reduce_bf16"],
        }
    }

    pub(super) fn positions(self, rows: usize) -> Vec<usize> {
        let mut positions = match self {
            Self::M1 => vec![0, 1, 31, 32, 63, 64, 105, 511, 2047, 8191, 32767],
            Self::Fp8 => vec![1, 23, 31, 32, 63, 65, 8190, 32767],
        };
        positions.extend([CAPACITY - rows - 1, CAPACITY - rows]);
        positions
    }
}

pub(crate) fn run_m1(ptx: &str, device: i32) -> Result<Value> {
    run(ptx, device, Candidate::M1)
}

pub(crate) fn run_fp8(ptx: &str, device: i32) -> Result<Value> {
    run(ptx, device, Candidate::Fp8)
}

fn run(ptx: &str, device: i32, candidate: Candidate) -> Result<Value> {
    let context = Context::new(device)?;
    let info = context.info();
    ensure!((info.major, info.minor) == (12, 0), "candidate attention requires SM120");
    let module = Module::load(&context, ptx)?;
    let mut resources = Vec::new();
    for entry in candidate.entries() {
        resources.push(json!({"entry":entry,"resources":module.function(entry)?.resources()?}));
    }
    let rows = match candidate {
        Candidate::M1 => vec![1],
        Candidate::Fp8 => (2..=8).collect(),
    };
    let mut cases = Vec::new();
    for rows in rows {
        for uniform in [true, false] {
            cases.push(execution::run(&context, &module, fixture::Spec {
                candidate, rows, uniform,
            })?);
        }
    }
    Ok(json!({"all_passed":cases.iter().all(|case| case["all_passed"] == true),
        "device":info,"entries":resources,"capacity":CAPACITY,"split_slots":SLOTS,
        "partial_grid":[4,SLOTS,1],"partial_block":[192,1,1],
        "reduce_block":[256,1,1],"dynamic_shared_bytes":0,"partial_fields":258,
        "scale":0.0625,"cases":cases,"model_speed_claim":false,
        "fp8_past_zero":"outside candidate admission; host v1 fallback, not tested as a candidate pass"}))
}
