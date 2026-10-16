//! Operator check for the opt-in NVFP4 A16 down-projection linear-add decode kernel.
use super::probe;
use crate::command::DynResult;

pub(super) fn run(args: &[String]) -> DynResult<()> {
    probe::run_probe(
        args,
        mesh_specialize::kernels::nvfp4_a16_down_check::nvfp4_a16_down_trial,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn invalid_arguments_are_rejected_before_file_or_gpu_access() {
        assert!(run(&[]).is_err());
        assert!(
            run(&args(&[
                "--device", "0", "--ptx", "unused", "--output", "unused"
            ]))
            .is_err()
        );
    }
}
