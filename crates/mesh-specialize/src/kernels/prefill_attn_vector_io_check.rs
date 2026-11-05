//! Operator check: the vector-I/O producer must match v3 bit for bit (EXACT).
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_prompt_mma_trial::vector_io::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill attention vector-I/O qualification requires Linux SM120a");
    }
}

/// Operator check: the split-loop producer must match vio bit for bit (EXACT).
pub fn run_split_loop(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_prompt_mma_trial::vector_io::run_split_loop(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill attention split-loop qualification requires Linux SM120a");
    }
}

/// Compare matching producers from separately loaded frozen and candidate modules.
/// The original `run` API and its single-module v3/VIO behavior are unchanged.
pub fn run_with_control(
    ptx: &str,
    control_ptx: &str,
    device: i32,
) -> anyhow::Result<serde_json::Value> {
    let provenance = module_provenance(ptx, control_ptx)?;
    #[cfg(target_os = "linux")]
    {
        let mut report = match super::cuda::kv_fp8_prompt_mma_trial::vector_io::run_dual(
            ptx,
            control_ptx,
            device,
        ) {
            Ok(report) => report,
            Err(error) => serde_json::json!({"all_passed":false,"error":error.to_string()}),
        };
        report["modules"] = provenance;
        Ok(report)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (provenance, device);
        anyhow::bail!("prefill attention dual-module qualification requires Linux SM120a");
    }
}

fn module_provenance(ptx: &str, control: &str) -> anyhow::Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    anyhow::ensure!(
        !ptx.is_empty() && !control.is_empty(),
        "PTX inputs must be nonempty"
    );
    anyhow::ensure!(
        ptx != control,
        "frozen control and candidate PTX must differ"
    );
    let digest = |text: &str| hex::encode(Sha256::digest(text.as_bytes()));
    Ok(serde_json::json!({
        "control":{"role":"frozen_old","ptx_sha256":digest(control)},
        "candidate":{"role":"candidate","ptx_sha256":digest(ptx)},
        "loading":"separate Module::load calls in one Context",
        "hash_scope":"supplied UTF-8 PTX bytes before module loading",
    }))
}

/// Byte-exact comparison of two device downloads; `all_passed` requires equal, non-empty data.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn identical(candidate: &[u8], control: &[u8]) -> serde_json::Value {
    let mismatched = candidate
        .iter()
        .zip(control)
        .filter(|(a, b)| a != b)
        .count();
    let same_length = candidate.len() == control.len();
    serde_json::json!({"bytes":candidate.len(),"mismatched_bytes":mismatched,
        "same_length":same_length,
        "all_passed":!candidate.is_empty() && same_length && mismatched == 0})
}

/// A poison region may be empty (eight active splits leave no inactive work).
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn poison_intact(bytes: &[u8], poison: u8) -> bool {
    bytes.iter().all(|&byte| byte == poison)
}

/// Compare complete active planes only, never the intentionally unused workspace.
/// Distinct initial poisons make equal unwritten locations fail without banning
/// either poison value from legitimate output bytes.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn active_exact(left: &[Vec<u8>; 3], right: &[Vec<u8>; 3]) -> bool {
    left.iter()
        .zip(right)
        .all(|(a, b)| identical(a, b)["all_passed"] == true)
}

#[cfg(test)]
mod tests {
    use super::{active_exact, identical, module_provenance, poison_intact};

    #[test]
    fn active_holes_reject_but_legitimate_poison_values_and_zero_outputs_pass() {
        let old = [vec![0xa5; 8], vec![0xa5; 8], vec![0xa5; 8]];
        let new = [vec![0x5a; 8], vec![0x5a; 8], vec![0x5a; 8]];
        assert!(!active_exact(&old, &new));
        for plane in 0..3 {
            let mut old = [vec![0; 8], vec![0; 8], vec![0; 8]];
            let mut new = old.clone();
            old[plane][3] = 0xa5;
            new[plane][3] = 0x5a;
            assert!(!active_exact(&old, &new));
        }
        let valid = [vec![0xa5, 0x5a, 0], vec![0; 8], vec![0; 16]];
        assert!(active_exact(&valid, &valid));
        assert!(!active_exact(
            &[vec![], vec![], vec![]],
            &[vec![], vec![], vec![]]
        ));
    }

    #[test]
    fn inactive_work_and_each_plane_guard_keep_their_own_poison() {
        for poison in [0xa5, 0x5a] {
            assert!(poison_intact(&[], poison));
            assert!(poison_intact(&[poison; 16], poison));
            let mut inactive = [poison; 16];
            inactive[0] ^= 1;
            assert!(!poison_intact(&inactive, poison));
            for plane in 0..3 {
                let mut tails = [[poison; 64]; 3];
                assert!(tails.iter().all(|tail| poison_intact(tail, poison)));
                tails[plane][63] ^= 1;
                assert!(!tails.iter().all(|tail| poison_intact(tail, poison)));
            }
        }
    }

    #[test]
    fn module_hashes_bind_distinct_nonempty_inputs() {
        let report = module_provenance("abc", "old").unwrap();
        assert_eq!(
            report["candidate"]["ptx_sha256"],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_ne!(
            report["candidate"]["ptx_sha256"],
            report["control"]["ptx_sha256"]
        );
        assert!(module_provenance("same", "same").is_err());
        assert!(module_provenance("", "old").is_err());
        assert!(module_provenance("new", "").is_err());
    }

    #[test]
    fn identical_requires_equal_nonempty_bytes() {
        assert_eq!(identical(&[1, 2, 3], &[1, 2, 3])["all_passed"], true);
        assert_eq!(identical(&[1, 2, 3], &[1, 2, 4])["mismatched_bytes"], 1);
        assert_eq!(identical(&[1, 2, 3], &[1, 2, 4])["all_passed"], false);
        assert_eq!(identical(&[1, 2], &[1, 2, 3])["all_passed"], false);
        assert_eq!(identical(&[], &[])["all_passed"], false);
    }
}
