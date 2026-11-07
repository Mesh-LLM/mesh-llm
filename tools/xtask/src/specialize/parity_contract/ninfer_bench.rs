//! One NInfer job: run the pinned adapter, then publish receipts bound to this PID.
use super::{load, model::*, require, validate};
use crate::command::DynResult;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};

const ARGS: [&str; 9] = [
    "--manifest",
    "--profile",
    "--input-tokens",
    "--pair",
    "--pair-position",
    "--artifact",
    "--adapter",
    "--library-path",
    "--output",
];

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let values = flags(args)?;
    let [
        manifest_path,
        profile,
        input_tokens,
        pair,
        position,
        artifact,
        adapter,
        libraries,
        output,
    ] = values;
    require(
        [artifact, adapter, libraries, output]
            .iter()
            .all(|path| Path::new(path).is_absolute()),
        "NInfer artifact, adapter, library, and output paths must be absolute",
    )?;
    let manifest: Manifest = load(manifest_path)?;
    validate::manifest(&manifest)?;
    let key = ScenarioKey {
        profile: serde_json::from_value(serde_json::Value::String(profile.clone()))?,
        input_tokens: input_tokens.parse()?,
    };
    let cell = manifest
        .cells
        .iter()
        .find(|cell| cell.key == key)
        .ok_or("NInfer cell is outside manifest")?;
    let build = manifest
        .builds
        .get(&Side::Ninfer)
        .ok_or("manifest has no NInfer build identity")?;
    verify_adapter(Path::new(adapter), build)?;
    fs::create_dir(output)?;
    let tokens = format!("{output}/prompt.u32");
    fs::write(&tokens, encode(&cell.prompt_token_ids))?;
    let report = format!("{output}/adapter-report.json");
    let mut child = Command::new(adapter)
        .args(adapter_args(
            cell,
            artifact,
            &tokens,
            &report,
            manifest.clock_lead_us,
        )?)
        .env_clear()
        .env("LD_LIBRARY_PATH", libraries)
        .env("CUDA_VISIBLE_DEVICES", "0")
        .stdout(fs::File::create(format!("{output}/adapter.stdout"))?)
        .stderr(fs::File::create(format!("{output}/adapter.stderr"))?)
        .spawn()?;
    let adapter_pid = child.id();
    super::write_new(&format!("{output}/adapter-process.json"), &adapter_pid)?;
    let status =
        super::peak_memory::measure(adapter_pid, &build.gpu_uuid, Path::new(output), || {
            Ok(child.wait()?)
        })?;
    require(status.success(), "pinned NInfer adapter failed")?;
    let receipts = format!("{output}/receipts");
    super::ninfer::run(&[
        "--manifest".into(),
        manifest_path.clone(),
        "--profile".into(),
        profile.clone(),
        "--input-tokens".into(),
        input_tokens.clone(),
        "--pair".into(),
        pair.clone(),
        "--pair-position".into(),
        position.clone(),
        "--adapter-report".into(),
        report,
        "--process-id".into(),
        std::process::id().to_string(),
        "--output".into(),
        receipts.clone(),
    ])?;
    for name in ["warmup.json", "measured.json"] {
        fs::rename(format!("{receipts}/{name}"), format!("{output}/{name}"))?;
    }
    fs::remove_dir(receipts)?;
    Ok(())
}

fn flags(args: &[String]) -> DynResult<[&String; 9]> {
    require(
        args.len() == ARGS.len() * 2 && args.iter().step_by(2).map(String::as_str).eq(ARGS),
        "usage: parity-bench-ninfer --manifest FILE --profile PROFILE --input-tokens N --pair N --pair-position N --artifact ABS --adapter ABS --library-path ABS --output NEW_DIRECTORY",
    )?;
    let values: Vec<&String> = args.iter().skip(1).step_by(2).collect();
    Ok(values.try_into().map_err(|_| "flag count mismatch")?)
}

fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn verify_adapter(adapter: &Path, build: &BuildIdentity) -> DynResult<()> {
    let receipt_path = adapter.with_file_name("SHA256SUMS");
    let receipt = fs::read(&receipt_path)?;
    require(
        sha256(&receipt) == build.build_receipt_sha256,
        "adapter build receipt differs from the manifest NInfer build",
    )?;
    let name = adapter
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("adapter path has no file name")?;
    let listed = adapter_digest(std::str::from_utf8(&receipt)?, name)?;
    require(
        sha256(&fs::read(adapter)?) == listed,
        "adapter binary differs from its build receipt",
    )
}

fn adapter_digest(receipt: &str, name: &str) -> DynResult<String> {
    let mut matches = receipt.lines().filter_map(|line| {
        let (digest, file) = line.split_once("  ")?;
        (file == name && digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| digest.to_ascii_lowercase())
    });
    let digest = matches
        .next()
        .ok_or("adapter is not listed in its build receipt")?;
    require(
        matches.next().is_none(),
        "adapter is listed twice in its build receipt",
    )?;
    Ok(digest)
}

fn encode(tokens: &[u32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect()
}

fn adapter_args(
    cell: &Cell,
    artifact: &str,
    tokens: &str,
    report: &str,
    clock_lead_us: u64,
) -> DynResult<Vec<String>> {
    require(
        cell.resolved.sampling == "greedy-temperature0-penalties0-seed0",
        "adapter requires the resolved greedy seed-zero sampling contract",
    )?;
    let depth = cell.resolved.mtp_depth;
    let warmup = match depth {
        0 => 2,
        1 => 3,
        4 => 6,
        _ => return Err("invalid MTP depth".into()),
    };
    let pairs: [(&str, String); 16] = [
        ("--artifact", artifact.into()),
        ("--tokens", tokens.into()),
        ("--device", "0".into()),
        ("--max-context", cell.resolved.capacity.to_string()),
        ("--prefill-chunk", cell.resolved.chunk_rows.to_string()),
        ("--kv", cell.resolved.kv.clone()),
        ("--speculation", depth.to_string()),
        ("--proposal-head", cell.resolved.head.clone()),
        ("--output-tokens", cell.output_tokens.to_string()),
        ("--warmup-output-tokens", warmup.to_string()),
        ("--temperature", "0".into()),
        ("--seed", "0".into()),
        (
            "--allow-prefix-reuse",
            cell.resolved.allow_prefix_identity.to_string(),
        ),
        ("--stop", "none".into()),
        ("--warmup", "1".into()),
        ("--repetitions", "1".into()),
    ];
    let mut args: Vec<String> = pairs
        .into_iter()
        .flat_map(|(flag, value)| [flag.to_string(), value])
        .collect();
    // Zero omits the flag so an adapter built before the warm-up stays usable.
    if clock_lead_us != 0 {
        args.extend(["--clock-lead-us".to_string(), clock_lead_us.to_string()]);
    }
    args.extend(["--output".to_string(), report.to_string()]);
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_forwards_the_resolved_seed_zero_contract_for_every_cell() {
        let (manifest, _) = super::super::tests::fixture();
        for cell in manifest.cells {
            let args = adapter_args(&cell, "/model", "/tokens", "/report", 0).unwrap();
            for (flag, expected) in [("--seed", "0"), ("--temperature", "0")] {
                let values: Vec<_> = args
                    .windows(2)
                    .filter(|pair| pair[0] == flag)
                    .map(|pair| pair[1].as_str())
                    .collect();
                assert_eq!(values, vec![expected]);
            }
            let mut invalid = cell;
            invalid.resolved.sampling = "greedy-temperature0-penalties0-seed1".into();
            assert!(adapter_args(&invalid, "/model", "/tokens", "/report", 0).is_err());
        }
    }

    #[test]
    fn adapter_receives_the_manifest_clock_lead_only_when_enabled() {
        let (manifest, _) = super::super::tests::fixture();
        let cell = &manifest.cells[0];
        let lead = |us| {
            let args = adapter_args(cell, "/model", "/tokens", "/report", us).unwrap();
            args.windows(2)
                .filter(|pair| pair[0] == "--clock-lead-us")
                .map(|pair| pair[1].clone())
                .collect::<Vec<_>>()
        };
        assert!(lead(0).is_empty());
        assert_eq!(lead(2_000), vec!["2000".to_string()]);
    }

    #[test]
    fn adapter_digest_reads_exactly_one_listed_binary() {
        let good = format!(
            "{}  ninfer_parity_adapter\n{}  other\n",
            "a".repeat(64),
            "b".repeat(64)
        );
        assert_eq!(
            adapter_digest(&good, "ninfer_parity_adapter").unwrap(),
            "a".repeat(64)
        );
        assert!(adapter_digest(&good, "missing").is_err());
        let twice = format!(
            "{0}  ninfer_parity_adapter\n{0}  ninfer_parity_adapter\n",
            "a".repeat(64)
        );
        assert!(adapter_digest(&twice, "ninfer_parity_adapter").is_err());
        assert!(adapter_digest("short  ninfer_parity_adapter\n", "ninfer_parity_adapter").is_err());
    }

    #[test]
    fn swapped_adapter_or_receipt_is_rejected() {
        let dir = std::env::temp_dir().join(format!("ninfer-bench-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let adapter = dir.join("ninfer_parity_adapter");
        fs::write(&adapter, b"real adapter").unwrap();
        let receipt = format!("{}  ninfer_parity_adapter\n", sha256(b"real adapter"));
        fs::write(dir.join("SHA256SUMS"), &receipt).unwrap();
        let mut build: BuildIdentity = serde_json::from_value(serde_json::json!({
            "source_revision":"r","source_tree_sha256":"t","build_receipt_sha256":sha256(receipt.as_bytes()),
            "executable_sha256":"e","ptx_sha256":"p","model_sha256":"m","tokenizer_sha256":"k",
            "gpu_uuid":"g","driver":"d"})).unwrap();
        assert!(verify_adapter(&adapter, &build).is_ok());
        fs::write(&adapter, b"swapped adapter").unwrap();
        assert!(verify_adapter(&adapter, &build).is_err());
        fs::write(&adapter, b"real adapter").unwrap();
        build.build_receipt_sha256 = "0".repeat(64);
        assert!(verify_adapter(&adapter, &build).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prompt_tokens_encode_little_endian_u32() {
        assert_eq!(encode(&[1, 0x0102_0304]), vec![1, 0, 0, 0, 4, 3, 2, 1]);
    }

    #[test]
    fn rejects_missing_reordered_or_extra_flags() {
        assert!(run(&[]).is_err());
        let mut args: Vec<String> = ARGS
            .iter()
            .flat_map(|flag| [flag.to_string(), "/x".to_string()])
            .collect();
        args.swap(0, 2);
        assert!(flags(&args).is_err());
        args.swap(0, 2);
        args.push("--extra".into());
        assert!(flags(&args).is_err());
    }
}
