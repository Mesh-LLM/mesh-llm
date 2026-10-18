use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

pub const HASH: &str = "fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e";
pub const BASE: &str = "/layer00_diagnostic/report/recurrence_operands/report";
pub fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Raw {
    pub bytes: usize,
    pub little_endian_hex: String,
    pub sha256: String,
}

pub fn decode(raw: &Raw, extent: (usize, usize)) -> Result<Vec<u8>> {
    let (count, word) = extent;
    ensure!(word == 2 || word == 4, "invalid word size");
    let size = count.checked_mul(word).context("extent overflow")?;
    ensure!(
        size <= 3_145_728 && raw.bytes == size,
        "raw byte count {}, expected {size}",
        raw.bytes
    );
    ensure!(raw.little_endian_hex.len() == size * 2, "hex extent");
    let bytes = hex::decode(&raw.little_endian_hex).context("hex parser")?;
    ensure!(
        hash(&bytes) == raw.sha256,
        "raw SHA256 mismatch expected={} observed={}",
        raw.sha256,
        hash(&bytes)
    );
    for (index, chunk) in bytes.chunks_exact(word).enumerate() {
        let bits = match word {
            2 => u32::from(u16::from_le_bytes(chunk.try_into()?)) << 16,
            4 => u32::from_le_bytes(chunk.try_into()?),
            _ => unreachable!(),
        };
        ensure!(
            f32::from_bits(bits).is_finite(),
            "nonfinite flat={index} bits={bits:08x}"
        );
    }
    Ok(bytes)
}

pub struct Admitted {
    pub arrays: BTreeMap<String, Vec<u8>>,
    pub manifest: Vec<Value>,
}

pub fn load(root: &Path) -> Result<Value> {
    let bytes = fs::read(root.join("depth1-off.json"))?;
    ensure!(bytes.len() == 54_350_651, "archive byte count");
    ensure!(hash(&bytes) == HASH, "archive SHA256");
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn admit(document: &Value, root: &Path) -> Result<Admitted> {
    ensure!(
        document["all_passed"] == false,
        "original all_passed must remain false"
    );
    ensure!(document["verify_rows"] == 2, "verify_rows must equal 2");
    let report = document
        .pointer(BASE)
        .context("missing recurrence report")?;
    let endpoints = report["endpoints"]
        .as_array()
        .context("endpoints missing")?;
    ensure!(endpoints.len() == 4, "four endpoint guards required");
    for (index, endpoint) in endpoints.iter().enumerate() {
        ensure!(
            endpoint["equal"] == true,
            "endpoint {index} guard false/missing"
        );
    }
    let shapes = document
        .pointer("/layer00_diagnostic/report/shapes")
        .context("shapes missing")?;
    ensure!(
        shapes["recurrent"] == json!([48, 128, 128]),
        "recurrent shape"
    );
    ensure!(shapes["history"] == json!([3, 10240]), "history shape");
    let control = &report["same_operand_control"];
    ensure!(control["status"] == "PASS", "same_operand_control not PASS");
    ensure!(control["failures"] == json!([]), "control failures");
    let mut specs: Vec<(String, usize, usize)> = vec![];
    for (key, count, word) in [
        ("Q_fp32", 4096, 4),
        ("K_fp32", 4096, 4),
        ("conv_QKV_bf16_stride10240", 20480, 2),
        ("beta_bf16", 96, 2),
        ("decay_fp32", 96, 4),
        ("S0_fp32", 786432, 4),
        ("H0_bf16", 30720, 2),
        ("B_postprep_history_bf16", 30720, 2),
    ] {
        specs.push((format!("fixture/{key}"), count, word));
    }
    for name in ["M2", "O1", "M1_then_M1", "recorded_M2"] {
        let rows = if name == "O1" { 1 } else { 2 };
        for (key, count, word) in [
            ("state_fp32", 786432, 4),
            ("output_fp32", rows * 6144, 4),
            ("output_bf16", rows * 6144, 2),
        ] {
            specs.push((format!("raw_results/{name}/{key}"), count, word));
        }
    }
    specs.push(("raw_results/recorded_prestate_fp32".into(), 786432, 4));
    specs.push(("raw_results/recorded_delta_fp32".into(), 12288, 4));
    ensure!(
        control["raw_results"]["fold_prefixes"]
            .as_array()
            .context("fold array")?
            .len()
            == 2,
        "fold count"
    );
    for prefix in 0..2 {
        for (key, count, word) in [("state_fp32", 786432, 4), ("history_bf16", 30720, 2)] {
            specs.push((
                format!("raw_results/fold_prefixes/{prefix}/{key}"),
                count,
                word,
            ));
        }
    }
    ensure!(specs.len() == 26, "raw specification count");
    let mut arrays = BTreeMap::new();
    let mut manifest = vec![];
    for (path, count, word) in specs {
        let raw: Raw = serde_json::from_value(
            control
                .pointer(&format!("/{path}"))
                .context(format!("missing {path}"))?
                .clone(),
        )?;
        let bytes = decode(&raw, (count, word)).with_context(|| path.clone())?;
        let filename = format!("observed-{}.bin", path.replace('/', "_"));
        fs::write(root.join(&filename), &bytes)?;
        manifest.push(json!({"path":path,"file":filename,"words":count,"word_bytes":word,"bytes":bytes.len(),"sha256":hash(&bytes)}));
        arrays.insert(path, bytes);
    }
    fs::write(
        root.join("observed-manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(Admitted { arrays, manifest })
}

pub fn fp32(bytes: &[u8]) -> Result<Vec<f32>> {
    bytes
        .chunks_exact(4)
        .map(|chunk| Ok(f32::from_le_bytes(chunk.try_into()?)))
        .collect()
}
pub fn bf16(bytes: &[u8]) -> Result<Vec<u16>> {
    bytes
        .chunks_exact(2)
        .map(|chunk| Ok(u16::from_le_bytes(chunk.try_into()?)))
        .collect()
}
