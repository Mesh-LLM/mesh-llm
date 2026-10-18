mod admission;
mod comparison;
use admission::{Admitted, Raw, bf16, fp32, hash};
use anyhow::{Context, Result, ensure};
use comparison::{Comparison, compare};
use mesh_specialize::gdn_selected_recurrent_reference::{
    self as reference, HistoryInput, Input, Shape,
};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

fn negative_checks(root: &Path) -> Result<()> {
    let document = admission::load(root)?;
    let raw: Raw = serde_json::from_value(
        document
            .pointer(&format!(
                "{}/same_operand_control/fixture/Q_fp32",
                admission::BASE
            ))
            .context("Q missing")?
            .clone(),
    )?;
    let bytes = admission::decode(&raw, (4096, 4))?;
    let mut count = raw.clone();
    count.bytes -= 4;
    let mut digest = raw.clone();
    digest.sha256 = "0".repeat(64);
    let mut malformed = raw.clone();
    malformed.little_endian_hex.replace_range(0..1, "z");
    let mut nonfinite = raw.clone();
    let mut changed = bytes.clone();
    changed[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    nonfinite.little_endian_hex = hex::encode(&changed);
    nonfinite.sha256 = hash(&changed);
    let mut evidence = vec![json!({"name":"valid_raw","accepted":true})];
    for (name, copy) in [
        ("count", count),
        ("hash", digest),
        ("parser", malformed),
        ("nonfinite", nonfinite),
    ] {
        fs::write(
            root.join(format!("negative-{name}.json")),
            serde_json::to_vec(&copy)?,
        )?;
        let error = admission::decode(&copy, (4096, 4))
            .err()
            .context(format!("negative {name} accepted"))?;
        evidence.push(json!({"name":name,"rejected":true,"error":error.to_string()}));
    }
    let item = Comparison {
        name: "negative-identical".into(),
        expected: bytes.clone(),
        observed: bytes.clone(),
        dims: vec![2, 16, 128],
        word: 4,
    };
    ensure!(
        compare(&item)?["status"] == "PASS",
        "reject-everything comparator"
    );
    let mut changed = item;
    changed.observed[29] ^= 1;
    let report = compare(&changed)?;
    ensure!(
        report["status"] == "FAIL" && report["first_mismatch"]["byte_offset"] == 29,
        "mismatch detector"
    );
    fs::write(
        root.join("negative-mismatch-observed.bin"),
        &changed.observed,
    )?;
    evidence.push(report);
    fs::write(
        root.join("negative-checks.json"),
        serde_json::to_vec_pretty(&evidence)?,
    )?;
    println!("negative parser/count/hash/nonfinite/identical/mismatch checks PASS");
    Ok(())
}

fn expected(root: &Path, admitted: &Admitted) -> Result<BTreeMap<String, Vec<u8>>> {
    let get = |name: &str| {
        admitted
            .arrays
            .get(&format!("fixture/{name}"))
            .context(format!("missing {name}"))
    };
    let query = fp32(get("Q_fp32")?)?;
    let key = fp32(get("K_fp32")?)?;
    let conv = bf16(get("conv_QKV_bf16_stride10240")?)?;
    let beta = bf16(get("beta_bf16")?)?;
    let decay = fp32(get("decay_fp32")?)?;
    let initial = fp32(get("S0_fp32")?)?;
    let output = reference::run(
        &Input {
            q: &query,
            k: &key,
            qkv: &conv,
            beta: &beta,
            decay: &decay,
        },
        &initial,
        &Shape {
            rows: 2,
            key_heads: 16,
            value_heads: 48,
            width: 128,
        },
    )?;
    let history = bf16(get("H0_bf16")?)?;
    let prepared = bf16(get("B_postprep_history_bf16")?)?;
    ensure!(
        history[20480..] == prepared[..10240],
        "prepared history old2 binding"
    );
    let projected = &prepared[10240..30720];
    let histories = reference::history_prefixes(&HistoryInput {
        initial: &history,
        projected,
        rows: 2,
        width: 10240,
    })?;
    let mut arrays: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (prefix, state) in output.states.iter().enumerate() {
        arrays.insert(
            format!("state{prefix}"),
            state.iter().flat_map(|value| value.to_le_bytes()).collect(),
        );
    }
    for (prefix, words) in histories.iter().enumerate() {
        arrays.insert(
            format!("history{prefix}"),
            words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        );
    }
    arrays.insert(
        "output_fp32".into(),
        output
            .readout
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    );
    arrays.insert(
        "output_bf16".into(),
        output
            .readout_bf16
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect(),
    );
    arrays.insert(
        "delta".into(),
        output
            .delta
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    );
    arrays.insert(
        "projected".into(),
        projected
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect(),
    );
    let mut manifest = vec![];
    for (name, bytes) in &arrays {
        let file = format!("expected-{name}.bin");
        fs::write(root.join(&file), bytes)?;
        manifest.push(json!({"name":name,"file":file,"bytes":bytes.len(),"sha256":hash(bytes)}));
    }
    fs::write(
        root.join("expected-manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(arrays)
}

fn plan(expected: &BTreeMap<String, Vec<u8>>, admitted: &Admitted) -> Result<Vec<Comparison>> {
    let mut comparisons = vec![];
    let mut add = |expect: &str, observe: &str, layout: (Vec<usize>, usize)| -> Result<()> {
        let source = expected.get(expect).context(format!("expected {expect}"))?;
        let observed = admitted
            .arrays
            .get(observe)
            .context(format!("observed {observe}"))?;
        let selected = source
            .get(..observed.len())
            .context("expectation shorter than observed")?;
        comparisons.push(Comparison {
            name: format!("{expect} vs {observe}"),
            expected: selected.to_vec(),
            observed: observed.clone(),
            dims: layout.0,
            word: layout.1,
        });
        Ok(())
    };
    for target in ["fixture/S0_fp32", "raw_results/recorded_prestate_fp32"] {
        add("state0", target, (vec![48, 128, 128], 4))?;
    }
    for target in [
        "raw_results/O1/state_fp32",
        "raw_results/fold_prefixes/0/state_fp32",
    ] {
        add("state1", target, (vec![48, 128, 128], 4))?;
    }
    for target in [
        "raw_results/M2/state_fp32",
        "raw_results/M1_then_M1/state_fp32",
        "raw_results/recorded_M2/state_fp32",
        "raw_results/fold_prefixes/1/state_fp32",
    ] {
        add("state2", target, (vec![48, 128, 128], 4))?;
    }
    for target in ["M2", "M1_then_M1", "recorded_M2", "O1"] {
        let rows = if target == "O1" { 1 } else { 2 };
        for (key, word) in [("output_fp32", 4), ("output_bf16", 2)] {
            add(
                key,
                &format!("raw_results/{target}/{key}"),
                (vec![rows, 48, 128], word),
            )?;
        }
    }
    add(
        "delta",
        "raw_results/recorded_delta_fp32",
        (vec![2, 48, 128], 4),
    )?;
    add("history0", "fixture/H0_bf16", (vec![3, 10240], 2))?;
    add(
        "history1",
        "raw_results/fold_prefixes/0/history_bf16",
        (vec![3, 10240], 2),
    )?;
    add(
        "history2",
        "raw_results/fold_prefixes/1/history_bf16",
        (vec![3, 10240], 2),
    )?;
    Ok(comparisons)
}

fn qualify(root: &Path) -> Result<bool> {
    ensure!(
        !root.join("result.json").exists(),
        "qualification already executed"
    );
    let document = admission::load(root)?;
    let admitted = admission::admit(&document, root)?;
    ensure!(admitted.manifest.len() == 26, "admission count");
    let arrays = expected(root, &admitted)?;
    let comparisons = plan(&arrays, &admitted)?;
    let mut reports = vec![];
    let mut unexecuted = vec![];
    let mut passed = true;
    for item in &comparisons {
        if !passed {
            unexecuted.push(item.name.clone());
            continue;
        }
        let report = compare(item)?;
        println!(
            "{} {} expected={} observed={}",
            report["status"], item.name, report["expected_sha256"], report["observed_sha256"]
        );
        passed = report["status"] == "PASS";
        reports.push(report);
    }
    let result = json!({"status":if passed {"PASS"}else{"FAIL"},"input_sha256":admission::HASH,
        "raw_arrays_admitted":26,"shape":{"rows":2,"key_heads":16,"value_heads":48,"width":128},
        "reference_run_calls":1,"comparison_plan":comparisons.iter().map(|item|&item.name).collect::<Vec<_>>(),
        "executed_components":reports.len(),"passed_components":reports.iter().filter(|item|item["status"]=="PASS").count(),
        "compared_bytes":reports.iter().filter_map(|item|item["bytes"].as_u64()).sum::<u64>(),
        "comparisons":reports,"unexecuted":unexecuted,
        "limitations":"Single retained layer00 two-row CPU comparison only; legacy serial-M1 failures and original all_passed=false unchanged; no GPU execution, cross-platform, model, native recovery or admission qualification"});
    fs::write(
        root.join("result.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!(
        "status={} executed={} passed={} bytes={}",
        result["status"],
        result["executed_components"],
        result["passed_components"],
        result["compared_bytes"]
    );
    Ok(passed)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 3, "usage: qualify negative|qualify ROOT");
    let root = Path::new(&args[2]);
    match args[1].as_str() {
        "negative" => negative_checks(root),
        "qualify" => match qualify(root) {
            Ok(true) => Ok(()),
            Ok(false) => std::process::exit(1),
            Err(error) => {
                fs::write(
                    root.join("invalid.json"),
                    serde_json::to_vec_pretty(
                        &json!({"status":"INVALID","error":format!("{error:#}"),"remaining":"All not recorded as executed in result.json are UNEXECUTED"}),
                    )?,
                )?;
                Err(error)
            }
        },
        _ => anyhow::bail!("unknown mode"),
    }
}
