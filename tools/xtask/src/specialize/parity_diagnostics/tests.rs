use super::{manifest::*, *};
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn export_uses_shared_preparation_and_content_hashes() {
    // Given a real transform fixture, when exported, then hash and ship the shared output bytes.
    let raw = ".entry attention_prompt_fp8_mma_v3_k_rotated() { ret; }";
    let (prepared, report) = prepare_export(raw, None).unwrap();
    assert_eq!(prepared, prepare_ptx(raw).unwrap());
    assert_eq!(report.raw_sha256, sha256(raw.as_bytes()));
    assert_eq!(report.transformed_sha256, sha256(prepared.as_bytes()));
    assert_ne!(report.raw_sha256, report.transformed_sha256);
    assert_eq!(
        prepare_export(raw, None).unwrap().1.transformed_sha256,
        report.transformed_sha256
    );
    assert!(report.ledger.rows.is_empty());
    assert!(!report.cuda_loaded);
}

#[test]
fn hashes_match_independent_sha256_vector() {
    // Given a standard known vector, when hashed, then match its independently published digest.
    assert_eq!(
        sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn requested_options_match_loader_scalars_and_optional_limit() {
    // Given no cap or an admitted cap, when described, then preserve actual CUDA option order.
    for limit in [None, Some(24), Some(256)] {
        let request = JitRequest::new(limit).unwrap();
        let mut expected = vec![
            (3, 16384, true),
            (4, 16384, false),
            (5, 16384, true),
            (6, 16384, false),
            (12, 1, false),
        ];
        if let Some(limit) = limit {
            expected.push((0, limit, false));
        }
        assert_eq!(
            request
                .options
                .iter()
                .map(|o| (o.option, o.value, o.buffer))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(request.global_register_limit, limit);
    }
    for limit in [0, 23, 25, 255, 264] {
        assert!(JitRequest::new(Some(limit)).is_err());
    }
}

#[test]
fn entry_headers_preserve_local_directives_without_new_rejections() {
    // Given existing duplicate v3 bounds, when inventoried, then preserve rather than normalize.
    let header = "\n.maxnreg 64\n.maxnreg 64\n";
    let raw = format!(".entry attention_prompt_fp8_mma_v3_k_rotated(){header}{{ ret; }}");
    let (prepared, report) = prepare_export(&raw, None).unwrap();
    assert_eq!(prepared, raw);
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.entries[0].header_after_parameters, header);
}

#[test]
fn nul_is_rejected_after_shared_preparation() {
    // Given NUL bytes, when exported, then fail at the same CString boundary as the loader.
    assert!(prepare_export(".entry other() {}\0", None).is_err());
}

fn row() -> LedgerRow {
    LedgerRow {
        family: "verify".into(),
        phase: "projection".into(),
        t: Observation::Measured(2),
        n: Observation::Measured(5120),
        k: Observation::Measured(6144),
        past: Observation::NotApplicable("projection".into()),
        splits: Observation::Missing("not captured".into()),
        policy: "fixture".into(),
        entry: "fixture_entry".into(),
        grid: [40, 1, 1],
        block: [256, 1, 1],
        shared_dynamic: 0,
        resources: Observation::Measured(FunctionResources {
            registers: 40,
            shared_static: 0,
            local_bytes: 0,
            max_threads_per_block: 256,
        }),
        ptx_hash: sha256(b"fixture"),
        binary_hash: Observation::Missing("not captured".into()),
        calls: 1,
        event_ns: Observation::Measured(123),
        request_id: "fixture-only".into(),
        eligible: true,
    }
}

#[test]
fn eligible_rows_require_measured_resources_and_time() {
    // Given a complete fixture and missing observations, when validated, then fail closed only for eligibility.
    assert!(Ledger { rows: vec![row()] }.validate().is_ok());
    let mut missing_resources = row();
    missing_resources.resources = Observation::Missing("no driver query".into());
    assert!(
        Ledger {
            rows: vec![missing_resources]
        }
        .validate()
        .is_err()
    );
    let mut missing_time = row();
    missing_time.event_ns = Observation::Missing("profiler unavailable".into());
    assert!(
        Ledger {
            rows: vec![missing_time]
        }
        .validate()
        .is_err()
    );
    let mut diagnostic = row();
    diagnostic.eligible = false;
    diagnostic.event_ns = Observation::Missing("profiler unavailable".into());
    let ledger = Ledger {
        rows: vec![diagnostic],
    };
    assert!(ledger.validate().is_ok());
    let json = serde_json::to_value(&ledger).unwrap();
    assert_eq!(json["rows"][0]["event_ns"]["status"], "missing");
    assert_eq!(json["rows"][0]["resources"]["value"]["local_bytes"], 0);
}

struct Scratch(std::path::PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "ptx-export-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn command_writes_exact_bytes_and_rejects_existing_directory() {
    // Given a PTX file, when the command runs, then retain exact output and refuse overwrite.
    let scratch = Scratch::new();
    let input = scratch.0.join("input.ptx");
    let output = scratch.0.join("export");
    let raw = ".entry fp8_kv_grouped_mma_decode() { ret; }\n";
    fs::write(&input, raw).unwrap();
    let args = [
        "--ptx".into(),
        input.to_str().unwrap().into(),
        "--output".into(),
        output.to_str().unwrap().into(),
        "--register-limit".into(),
        "64".into(),
    ];
    run(&args).unwrap();
    assert_eq!(fs::read(output.join("raw.ptx")).unwrap(), raw.as_bytes());
    assert_eq!(
        fs::read(output.join("transformed.ptx")).unwrap(),
        prepare_ptx(raw).unwrap().as_bytes()
    );
    let report: ExportManifest =
        serde_json::from_slice(&fs::read(output.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(report.requested_jit.global_register_limit, Some(64));
    assert!(run(&args).is_err());
    assert!(run(&[]).is_err());
}
