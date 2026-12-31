use mesh_llm_system::attestation::{
    AttestationOutcome, AttestationPolicy, AttestationTarget, GITHUB_ACTIONS_OIDC_ISSUER,
    decode_bundle_bytes, fetch_and_verify_github_attestation, verify_bundle_for_sha256,
};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

const CLI_SNAPPY_BUNDLE: &[u8] =
    include_bytes!("fixtures/cli_cli_v2_108_0_linux_amd64.sigstore.snappy");
const CLI_SHA256: &str = "09e70fd99387e52be0194131aafbac111d3404970ccc0a936f77654bba5f691e";

#[test]
fn verifies_real_github_snappy_sigstore_bundle_offline() {
    let bundle_json = decode_bundle_bytes(CLI_SNAPPY_BUNDLE, Some("application/x-snappy"))
        .expect("snappy fixture should decompress");

    let target = AttestationTarget::repo_workflow("cli/cli", ".github/workflows/deployment.yml");
    let verified = verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &target)
        .expect("real GitHub Actions Sigstore bundle should verify");

    assert_eq!(verified.issuer, GITHUB_ACTIONS_OIDC_ISSUER);
    assert!(
        verified
            .identity
            .starts_with("https://github.com/cli/cli/.github/workflows/deployment.yml@"),
        "unexpected identity: {}",
        verified.identity
    );
}

#[test]
fn verifies_repo_any_workflow_mode_for_plugins() {
    let bundle_json = decode_bundle_bytes(CLI_SNAPPY_BUNDLE, None)
        .expect("snappy auto-detection should decompress");
    let target = AttestationTarget::repo_any_workflow("cli/cli");
    verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &target)
        .expect("repo-only target should accept any workflow in that repo");
}

#[test]
fn rejects_tampered_artifact_digest() {
    let bundle_json = decode_bundle_bytes(CLI_SNAPPY_BUNDLE, Some("application/x-snappy"))
        .expect("snappy fixture should decompress");
    let wrong_sha = "0000000000000000000000000000000000000000000000000000000000000000";
    let target = AttestationTarget::repo_any_workflow("cli/cli");
    let err = verify_bundle_for_sha256(wrong_sha, &bundle_json, &target)
        .expect_err("wrong digest must fail Sigstore verification");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("Sigstore bundle cryptographic verification failed"),
        "unexpected error: {msg}"
    );
}

#[test]
fn rejects_wrong_repository_or_workflow() {
    let bundle_json = decode_bundle_bytes(CLI_SNAPPY_BUNDLE, Some("application/x-snappy"))
        .expect("snappy fixture should decompress");

    let wrong_repo = AttestationTarget::repo_any_workflow("Mesh-LLM/skippy");
    let err = verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &wrong_repo)
        .expect_err("wrong repo must fail");
    assert!(
        err.to_string()
            .contains("does not match expected repository"),
        "unexpected error: {err}"
    );

    let wrong_workflow = AttestationTarget::repo_workflow("cli/cli", ".github/workflows/other.yml");
    let err = verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &wrong_workflow)
        .expect_err("wrong workflow must fail");
    assert!(
        err.to_string().contains("does not match expected workflow"),
        "unexpected error: {err}"
    );
}

#[test]
fn repo_workflow_ref_enforces_exact_ref() {
    let bundle_json = decode_bundle_bytes(CLI_SNAPPY_BUNDLE, Some("application/x-snappy"))
        .expect("snappy fixture should decompress");

    let exact_ref = AttestationTarget::repo_workflow_ref(
        "cli/cli",
        ".github/workflows/deployment.yml",
        "refs/heads/trunk",
    );
    verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &exact_ref)
        .expect("matching repo, workflow, and ref must pass");

    let wrong_ref = AttestationTarget::repo_workflow_ref(
        "cli/cli",
        ".github/workflows/deployment.yml",
        "refs/heads/main",
    );
    let err = verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &wrong_ref)
        .expect_err("same repo and workflow on a different ref must fail");
    assert!(
        err.to_string().contains("does not match expected workflow"),
        "unexpected error: {err}"
    );
}

#[test]
fn accepted_repo_allows_trusted_rename_and_rejects_unrelated_repo() {
    let bundle_json = decode_bundle_bytes(CLI_SNAPPY_BUNDLE, Some("application/x-snappy"))
        .expect("snappy fixture should decompress");

    let renamed =
        AttestationTarget::repo_any_workflow("cli/former-cli-name").with_accepted_repo("cli/cli");
    verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &renamed)
        .expect("trusted renamed repo alias must pass");

    let unrelated = AttestationTarget::repo_any_workflow("cli/former-cli-name")
        .with_accepted_repo("Mesh-LLM/unrelated");
    let err = verify_bundle_for_sha256(CLI_SHA256, &bundle_json, &unrelated)
        .expect_err("unrelated repo must still fail");
    assert!(
        err.to_string()
            .contains("does not match expected repository"),
        "unexpected error: {err}"
    );
}

#[test]
fn rejects_tampered_bundle_signature() {
    let bundle_json = decode_bundle_bytes(CLI_SNAPPY_BUNDLE, Some("application/x-snappy"))
        .expect("snappy fixture should decompress");
    let mut parsed: serde_json::Value = serde_json::from_str(&bundle_json).unwrap();
    let sig = parsed["dsseEnvelope"]["signatures"][0]["sig"]
        .as_str()
        .expect("bundle should have DSSE signature");
    let mut tampered = sig.to_string();
    let replacement = if tampered.starts_with('A') { 'B' } else { 'A' };
    tampered.replace_range(0..1, &replacement.to_string());
    parsed["dsseEnvelope"]["signatures"][0]["sig"] = serde_json::Value::String(tampered);

    let target = AttestationTarget::repo_any_workflow("cli/cli");
    verify_bundle_for_sha256(CLI_SHA256, &parsed.to_string(), &target)
        .expect_err("tampered DSSE signature must fail verification");
}

fn spawn_mock_attestation_server(
    api_status: &str,
    api_body: String,
    bundle_bytes: Option<Vec<u8>>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let status = api_status.to_string();
    thread::spawn(move || {
        for _ in 0..2 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let path = req
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("/");

            if path.starts_with("/bundle") {
                let body = bundle_bytes.clone().unwrap_or_default();
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-snappy\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&body);
            } else {
                let header = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    api_body.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(api_body.as_bytes());
            }
        }
    });
    format!("http://{addr}")
}

#[test]
fn fetch_and_verify_handles_bundle_url_and_policy_modes() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let client = reqwest::Client::new();

        // 1. Valid bundle via bundle_url (snappy) -> Verified
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let api_body = serde_json::json!({
            "attestations": [{
                "bundle": null,
                "bundle_url": format!("{base}/bundle.snappy")
            }]
        })
        .to_string();
        thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");
                if path == "/bundle.snappy" {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/x-snappy\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        CLI_SNAPPY_BUNDLE.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(CLI_SNAPPY_BUNDLE);
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        api_body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(api_body.as_bytes());
                }
            }
        });

        let target = AttestationTarget::repo_workflow("cli/cli", ".github/workflows/deployment.yml")
            .with_api_base_url(&base);
        let outcome = fetch_and_verify_github_attestation(
            &client,
            CLI_SHA256,
            &target,
            AttestationPolicy::Required,
        )
        .await
        .expect("mock GitHub attestation should verify");
        assert!(matches!(outcome, AttestationOutcome::Verified(_)));

        // 2. 404 under VerifyIfPresent -> Unattested; under Required -> error
        let base_404 = spawn_mock_attestation_server("404 Not Found", "{}".into(), None);
        let target_404 =
            AttestationTarget::repo_any_workflow("Mesh-LLM/skippy").with_api_base_url(&base_404);
        let outcome = fetch_and_verify_github_attestation(
            &client,
            CLI_SHA256,
            &target_404,
            AttestationPolicy::VerifyIfPresent,
        )
        .await
        .expect("404 allowed under VerifyIfPresent");
        assert_eq!(outcome, AttestationOutcome::Unattested);

        let base_404_req = spawn_mock_attestation_server("404 Not Found", "{}".into(), None);
        let target_404_req =
            AttestationTarget::repo_any_workflow("Mesh-LLM/skippy").with_api_base_url(&base_404_req);
        fetch_and_verify_github_attestation(
            &client,
            CLI_SHA256,
            &target_404_req,
            AttestationPolicy::Required,
        )
        .await
        .expect_err("404 must fail under Required");
    });
}

#[test]
fn only_an_explicit_empty_list_counts_as_missing_on_success() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for body in ["{}", r#"{"attestations":[]}"#] {
            let base = spawn_mock_attestation_server("200 OK", body.into(), None);
            let target =
                AttestationTarget::repo_any_workflow("Mesh-LLM/skippy").with_api_base_url(&base);
            for policy in [
                AttestationPolicy::VerifyIfPresent,
                AttestationPolicy::Required,
            ] {
                let result =
                    fetch_and_verify_github_attestation(&client, CLI_SHA256, &target, policy).await;
                if body == "{}" {
                    let error = result.expect_err("malformed response must fail closed");
                    assert!(error.to_string().contains("parse GitHub attestations"));
                } else if policy == AttestationPolicy::Required {
                    result.expect_err("a required attestation is missing");
                } else {
                    assert_eq!(result.unwrap(), AttestationOutcome::Unattested);
                }
            }
        }
    });
}

#[test]
fn attestation_policy_parse_handles_valid_values_and_rejects_typos() {
    for (raw, expected) in [
        (None, AttestationPolicy::VerifyIfPresent),
        (Some(""), AttestationPolicy::VerifyIfPresent),
        (Some("   "), AttestationPolicy::VerifyIfPresent),
        (Some("if-present"), AttestationPolicy::VerifyIfPresent),
        (Some("IF-PRESENT"), AttestationPolicy::VerifyIfPresent),
        (Some("1"), AttestationPolicy::Required),
        (Some("true"), AttestationPolicy::Required),
        (Some("yes"), AttestationPolicy::Required),
        (Some("required"), AttestationPolicy::Required),
        (Some("  REQUIRED "), AttestationPolicy::Required),
        (Some("0"), AttestationPolicy::Off),
        (Some("false"), AttestationPolicy::Off),
        (Some("no"), AttestationPolicy::Off),
        (Some("off"), AttestationPolicy::Off),
    ] {
        assert_eq!(
            AttestationPolicy::parse(raw).unwrap(),
            expected,
            "raw={raw:?}"
        );
    }

    for typo in [
        "require",
        "strict",
        "on",
        "always",
        "disabled",
        "if_present",
    ] {
        let err = AttestationPolicy::parse(Some(typo))
            .expect_err(&format!("typo '{typo}' must fail closed"));
        assert!(
            err.to_string()
                .contains("invalid MESH_LLM_REQUIRE_ATTESTATION"),
            "unexpected error for '{typo}': {err:#}"
        );
    }
}

#[test]
fn decode_bundle_bytes_rejects_oversized_snappy_header() {
    // Raw Snappy varint header declaring 16 MiB uncompressed (0x80 0x80 0x80 0x08).
    let oversized_snappy = [0x80u8, 0x80, 0x80, 0x08, 0x00];
    let err = decode_bundle_bytes(&oversized_snappy, Some("application/x-snappy"))
        .expect_err("oversized snappy header must be rejected before allocation");
    assert!(
        err.to_string().contains("exceeding maximum allowed size"),
        "unexpected error: {err:#}"
    );
}
