//! GitHub Artifact Attestation (Sigstore OIDC) verification for releases and plugins.
//!
//! Verifies SLSA build-provenance Sigstore bundles published by
//! `actions/attest-build-provenance` against Sigstore's production trusted root
//! (`sigstore-verify`), matching `gh attestation verify` without requiring the
//! `gh` CLI.

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use sigstore_verify::trust_root::{SIGSTORE_PRODUCTION_TRUSTED_ROOT, TrustedRoot};
use sigstore_verify::types::{Artifact, ArtifactDigest, Bundle, Sha256Hash, SignatureContent};
use sigstore_verify::{Error as VerifyError, SubjectAltName, VerificationPolicy, Verifier};
use std::sync::OnceLock;

/// GitHub Actions OIDC issuer required for GitHub Artifact Attestations.
pub const GITHUB_ACTIONS_OIDC_ISSUER: &str = "https://token.actions.githubusercontent.com";

/// SLSA v1 build provenance predicate type used by `actions/attest-build-provenance`.
pub const SLSA_PROVENANCE_V1_PREDICATE: &str = "https://slsa.dev/provenance/v1";

/// Environment variable overriding the default attestation policy.
///
/// - `1` / `true` / `yes` / `required`: require a valid attestation (`AttestationPolicy::Required`)
/// - `0` / `false` / `no` / `off`: skip attestation checks (`AttestationPolicy::Off`)
/// - unset / empty / `if-present`: verify whenever an attestation exists (`AttestationPolicy::VerifyIfPresent`)
/// - any other value or invalid UTF-8: returns an error (fails closed)
pub const REQUIRE_ATTESTATION_ENV: &str = "MESH_LLM_REQUIRE_ATTESTATION";

/// Default GitHub REST API base URL.
const DEFAULT_GITHUB_API_BASE: &str = "https://api.github.com";

/// Maximum accepted raw HTTP response size for a Sigstore bundle (4 MiB).
const MAX_BUNDLE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum accepted uncompressed Snappy payload size for a Sigstore bundle (4 MiB).
const MAX_DECOMPRESSED_BUNDLE_BYTES: usize = 4 * 1024 * 1024;

/// Enforcement mode for GitHub Artifact Attestation checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttestationPolicy {
    /// Do not fetch or verify attestations.
    Off,
    /// Verify whenever GitHub has an attestation for the artifact; hard-fail if
    /// an attestation is present but invalid, and allow unattested legacy releases.
    VerifyIfPresent,
    /// Require a valid GitHub Artifact Attestation; fail if missing or invalid.
    Required,
}

impl AttestationPolicy {
    /// Parse an attestation policy value (e.g. from `MESH_LLM_REQUIRE_ATTESTATION`).
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        let Some(raw) = raw else {
            return Ok(Self::VerifyIfPresent);
        };
        let normalized = raw.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "" | "if-present" => Ok(Self::VerifyIfPresent),
            "1" | "true" | "yes" | "required" => Ok(Self::Required),
            "0" | "false" | "no" | "off" => Ok(Self::Off),
            _ => bail!(
                "invalid {REQUIRE_ATTESTATION_ENV} value '{raw}'; expected one of: \
                 1/true/yes/required, 0/false/no/off, if-present, or empty"
            ),
        }
    }

    /// Resolve the default policy from `MESH_LLM_REQUIRE_ATTESTATION`.
    pub fn from_env() -> Result<Self> {
        match std::env::var(REQUIRE_ATTESTATION_ENV) {
            Ok(value) => Self::parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => Self::parse(None),
            Err(std::env::VarError::NotUnicode(_)) => {
                bail!("{REQUIRE_ATTESTATION_ENV} contains invalid UTF-8")
            }
        }
    }
}

/// Expected GitHub repository and optional workflow for an attested artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttestationTarget {
    /// GitHub repository in `owner/repo` form (e.g. `Mesh-LLM/mesh-llm`).
    pub repo: String,
    /// Additional accepted repository slugs in `owner/repo` form (for example,
    /// when a trusted repository rename causes GitHub to return a certificate
    /// under the current name for a lookup against a former alias).
    pub accepted_repos: Vec<String>,
    /// Optional workflow path within `repo` (e.g. `.github/workflows/release.yml`).
    /// When `None`, any workflow in `repo` is accepted (useful for third-party plugins).
    pub workflow_path: Option<String>,
    /// Optional exact git ref required after `<workflow_path>@` (e.g. `refs/heads/main`).
    /// When `None`, any ref for `workflow_path` is accepted.
    pub workflow_ref: Option<String>,
    /// Optional GitHub API base URL override for offline/local tests.
    pub api_base_url: Option<String>,
}

impl AttestationTarget {
    /// Target for a repository and specific workflow path (any ref).
    pub fn repo_workflow(repo: impl Into<String>, workflow_path: impl Into<String>) -> Self {
        Self {
            repo: repo.into(),
            accepted_repos: Vec::new(),
            workflow_path: Some(workflow_path.into()),
            workflow_ref: None,
            api_base_url: None,
        }
    }

    /// Target for a repository, specific workflow path, and exact git ref
    /// (e.g. `refs/heads/main`).
    pub fn repo_workflow_ref(
        repo: impl Into<String>,
        workflow_path: impl Into<String>,
        workflow_ref: impl Into<String>,
    ) -> Self {
        Self {
            repo: repo.into(),
            accepted_repos: Vec::new(),
            workflow_path: Some(workflow_path.into()),
            workflow_ref: Some(workflow_ref.into()),
            api_base_url: None,
        }
    }

    /// Target for any workflow in a repository (e.g. third-party plugins).
    pub fn repo_any_workflow(repo: impl Into<String>) -> Self {
        Self {
            repo: repo.into(),
            accepted_repos: Vec::new(),
            workflow_path: None,
            workflow_ref: None,
            api_base_url: None,
        }
    }

    /// Allow an additional trusted repository slug (e.g. a renamed canonical
    /// repository) when matching the Fulcio certificate SAN identity.
    pub fn with_accepted_repo(mut self, repo: impl Into<String>) -> Self {
        let repo = repo.into();
        if !repo.eq_ignore_ascii_case(&self.repo)
            && !self
                .accepted_repos
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&repo))
        {
            self.accepted_repos.push(repo);
        }
        self
    }

    /// Override the GitHub API base URL (for tests).
    pub fn with_api_base_url(mut self, base: impl Into<String>) -> Self {
        self.api_base_url = Some(base.into());
        self
    }

    fn api_base(&self) -> &str {
        self.api_base_url
            .as_deref()
            .unwrap_or(DEFAULT_GITHUB_API_BASE)
            .trim_end_matches('/')
    }
}

/// Provenance details extracted from a cryptographically verified Sigstore bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedAttestation {
    /// Fulcio certificate SAN URI (the GitHub Actions workflow reference).
    pub identity: String,
    /// OIDC issuer from the Fulcio certificate.
    pub issuer: String,
}

/// Result of checking a GitHub Artifact Attestation under an [`AttestationPolicy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttestationOutcome {
    /// A Sigstore bundle was cryptographically verified against the expected target.
    Verified(VerifiedAttestation),
    /// No attestation was published for this digest, allowed under `VerifyIfPresent`.
    Unattested,
    /// Verification was disabled (`AttestationPolicy::Off`).
    Skipped,
}

#[derive(Debug, Deserialize)]
struct GitHubAttestationsResponse {
    attestations: Vec<GitHubAttestationRecord>,
}

#[derive(Debug, Deserialize)]
struct GitHubAttestationRecord {
    bundle: Option<serde_json::Value>,
    bundle_url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct InTotoStatementHeader {
    #[serde(rename = "predicateType")]
    predicate_type: String,
}

fn bundled_production_verifier() -> Result<&'static Verifier> {
    static VERIFIER: OnceLock<std::result::Result<Verifier, String>> = OnceLock::new();
    VERIFIER
        .get_or_init(|| {
            let root = TrustedRoot::from_json(SIGSTORE_PRODUCTION_TRUSTED_ROOT)
                .map_err(|err| format!("load Sigstore production trusted root: {err}"))?;
            Verifier::new(&root).map_err(|err| format!("initialize Sigstore verifier: {err}"))
        })
        .as_ref()
        .map_err(|err| anyhow!("{err}"))
}

async fn refreshed_production_verifier() -> Result<Verifier> {
    let root = TrustedRoot::production()
        .await
        .context("fetch live Sigstore production trusted root via TUF")?;
    Verifier::new(&root).context("initialize Sigstore verifier from TUF trusted root")
}

/// Returns true when a verification failure could plausibly be caused by a stale
/// bundled Sigstore trust root (rotated Fulcio/Rekor/TSA keys) rather than an
/// identity mismatch, wrong artifact digest, or malformed bundle.
fn should_retry_with_tuf(err: &anyhow::Error) -> bool {
    let Some(verify_err) = err.downcast_ref::<VerifyError>() else {
        return false;
    };
    matches!(
        verify_err,
        VerifyError::Certificate(_)
            | VerifyError::TransparencyLog(_)
            | VerifyError::Timestamp(_)
            | VerifyError::InvalidTrustRoot(_)
            | VerifyError::TrustRoot(_)
            | VerifyError::Crypto(_)
    )
}

/// Decode a Sigstore bundle payload returned by GitHub's attestation store.
///
/// GitHub serves `bundle_url` blobs either as plain UTF-8 JSON or raw Snappy
/// (`Content-Type: application/x-snappy`).
pub fn decode_bundle_bytes(bytes: &[u8], content_type: Option<&str>) -> Result<String> {
    if bytes.len() > MAX_BUNDLE_BYTES {
        bail!(
            "Sigstore bundle payload ({} bytes) exceeds maximum allowed size ({MAX_BUNDLE_BYTES} bytes)",
            bytes.len()
        );
    }

    let is_snappy = content_type
        .map(|ct| ct.to_ascii_lowercase().contains("snappy"))
        .unwrap_or(false);

    if is_snappy || (!bytes.is_empty() && bytes[0] != b'{' && !bytes[0].is_ascii_whitespace()) {
        let decompressed_len = snap::raw::decompress_len(bytes)
            .context("read snappy uncompressed length for Sigstore bundle")?;
        if decompressed_len > MAX_DECOMPRESSED_BUNDLE_BYTES {
            bail!(
                "snappy-encoded Sigstore bundle declares uncompressed size {decompressed_len} bytes, \
                 exceeding maximum allowed size ({MAX_DECOMPRESSED_BUNDLE_BYTES} bytes)"
            );
        }
        let mut decoder = snap::raw::Decoder::new();
        let decompressed = decoder
            .decompress_vec(bytes)
            .context("decompress snappy-encoded Sigstore bundle")?;
        return String::from_utf8(decompressed)
            .context("decompressed Sigstore bundle is not valid UTF-8");
    }

    String::from_utf8(bytes.to_vec()).context("Sigstore bundle is not valid UTF-8")
}

/// Verify a single Sigstore bundle JSON string against an artifact's SHA-256 hex digest
/// and expected GitHub repository/workflow target.
pub fn verify_bundle_for_sha256(
    sha256_hex: &str,
    bundle_json: &str,
    target: &AttestationTarget,
) -> Result<VerifiedAttestation> {
    let verifier = bundled_production_verifier()?;
    verify_bundle_with_verifier(verifier, sha256_hex, bundle_json, target)
}

fn verify_bundle_with_verifier(
    verifier: &Verifier,
    sha256_hex: &str,
    bundle_json: &str,
    target: &AttestationTarget,
) -> Result<VerifiedAttestation> {
    let hash = Sha256Hash::from_hex(sha256_hex.trim())
        .with_context(|| format!("invalid SHA-256 hex digest: {sha256_hex}"))?;
    let artifact = Artifact::Digest(ArtifactDigest::sha256(hash));

    let bundle = Bundle::from_json(bundle_json).context("parse Sigstore attestation bundle")?;
    let policy = VerificationPolicy::any_identity().require_issuer(GITHUB_ACTIONS_OIDC_ISSUER);
    let result = verifier
        .verify(artifact, &bundle, &policy)
        .context("Sigstore bundle cryptographic verification failed")?;

    validate_slsa_provenance_predicate(&bundle)?;

    let identity = match result.identity() {
        Some(SubjectAltName::Uri(uri)) => uri.clone(),
        Some(other) => bail!("unexpected Fulcio certificate SAN type: {other:?}"),
        None => bail!("verified Sigstore bundle has no Fulcio certificate identity"),
    };
    let issuer = result
        .issuer()
        .unwrap_or(GITHUB_ACTIONS_OIDC_ISSUER)
        .to_string();

    validate_github_identity(&identity, target)?;
    Ok(VerifiedAttestation { identity, issuer })
}

fn validate_slsa_provenance_predicate(bundle: &Bundle) -> Result<()> {
    let SignatureContent::DsseEnvelope(envelope) = &bundle.content else {
        bail!("verified Sigstore bundle is not a DSSE in-toto attestation envelope");
    };
    let statement: InTotoStatementHeader = serde_json::from_slice(envelope.payload.as_bytes())
        .context("parse verified in-toto attestation statement")?;
    if statement.predicate_type != SLSA_PROVENANCE_V1_PREDICATE {
        bail!(
            "verified attestation predicateType '{}' does not match expected '{SLSA_PROVENANCE_V1_PREDICATE}'",
            statement.predicate_type
        );
    }
    Ok(())
}

fn validate_github_identity(identity: &str, target: &AttestationTarget) -> Result<()> {
    let identity_lower = identity.to_ascii_lowercase();
    let matched_prefix_len = std::iter::once(target.repo.as_str())
        .chain(target.accepted_repos.iter().map(String::as_str))
        .find_map(|repo| {
            let prefix = format!("https://github.com/{}/", repo.trim().to_ascii_lowercase());
            identity_lower.starts_with(&prefix).then_some(prefix.len())
        });
    let Some(prefix_len) = matched_prefix_len else {
        bail!(
            "attestation identity '{identity}' does not match expected repository '{}'",
            target.repo
        );
    };

    if let Some(workflow_path) = target.workflow_path.as_deref() {
        let rest = &identity[prefix_len..];
        let trimmed_path = workflow_path.trim_start_matches('/');
        if let Some(workflow_ref) = target.workflow_ref.as_deref() {
            let expected = format!("{trimmed_path}@{workflow_ref}");
            if rest != expected {
                bail!(
                    "attestation identity '{identity}' does not match expected workflow '{trimmed_path}@{workflow_ref}' in '{}'",
                    target.repo
                );
            }
        } else {
            let expected_workflow = format!("{trimmed_path}@");
            if !rest.starts_with(&expected_workflow) {
                bail!(
                    "attestation identity '{identity}' does not match expected workflow '{workflow_path}' in '{}'",
                    target.repo
                );
            }
        }
    }

    Ok(())
}

/// Fetch GitHub Artifact Attestations for `sha256_hex` and verify them under `policy`.
pub async fn fetch_and_verify_github_attestation(
    client: &reqwest::Client,
    sha256_hex: &str,
    target: &AttestationTarget,
    policy: AttestationPolicy,
) -> Result<AttestationOutcome> {
    if policy == AttestationPolicy::Off {
        return Ok(AttestationOutcome::Skipped);
    }

    let url = format!(
        "{}/repos/{}/attestations/sha256:{}?predicate_type={}&per_page=100",
        target.api_base(),
        target.repo.trim(),
        sha256_hex.trim().to_ascii_lowercase(),
        SLSA_PROVENANCE_V1_PREDICATE,
    );

    let response = client
        .get(&url)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .header(reqwest::header::USER_AGENT, "mesh-llm")
        .send()
        .await
        .with_context(|| format!("fetch GitHub attestations from {url}"))?;

    if response.status() == reqwest::StatusCode::NOT_FOUND {
        return handle_missing_attestation(policy, target, sha256_hex);
    }
    if !response.status().is_success() {
        let status = response.status();
        bail!(
            "GitHub attestation lookup for {} (sha256:{sha256_hex}) failed with HTTP {status}",
            target.repo
        );
    }

    let payload: GitHubAttestationsResponse = response
        .json()
        .await
        .context("parse GitHub attestations API response")?;

    if payload.attestations.is_empty() {
        return handle_missing_attestation(policy, target, sha256_hex);
    }

    let mut last_error: Option<anyhow::Error> = None;
    let mut tuf_verifier: Option<Verifier> = None;
    let mut tuf_attempted = false;
    let require_https_bundle_url = target.api_base_url.is_none();
    for record in &payload.attestations {
        let bundle_json =
            match resolve_record_bundle_json(client, record, require_https_bundle_url).await {
                Ok(json) => json,
                Err(err) => {
                    last_error = Some(err);
                    continue;
                }
            };
        match verify_bundle_for_sha256(sha256_hex, &bundle_json, target) {
            Ok(verified) => return Ok(AttestationOutcome::Verified(verified)),
            Err(err) => {
                // If the bundled Sigstore trusted root is older than a rotated
                // Rekor/Fulcio key, refresh via TUF once — but only on crypto or
                // trust-root errors (not identity/digest/parse failures), and
                // skip when using a custom test API base URL so offline tests
                // never hit the network.
                if target.api_base_url.is_none() && should_retry_with_tuf(&err) {
                    if !tuf_attempted {
                        tuf_attempted = true;
                        match refreshed_production_verifier().await {
                            Ok(v) => tuf_verifier = Some(v),
                            Err(tuf_err) => {
                                tracing::debug!(error = %tuf_err, "Sigstore TUF root refresh failed");
                            }
                        }
                    }
                    if let Some(ref verifier) = tuf_verifier {
                        match verify_bundle_with_verifier(
                            verifier,
                            sha256_hex,
                            &bundle_json,
                            target,
                        ) {
                            Ok(verified) => return Ok(AttestationOutcome::Verified(verified)),
                            Err(retry_err) => {
                                last_error = Some(retry_err);
                                continue;
                            }
                        }
                    }
                }
                last_error = Some(err);
            }
        }
    }

    Err(last_error.unwrap_or_else(|| {
        anyhow!(
            "no valid GitHub attestation found for {} (sha256:{sha256_hex})",
            target.repo
        )
    }))
}

fn handle_missing_attestation(
    policy: AttestationPolicy,
    target: &AttestationTarget,
    sha256_hex: &str,
) -> Result<AttestationOutcome> {
    match policy {
        AttestationPolicy::Required => bail!(
            "no GitHub Artifact Attestation found for {} (sha256:{sha256_hex})",
            target.repo
        ),
        AttestationPolicy::VerifyIfPresent => {
            tracing::debug!(
                repo = %target.repo,
                sha256 = sha256_hex,
                "no GitHub Artifact Attestation published for artifact; falling back to SHA-256"
            );
            Ok(AttestationOutcome::Unattested)
        }
        AttestationPolicy::Off => Ok(AttestationOutcome::Skipped),
    }
}

async fn resolve_record_bundle_json(
    client: &reqwest::Client,
    record: &GitHubAttestationRecord,
    require_https: bool,
) -> Result<String> {
    if let Some(bundle) = &record.bundle {
        return serde_json::to_string(bundle).context("serialize inline Sigstore bundle");
    }
    let Some(bundle_url) = record.bundle_url.as_deref() else {
        bail!("GitHub attestation record has neither inline bundle nor bundle_url");
    };
    if require_https && !bundle_url.starts_with("https://") {
        bail!("refusing non-HTTPS Sigstore bundle_url: {bundle_url}");
    }
    let mut response = client
        .get(bundle_url)
        .header(reqwest::header::USER_AGENT, "mesh-llm")
        .send()
        .await
        .with_context(|| format!("fetch Sigstore bundle from {bundle_url}"))?;
    if !response.status().is_success() {
        bail!(
            "Sigstore bundle download failed with HTTP {} from {bundle_url}",
            response.status()
        );
    }
    if let Some(content_length) = response.content_length()
        && content_length > MAX_BUNDLE_BYTES as u64
    {
        bail!(
            "Sigstore bundle response ({content_length} bytes) exceeds maximum allowed size ({MAX_BUNDLE_BYTES} bytes)"
        );
    }
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .context("read Sigstore bundle response bytes")?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_BUNDLE_BYTES {
            bail!(
                "Sigstore bundle response exceeds maximum allowed size ({MAX_BUNDLE_BYTES} bytes)"
            );
        }
        bytes.extend_from_slice(&chunk);
    }
    decode_bundle_bytes(&bytes, content_type.as_deref())
}
