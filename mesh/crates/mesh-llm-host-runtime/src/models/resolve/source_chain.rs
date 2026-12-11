//! Ordered download source-chain execution (Hugging Face <-> BitTorrent fallback).

use std::io::Write;

use anyhow::{Result, bail};
use mesh_llm_config::{DownloadSourceKind, DownloadsConfig};

use super::{
    ExactModelRef, canonicalize_model_ref_input, download_remote_catalog_model,
    matching_remote_catalog_primary_for_huggingface, parse_exact_model_ref,
    resolve_huggingface_file,
};
use crate::models::{DownloadSourceOverride, catalog, download_policy, remote_catalog, torrent};

pub(super) struct SourceDownloadRequest<'a> {
    pub(super) repo: &'a str,
    pub(super) revision: Option<&'a str>,
    pub(super) file_or_selector: &'a str,
    pub(super) label: &'a str,
    pub(super) catalog_model: Option<&'a remote_catalog::RemoteCatalogModel>,
    pub(super) direct: bool,
    pub(super) file_already_resolved: bool,
    pub(super) config: &'a DownloadsConfig,
    pub(super) sources: &'a [DownloadSourceKind],
    pub(super) progress: bool,
}

pub(super) async fn download_exact_ref_across_sources(
    input: &str,
    progress: bool,
    direct: bool,
    source_override: DownloadSourceOverride,
) -> Result<catalog::HfDownload> {
    let config = download_policy::active_downloads_config();
    let sources = download_policy::effective_sources_with_override(&config, source_override);

    if download_policy::is_direct_torrent_input(input) {
        return torrent::download_direct_torrent_ref(
            input,
            None,
            &config,
            source_override,
            progress,
        )
        .await;
    }

    let input = if sources.contains(&DownloadSourceKind::Huggingface) {
        canonicalize_model_ref_input(input).await?
    } else {
        input.trim().to_string()
    };

    match parse_exact_model_ref(&input)? {
        ExactModelRef::Catalog(model) => {
            let req = SourceDownloadRequest {
                repo: &model.repo,
                revision: model.revision.as_deref(),
                file_or_selector: model.source_file(),
                label: &input,
                catalog_model: Some(&model),
                direct,
                file_already_resolved: false,
                config: &config,
                sources: &sources,
                progress,
            };
            download_repo_across_sources(&req).await
        }
        ExactModelRef::HuggingFace {
            repo,
            revision,
            file,
        } => {
            let req = SourceDownloadRequest {
                repo: &repo,
                revision: revision.as_deref(),
                file_or_selector: &file,
                label: &input,
                catalog_model: None,
                direct,
                file_already_resolved: false,
                config: &config,
                sources: &sources,
                progress,
            };
            download_repo_across_sources(&req).await
        }
    }
}

pub(super) async fn download_repo_across_sources(
    req: &SourceDownloadRequest<'_>,
) -> Result<catalog::HfDownload> {
    if req.sources.is_empty() {
        bail!(
            "No download sources are active for {} (check [downloads].sources and [downloads.bittorrent].enabled)",
            req.label
        );
    }

    let mut errors = Vec::new();
    for (idx, source) in req.sources.iter().copied().enumerate() {
        let has_fallback = idx + 1 < req.sources.len();
        let attempt = match source {
            DownloadSourceKind::Huggingface => download_repo_via_huggingface(req).await,
            DownloadSourceKind::Bittorrent => {
                torrent::download_repo_via_bittorrent(
                    req.repo,
                    req.revision,
                    req.file_or_selector,
                    req.label,
                    req.config,
                    req.progress,
                )
                .await
            }
        };
        match attempt {
            Ok(download) => return Ok(download),
            Err(error) => {
                let can_fallback = has_fallback
                    && (source != DownloadSourceKind::Huggingface
                        || should_fallback_hf_error_to_bittorrent(&error));
                if !can_fallback {
                    if errors.is_empty() {
                        return Err(error);
                    }
                    errors.push(format!("{}: {error:#}", source.as_str()));
                    bail!("Failed to download {}: {}", req.label, errors.join(" | "));
                }
                tracing::warn!(
                    source = source.as_str(),
                    model = req.label,
                    "model download failed; trying next configured source: {error:#}"
                );
                if req.progress {
                    let mut err = mesh_llm_events::console_err();
                    let _ = writeln!(
                        err,
                        "⚠ {} download failed ({}), falling back to next source...",
                        source.as_str(),
                        error
                    );
                }
                errors.push(format!("{}: {error:#}", source.as_str()));
            }
        }
    }
    bail!("No download sources configured for {}", req.label)
}

async fn download_repo_via_huggingface(
    req: &SourceDownloadRequest<'_>,
) -> Result<catalog::HfDownload> {
    if let Some(model) = req.catalog_model {
        return download_remote_catalog_model(model, req.progress).await;
    }
    if req.file_already_resolved {
        return catalog::download_hf_repo_file_with_progress_label(
            req.repo,
            req.revision,
            req.file_or_selector,
            req.label,
            req.progress,
        )
        .await;
    }
    let file = resolve_huggingface_file(req.repo, req.revision, req.file_or_selector).await?;
    if !req.direct
        && let Some(model) =
            matching_remote_catalog_primary_for_huggingface(req.repo, req.revision, &file)
    {
        if req.progress {
            let mut err = mesh_llm_events::console_err();
            writeln!(err, "ℹ Using repackaged model from catalog: {}", model.name)?;
        }
        return download_remote_catalog_model(&model, req.progress).await;
    }
    catalog::download_hf_repo_file_with_progress_label(
        req.repo,
        req.revision,
        &file,
        req.label,
        req.progress,
    )
    .await
}

/// Only fall back from Hugging Face to third-party BitTorrent indexes on availability,
/// transport, rate-limit, or delisting failures — never on 401/403 private/gated repo
/// auth failures, which would leak private repo names to third-party indexes.
pub(super) fn should_fallback_hf_error_to_bittorrent(error: &anyhow::Error) -> bool {
    for cause in error.chain() {
        if let Some(hf_err) = cause.downcast_ref::<hf_hub::HFError>() {
            return match hf_err {
                hf_hub::HFError::AuthRequired { .. } | hf_hub::HFError::Forbidden { .. } => false,
                hf_hub::HFError::Http { context } => {
                    let status = context.status.as_u16();
                    matches!(status, 404 | 410 | 429 | 451 | 500..=599)
                }
                _ => true,
            };
        }
    }
    let text = format!("{error:#}").to_ascii_lowercase();
    if text.contains("401 unauthorized")
        || text.contains("403 forbidden")
        || text.contains("authentication required")
        || text.contains("forbidden")
        || text.contains("gated")
        || text.contains("invalid token")
    {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn fetch_mock_hf_status(status_line: &'static str) -> anyhow::Error {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let client = hf_hub::HFClientBuilder::new()
            .cache_dir(dir.path().to_path_buf())
            .endpoint(format!("http://{addr}"))
            .build()
            .unwrap();
        let err = client
            .model("private", "secret")
            .info()
            .send()
            .await
            .expect_err("mock HTTP error status should fail");
        server.abort();
        anyhow::Error::new(err)
    }

    #[tokio::test]
    async fn typed_hf_auth_and_forbidden_errors_never_fallback() {
        let auth_err = fetch_mock_hf_status("401 Unauthorized").await;
        assert!(matches!(
            auth_err.downcast_ref::<hf_hub::HFError>(),
            Some(hf_hub::HFError::AuthRequired { .. })
        ));
        assert!(!should_fallback_hf_error_to_bittorrent(&auth_err));

        let wrapped_auth = auth_err.context("Fetch Hugging Face repo private/secret@main");
        assert!(!should_fallback_hf_error_to_bittorrent(&wrapped_auth));

        let forbidden_err = fetch_mock_hf_status("403 Forbidden").await;
        assert!(matches!(
            forbidden_err.downcast_ref::<hf_hub::HFError>(),
            Some(hf_hub::HFError::Forbidden { .. })
        ));
        assert!(!should_fallback_hf_error_to_bittorrent(&forbidden_err));

        let wrapped_forbidden = forbidden_err.context("Fetch Hugging Face repo gated/model@main");
        assert!(!should_fallback_hf_error_to_bittorrent(&wrapped_forbidden));

        let not_found = fetch_mock_hf_status("404 Not Found").await;
        assert!(should_fallback_hf_error_to_bittorrent(&not_found));

        let server_err = fetch_mock_hf_status("503 Service Unavailable").await;
        assert!(
            matches!(
                server_err.downcast_ref::<hf_hub::HFError>(),
                Some(hf_hub::HFError::Http { .. })
            ),
            "expected typed HFError::Http for 503, got: {server_err:#}"
        );
        assert!(should_fallback_hf_error_to_bittorrent(&server_err));
    }

    #[test]
    fn auth_errors_do_not_fallback_to_third_party_indexes() {
        assert!(!should_fallback_hf_error_to_bittorrent(&anyhow::anyhow!(
            "HTTP 401 Unauthorized accessing private/model"
        )));
        assert!(!should_fallback_hf_error_to_bittorrent(&anyhow::anyhow!(
            "HTTP 403 Forbidden: gated repository"
        )));
        assert!(!should_fallback_hf_error_to_bittorrent(&anyhow::anyhow!(
            "Authentication required: invalid token"
        )));
        assert!(should_fallback_hf_error_to_bittorrent(&anyhow::anyhow!(
            "HTTP 404 Not Found"
        )));
        assert!(should_fallback_hf_error_to_bittorrent(&anyhow::anyhow!(
            "connection reset by peer"
        )));
    }
}
