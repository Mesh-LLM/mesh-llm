//! Managed model acquisition helpers.

use super::download_parts::MultipartDownloadProgress;
use super::download_transfer::{DownloadTransferStats, DownloadTransferTracker};
use super::track_managed_model_usage;
use anyhow::{Context, Result};
use hf_hub::progress::{DownloadEvent, Progress, ProgressEvent, ProgressHandler};
#[cfg(test)]
use hf_hub::progress::{FileProgress, FileStatus};
use mesh_llm_events::terminal_progress::{
    SpinnerHandle, clear_stderr_line, ratio_complete_u64, render_inline_progress_bar, start_spinner,
};
use mesh_llm_events::{ModelProgressStatus, OutputEvent, emit_event, interactive_tui_active};
#[cfg(test)]
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::LazyLock;
use std::sync::{Arc, Mutex};

const DOWNLOAD_PROGRESS_PREFIX_WIDTH: usize = "Downloading  100.0%  ".len();
const DOWNLOAD_PROGRESS_BAR_WIDTH: u16 = 32;

/// Get the canonical managed model root (the Hugging Face hub cache).
pub fn models_dir() -> PathBuf {
    crate::models::huggingface_hub_cache_dir()
}

/// Parse a size string like "20GB", "4.4GB", "491MB" into GB as f64.
pub fn parse_size_gb(s: &str) -> f64 {
    mesh_llm_types::models::parse_size_gb(s)
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct HfAsset {
    repo: String,
    revision: String,
    file: String,
}

impl HfAsset {
    fn repo_parts(&self) -> (&str, &str) {
        self.repo
            .split_once('/')
            .unwrap_or(("", self.repo.as_str()))
    }
}

fn expand_split_asset(asset: &HfAsset) -> Result<Vec<HfAsset>> {
    let re = regex_lite::Regex::new(r"-00001-of-(\d{5})\.gguf$").unwrap();
    let Some(caps) = re.captures(&asset.file) else {
        return Ok(vec![asset.clone()]);
    };
    let count: u32 = caps[1].parse()?;
    Ok((1..=count)
        .map(|index| HfAsset {
            repo: asset.repo.clone(),
            revision: asset.revision.clone(),
            file: asset
                .file
                .replace("-00001-of-", &format!("-{index:05}-of-")),
        })
        .collect())
}

fn is_mlx_primary_asset(file: &str) -> bool {
    matches!(file, "model.safetensors" | "model.safetensors.index.json")
        || is_split_mlx_first_shard_file(file)
}

/// Returns true if `file` is the first shard of a sharded MLX safetensors set,
/// i.e. `model-00001-of-NNNNN.safetensors`.
fn is_split_mlx_first_shard_file(file: &str) -> bool {
    let Some(rest) = file.strip_prefix("model-") else {
        return false;
    };
    let Some(rest) = rest.strip_suffix(".safetensors") else {
        return false;
    };
    let Some((left, right)) = rest.split_once("-of-") else {
        return false;
    };
    left == "00001" && right.len() == 5 && right.bytes().all(|b| b.is_ascii_digit())
}

/// Expands a first-shard MLX ref (`model-00001-of-NNNNN.safetensors`) into the
/// full list of shard assets without needing to download the index.
fn expand_split_mlx_first_shard(asset: &HfAsset) -> Vec<HfAsset> {
    let Some(rest) = asset.file.strip_prefix("model-00001-of-") else {
        return Vec::new();
    };
    let Some(total_str) = rest.strip_suffix(".safetensors") else {
        return Vec::new();
    };
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return Vec::new();
    }
    let Ok(count): Result<u32> = total_str.parse().map_err(anyhow::Error::from) else {
        return Vec::new();
    };
    (1..=count)
        .map(|index| HfAsset {
            repo: asset.repo.clone(),
            revision: asset.revision.clone(),
            file: format!("model-{index:05}-of-{total_str}.safetensors"),
        })
        .collect()
}

fn mlx_sidecar_assets(asset: &HfAsset) -> Vec<(bool, HfAsset)> {
    [
        (true, "tokenizer.json"),
        (false, "tokenizer_config.json"),
        (false, "chat_template.jinja"),
        (false, "chat_template.json"),
    ]
    .into_iter()
    .map(|(required, file)| {
        (
            required,
            HfAsset {
                repo: asset.repo.clone(),
                revision: asset.revision.clone(),
                file: file.to_string(),
            },
        )
    })
    .collect()
}

fn is_optional_metadata(required: bool, _asset: &HfAsset) -> bool {
    !required
}

fn parse_safetensors_index_shards(index: &serde_json::Value) -> Result<Vec<String>> {
    let weight_map = index["weight_map"]
        .as_object()
        .context("missing weight_map in safetensors index")?;
    let mut shards = std::collections::BTreeSet::new();
    for file in weight_map.values() {
        let file = file
            .as_str()
            .context("weight_map value in safetensors index is not a string")?;
        shards.insert(file.to_string());
    }
    Ok(shards.into_iter().collect())
}

async fn ensure_cached_hf_asset(api: &hf_hub::HFClient, asset: &HfAsset) -> Result<PathBuf> {
    let (owner, name) = asset.repo_parts();
    api.model(owner, name)
        .download_file()
        .filename(asset.file.clone())
        .revision(asset.revision.clone())
        .send()
        .await
        .map_err(|error| hf_file_download_error(error.into(), asset))
}

async fn mlx_sharded_weight_assets(
    api: &hf_hub::HFClient,
    asset: &HfAsset,
) -> Result<Vec<HfAsset>> {
    if asset.file != "model.safetensors.index.json" {
        return Ok(Vec::new());
    }
    let index_path = ensure_cached_hf_asset(api, asset).await?;
    let index_text = std::fs::read_to_string(&index_path)
        .with_context(|| format!("Read {}", index_path.display()))?;
    let index: serde_json::Value = serde_json::from_str(&index_text)
        .with_context(|| format!("Parse {}", index_path.display()))?;
    Ok(parse_safetensors_index_shards(&index)?
        .into_iter()
        .map(|file| HfAsset {
            repo: asset.repo.clone(),
            revision: asset.revision.clone(),
            file,
        })
        .collect())
}

#[cfg(test)]
type DownloadHfAssetsOverrideFn =
    Arc<dyn Fn(&str, Vec<HfAsset>) -> Result<Vec<PathBuf>> + Send + Sync>;

#[cfg(test)]
type DownloadPlanObserverFn = Arc<dyn Fn(&str, Vec<(bool, String)>) + Send + Sync>;

#[cfg(test)]
type DownloadHfAssetsLabelOverrideFn = Arc<dyn Fn(&str) -> Result<Vec<PathBuf>> + Send + Sync>;

#[cfg(test)]
static DOWNLOAD_HF_ASSETS_OVERRIDE: LazyLock<Mutex<HashMap<String, DownloadHfAssetsOverrideFn>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(test)]
static DOWNLOAD_PLAN_OBSERVER: LazyLock<Mutex<Option<DownloadPlanObserverFn>>> =
    LazyLock::new(|| Mutex::new(None));

#[cfg(test)]
pub(crate) struct DownloadHfAssetsOverrideGuard(String);

#[cfg(test)]
pub(crate) struct DownloadPlanObserverGuard;

#[cfg(test)]
impl DownloadHfAssetsOverrideGuard {
    fn set(label: String, func: DownloadHfAssetsOverrideFn) -> Self {
        let mut map = DOWNLOAD_HF_ASSETS_OVERRIDE.lock().unwrap();
        map.insert(label.clone(), func);
        DownloadHfAssetsOverrideGuard(label)
    }
}

#[cfg(test)]
pub(crate) fn set_download_hf_assets_label_override(
    label: String,
    func: DownloadHfAssetsLabelOverrideFn,
) -> DownloadHfAssetsOverrideGuard {
    DownloadHfAssetsOverrideGuard::set(
        label,
        Arc::new(move |label, assets| {
            if let Some(observer) = DOWNLOAD_PLAN_OBSERVER.lock().unwrap().clone() {
                let plan = initial_download_plan_for_assets(assets)?;
                observer(
                    label,
                    plan.into_iter()
                        .map(|(required, asset)| (required, asset.file))
                        .collect(),
                );
            }
            func(label)
        }),
    )
}

#[cfg(test)]
impl DownloadPlanObserverGuard {
    pub(crate) fn set(func: DownloadPlanObserverFn) -> Self {
        let mut slot = DOWNLOAD_PLAN_OBSERVER.lock().unwrap();
        *slot = Some(func);
        Self
    }
}

#[cfg(test)]
impl Drop for DownloadHfAssetsOverrideGuard {
    fn drop(&mut self) {
        let mut map = DOWNLOAD_HF_ASSETS_OVERRIDE.lock().unwrap();
        map.remove(&self.0);
    }
}

#[cfg(test)]
impl Drop for DownloadPlanObserverGuard {
    fn drop(&mut self) {
        let mut slot = DOWNLOAD_PLAN_OBSERVER.lock().unwrap();
        *slot = None;
    }
}

async fn download_hf_assets(
    label: &str,
    assets: Vec<HfAsset>,
    progress: bool,
) -> Result<HfAssetsDownload> {
    let label = label.to_string();
    #[cfg(test)]
    {
        let func = DOWNLOAD_HF_ASSETS_OVERRIDE
            .lock()
            .unwrap()
            .get(&label)
            .cloned();
        if let Some(func) = func {
            return Ok(HfAssetsDownload {
                paths: func(&label, assets)?,
                transfer_stats: None,
            });
        }
    }
    let api = super::build_hf_tokio_api(false)?;
    download_hf_assets_async(&api, &label, assets, progress).await
}

#[derive(Debug)]
struct HfAssetsDownload {
    paths: Vec<PathBuf>,
    transfer_stats: Option<DownloadTransferStats>,
}

#[derive(Debug)]
pub struct HfDownload {
    pub path: PathBuf,
    pub paths: Vec<PathBuf>,
    pub transfer_stats: Option<DownloadTransferStats>,
}

struct HfDownloadProgress {
    visible: Option<Arc<MeshDownloadProgress>>,
    transfer: Arc<Mutex<DownloadTransferTracker>>,
}

impl ProgressHandler for HfDownloadProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        if let Some(visible) = &self.visible {
            visible.on_progress(event);
        }
        let ProgressEvent::Download(event) = event else {
            return;
        };
        if let Ok(mut transfer) = self.transfer.lock() {
            transfer.apply_download_event(event);
        }
    }
}

struct MeshDownloadProgressState {
    filename: String,
    total: u64,
    downloaded: u64,
    bytes_per_sec: Option<f64>,
    drawn_line: bool,
    last_draw: Option<std::time::Instant>,
}

struct MeshDownloadProgress {
    preflight_spinner: Mutex<Option<SpinnerHandle>>,
    state: Mutex<MeshDownloadProgressState>,
}

impl MeshDownloadProgress {
    fn new(filename: String) -> Self {
        let spinner_message = format!("Preparing download {}", filename);
        let preflight_spinner = if interactive_tui_active() {
            None
        } else {
            Some(start_spinner(&spinner_message))
        };
        Self {
            preflight_spinner: Mutex::new(preflight_spinner),
            state: Mutex::new(MeshDownloadProgressState {
                filename,
                total: 0,
                downloaded: 0,
                bytes_per_sec: None,
                drawn_line: false,
                last_draw: None,
            }),
        }
    }

    fn draw(state: &mut MeshDownloadProgressState, force: bool) {
        let mut err = mesh_llm_events::console_err();
        if !force && state.downloaded == 0 && state.total == 0 {
            return;
        }
        let now = std::time::Instant::now();
        if !force
            && state.last_draw.is_some_and(|last| {
                now.duration_since(last) < std::time::Duration::from_millis(150)
            })
        {
            return;
        }
        state.last_draw = Some(now);
        if interactive_tui_active() {
            emit_model_progress(
                &state.filename,
                Some(&state.filename),
                Some(state.downloaded),
                (state.total > 0).then_some(state.total),
                if force {
                    ModelProgressStatus::Ready
                } else {
                    ModelProgressStatus::Downloading
                },
            );
            return;
        }
        if force {
            let _ = clear_stderr_line();
            state.drawn_line = false;
            return;
        }
        let percent = if state.total == 0 {
            0
        } else {
            ((state.downloaded as f64 / state.total as f64) * 1000.0).round() as usize
        };
        let percent_major = (percent.min(1000)) / 10;
        let percent_minor = (percent.min(1000)) % 10;
        let speed_suffix = state
            .bytes_per_sec
            .filter(|bytes_per_sec| *bytes_per_sec > 0.0)
            .map(|bytes_per_sec| format!(" · {}/s", format_download_bytes(bytes_per_sec as u64)))
            .unwrap_or_default();
        let (ratio, total_display) = match state.total {
            0 => (0.0, "?".to_string()),
            total => (
                ratio_complete_u64(state.downloaded, total),
                format_download_bytes(total),
            ),
        };
        let bar = render_inline_progress_bar(ratio, DOWNLOAD_PROGRESS_BAR_WIDTH);
        let _ = write!(
            err,
            "\r\x1b[KDownloading  {:>3}.{:01}%  {}  {} / {}{}",
            percent_major,
            percent_minor,
            bar,
            format_download_bytes(state.downloaded),
            total_display,
            speed_suffix,
        );
        state.drawn_line = true;
        let _ = err.flush();
    }

    fn apply_download_event(state: &mut MeshDownloadProgressState, event: &DownloadEvent) {
        match event {
            DownloadEvent::Start { total_bytes, .. } => {
                if *total_bytes > 0 {
                    state.total = state.total.max(*total_bytes);
                }
            }
            DownloadEvent::Progress { files } => {
                if let Some(first) = files.first()
                    && !first.filename.is_empty()
                {
                    state.filename = first.filename.clone();
                }
                if !files.is_empty() {
                    let reported_downloaded: u64 =
                        files.iter().map(|file| file.bytes_completed).sum();
                    state.downloaded = state.downloaded.max(reported_downloaded);
                    let reported_total: u64 = files.iter().map(|file| file.total_bytes).sum();
                    if reported_total > 0 {
                        state.total = state.total.max(reported_total);
                    }
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                bytes_per_sec,
            } => {
                state.downloaded = state.downloaded.max(*bytes_completed);
                if *total_bytes > 0 {
                    state.total = state.total.max(*total_bytes);
                }
                state.bytes_per_sec = *bytes_per_sec;
            }
            DownloadEvent::Complete => {
                if state.total > 0 {
                    state.downloaded = state.total;
                }
                state.bytes_per_sec = None;
            }
        }
    }

    fn showed_meaningful_progress(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.downloaded > 0 || state.total > 0)
            .unwrap_or(false)
    }
}

impl ProgressHandler for MeshDownloadProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        Self::apply_download_event(&mut state, event);
        let should_show_progress = state.downloaded > 0 || state.total > 0;
        let force = matches!(event, DownloadEvent::Complete) && should_show_progress;
        if should_show_progress {
            if let Ok(mut spinner) = self.preflight_spinner.lock() {
                spinner.take();
            }
            Self::draw(&mut state, force);
        } else if matches!(event, DownloadEvent::Complete)
            && let Ok(mut spinner) = self.preflight_spinner.lock()
        {
            spinner.take();
        }
    }
}

impl Drop for MeshDownloadProgress {
    fn drop(&mut self) {
        if let Ok(mut spinner) = self.preflight_spinner.lock() {
            spinner.take();
        }
        if !interactive_tui_active()
            && self
                .state
                .lock()
                .map(|state| state.drawn_line)
                .unwrap_or(false)
        {
            let _ = clear_stderr_line();
        }
    }
}

fn format_download_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1}GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.0}MB", bytes as f64 / 1e6)
    } else if bytes >= 1_000 {
        format!("{:.0}KB", bytes as f64 / 1e3)
    } else {
        format!("{bytes}B")
    }
}

fn emit_model_progress(
    label: &str,
    file: Option<&str>,
    downloaded_bytes: Option<u64>,
    total_bytes: Option<u64>,
    status: ModelProgressStatus,
) {
    let _ = emit_event(OutputEvent::ModelDownloadProgress {
        label: label.to_string(),
        file: file.map(ToOwned::to_owned),
        downloaded_bytes,
        total_bytes,
        status,
    });
}

fn emit_or_print_model_progress(
    label: &str,
    file: Option<&str>,
    downloaded_bytes: Option<u64>,
    total_bytes: Option<u64>,
    status: ModelProgressStatus,
    _fallback: impl FnOnce(),
) {
    emit_model_progress(label, file, downloaded_bytes, total_bytes, status);
}

async fn download_hf_assets_async(
    api: &hf_hub::HFClient,
    label: &str,
    assets: Vec<HfAsset>,
    progress: bool,
) -> Result<HfAssetsDownload> {
    let mut console = mesh_llm_events::console_err();
    let download_plan = download_plan_for_assets(api, assets).await?;
    if progress {
        emit_or_print_model_progress(
            label,
            None,
            None,
            None,
            ModelProgressStatus::Ensuring,
            || {
                let _ = writeln!(console, "📥 Ensuring {} is available locally...", label);
            },
        );
    }

    #[cfg(test)]
    {
        if let Some(observer) = DOWNLOAD_PLAN_OBSERVER.lock().unwrap().clone() {
            observer(
                label,
                download_plan
                    .iter()
                    .map(|(required, asset)| (*required, asset.file.clone()))
                    .collect(),
            );
        }
    }

    let mut primary_paths = Vec::new();
    let mut transfer_stats = Vec::new();
    let mut multipart_progress = MultipartDownloadProgress::new(
        label,
        download_plan
            .iter()
            .filter(|(required, asset)| is_required_primary_asset(*required, asset))
            .count(),
    );
    let mut multipart_terminal_line_drawn = false;
    for (required, asset) in download_plan {
        let (owner, name) = asset.repo_parts();
        let api_repo = api.model(owner, name);
        if progress
            && multipart_progress.is_multipart()
            && is_required_primary_asset(required, &asset)
        {
            let terminal_frame_mode = if multipart_terminal_line_drawn {
                MultipartTerminalFrameMode::RepaintPreviousLine
            } else {
                multipart_terminal_line_drawn = true;
                MultipartTerminalFrameMode::AppendFreshLine
            };
            emit_multipart_progress(
                &multipart_progress,
                ModelProgressStatus::Downloading,
                terminal_frame_mode,
            );
        }
        let multipart_controls_terminal = progress
            && multipart_progress.is_multipart()
            && is_required_primary_asset(required, &asset)
            && !interactive_tui_active();
        if should_emit_required_asset_ensuring(progress, required, multipart_controls_terminal) {
            emit_or_print_model_progress(
                label,
                Some(&asset.file),
                None,
                None,
                ModelProgressStatus::Ensuring,
                || {
                    let _ = writeln!(console, "   📥 Ensuring model {}", asset.file);
                },
            );
        }
        let visible_tracker = if progress && required {
            Some(Arc::new(MeshDownloadProgress::new(asset.file.clone())))
        } else {
            None
        };
        let transfer_tracker =
            required.then(|| Arc::new(Mutex::new(DownloadTransferTracker::default())));
        let progress_handler: Option<Progress> = transfer_tracker.as_ref().map(|tracker| {
            Arc::new(HfDownloadProgress {
                visible: visible_tracker.clone(),
                transfer: Arc::clone(tracker),
            })
            .into()
        });
        let cached_before = transfer_tracker.is_some()
            && api_repo
                .download_file()
                .filename(asset.file.clone())
                .revision(asset.revision.clone())
                .local_files_only(true)
                .send()
                .await
                .is_ok();
        let path = match api_repo
            .download_file()
            .filename(asset.file.clone())
            .revision(asset.revision.clone())
            .maybe_progress(progress_handler)
            .send()
            .await
        {
            Ok(path) => {
                if progress {
                    emit_completed_asset_progress(
                        required,
                        label,
                        &asset.file,
                        &path,
                        visible_tracker.as_ref(),
                    );
                }
                path
            }
            Err(_) if is_optional_metadata(required, &asset) => {
                continue;
            }
            Err(err) => return Err(hf_file_download_error(err.into(), &asset)),
        };
        if let Some(tracker) = transfer_tracker
            && let Ok(mut tracker) = tracker.lock()
            && let Some(stats) =
                std::mem::take(&mut *tracker).finish_with_file_fallback(cached_before, &path)
        {
            transfer_stats.push(stats);
        }
        if is_required_primary_asset(required, &asset) {
            primary_paths.push(path);
            multipart_progress.complete_required_part();
            if progress && multipart_progress.is_multipart() {
                emit_multipart_progress(
                    &multipart_progress,
                    ModelProgressStatus::Downloading,
                    MultipartTerminalFrameMode::RepaintPreviousLine,
                );
            }
        } else {
            multipart_progress.complete_optional_metadata();
        }
    }

    Ok(HfAssetsDownload {
        paths: primary_paths,
        transfer_stats: DownloadTransferStats::combine(transfer_stats),
    })
}

fn hf_file_download_error(error: anyhow::Error, asset: &HfAsset) -> anyhow::Error {
    error
        .context(format!(
            "Cache Hugging Face asset {}/{}@{}. {}",
            asset.repo,
            asset.file,
            asset.revision,
            skippy_model_hf::download_cache_diagnostic(),
        ))
        .context(skippy_model_hf::ModelDownloadError)
}

fn emit_completed_asset_progress(
    required: bool,
    label: &str,
    asset_file: &str,
    path: &Path,
    visible_tracker: Option<&Arc<MeshDownloadProgress>>,
) {
    let mut err = mesh_llm_events::console_err();
    if required && interactive_tui_active() {
        emit_required_asset_ready_progress(label, asset_file, path, visible_tracker);
    } else if interactive_tui_active() {
        emit_or_print_model_progress(
            label,
            Some(asset_file),
            None,
            None,
            ModelProgressStatus::Ready,
            || {
                let _ = writeln!(err, "   Downloaded model metadata {asset_file}");
            },
        );
    }
}

fn emit_required_asset_ready_progress(
    label: &str,
    asset_file: &str,
    path: &Path,
    visible_tracker: Option<&Arc<MeshDownloadProgress>>,
) {
    let mut err = mesh_llm_events::console_err();
    let showed_progress =
        visible_tracker.is_some_and(|tracker| tracker.showed_meaningful_progress());
    if showed_progress {
        emit_or_print_model_progress(
            label,
            Some(asset_file),
            None,
            None,
            ModelProgressStatus::Ready,
            || {
                let _ = writeln!(err, "   ✅ Ready {asset_file}");
            },
        );
    } else if let Ok(meta) = std::fs::metadata(path) {
        emit_or_print_model_progress(
            label,
            Some(asset_file),
            Some(meta.len()),
            Some(meta.len()),
            ModelProgressStatus::Ready,
            || {
                let _ = writeln!(
                    err,
                    "   ✅ Ready {} ({})",
                    asset_file,
                    format_download_bytes(meta.len())
                );
            },
        );
    } else {
        emit_or_print_model_progress(
            label,
            Some(asset_file),
            None,
            None,
            ModelProgressStatus::Ready,
            || {
                let _ = writeln!(err, "   ✅ Ready {asset_file}");
            },
        );
    }
}

fn is_required_primary_asset(required: bool, asset: &HfAsset) -> bool {
    required && asset.file != "config.json"
}

fn should_emit_required_asset_ensuring(
    progress: bool,
    required: bool,
    multipart_controls_terminal: bool,
) -> bool {
    progress && required && !multipart_controls_terminal
}

fn emit_multipart_progress(
    progress: &MultipartDownloadProgress,
    status: ModelProgressStatus,
    terminal_frame_mode: MultipartTerminalFrameMode,
) {
    let (completed, total) = progress.snapshot();
    let completed = u64::try_from(completed).unwrap_or(u64::MAX);
    let total = u64::try_from(total).unwrap_or(u64::MAX);
    let label = multipart_progress_label(progress.label());
    if interactive_tui_active() {
        emit_model_progress(&label, None, Some(completed), Some(total), status);
    } else {
        print_multipart_terminal_progress(progress, terminal_frame_mode);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MultipartTerminalFrameMode {
    AppendFreshLine,
    RepaintPreviousLine,
}

fn print_multipart_terminal_progress(
    progress: &MultipartDownloadProgress,
    terminal_frame_mode: MultipartTerminalFrameMode,
) {
    let mut err = mesh_llm_events::console_err();
    let _ = write!(
        err,
        "{}",
        multipart_progress_terminal_frame(progress, terminal_frame_mode)
    );
    let _ = err.flush();
}

fn multipart_progress_terminal_frame(
    progress: &MultipartDownloadProgress,
    terminal_frame_mode: MultipartTerminalFrameMode,
) -> String {
    let line = multipart_progress_terminal_line(progress);
    match terminal_frame_mode {
        MultipartTerminalFrameMode::AppendFreshLine => format!("\r\x1b[2K{line}\n"),
        MultipartTerminalFrameMode::RepaintPreviousLine => format!("\x1b[1A\r\x1b[2K{line}\n"),
    }
}

fn multipart_progress_terminal_line(progress: &MultipartDownloadProgress) -> String {
    let (completed, total) = progress.snapshot();
    let completed = u64::try_from(completed).unwrap_or(u64::MAX);
    let total = u64::try_from(total).unwrap_or(u64::MAX);
    let percent = ratio_complete_u64(completed, total);
    let prefix = format!(
        "{:<width$}",
        "Parts",
        width = DOWNLOAD_PROGRESS_PREFIX_WIDTH
    );
    let bar = render_inline_progress_bar(percent, DOWNLOAD_PROGRESS_BAR_WIDTH);
    format!("{prefix}{bar}  {completed}/{total}")
}

fn multipart_progress_label(label: &str) -> String {
    format!("parts::{label}")
}

async fn download_plan_for_assets(
    api: &hf_hub::HFClient,
    assets: Vec<HfAsset>,
) -> Result<std::collections::BTreeSet<(bool, HfAsset)>> {
    let mut download_plan = initial_download_plan_for_assets(assets)?;
    let current_plan: Vec<(bool, HfAsset)> = download_plan.iter().cloned().collect();
    for (_, asset) in current_plan {
        if !is_mlx_primary_asset(&asset.file) {
            continue;
        }
        for sidecar in mlx_sidecar_assets(&asset) {
            download_plan.insert(sidecar);
        }
        // Expand shards from an index file (downloads index to discover shard names)
        for shard in mlx_sharded_weight_assets(api, &asset).await? {
            download_plan.insert((true, shard));
        }
        // Expand shards from a first-shard ref without needing to download the index
        for shard in expand_split_mlx_first_shard(&asset) {
            download_plan.insert((true, shard));
        }
    }
    Ok(download_plan)
}

fn initial_download_plan_for_assets(
    assets: Vec<HfAsset>,
) -> Result<std::collections::BTreeSet<(bool, HfAsset)>> {
    let mut download_plan = std::collections::BTreeSet::new();
    let mut config_repos = std::collections::BTreeSet::new();

    for asset in assets {
        for expanded in expand_split_asset(&asset)? {
            config_repos.insert((expanded.repo.clone(), expanded.revision.clone()));
            download_plan.insert((true, expanded));
        }
    }

    for (repo, revision) in config_repos {
        let config = HfAsset {
            repo,
            revision,
            file: "config.json".to_string(),
        };
        if !download_plan.contains(&(true, config.clone())) {
            download_plan.insert((false, config));
        }
    }

    Ok(download_plan)
}

#[cfg(test)]
pub async fn download_hf_repo_file(
    repo: &str,
    revision: Option<&str>,
    file: &str,
) -> Result<PathBuf> {
    download_hf_repo_file_with_progress(repo, revision, file, true).await
}

#[cfg(test)]
pub async fn download_hf_repo_file_with_progress(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    progress: bool,
) -> Result<PathBuf> {
    download_hf_repo_file_with_progress_label(
        repo,
        revision,
        file,
        &format!("{repo}/{file}@{}", revision.unwrap_or("main")),
        progress,
    )
    .await
    .map(|download| download.path)
}

/// Every caller that fetches a model file goes through here, for the exact-ref
/// paths and for `serve --model <catalog name>` alike.
pub async fn download_hf_repo_file_with_progress_label(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    label: &str,
    progress: bool,
) -> Result<HfDownload> {
    fetch_hf_repo_file(repo, revision, file, label, progress).await
}

async fn fetch_hf_repo_file(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    label: &str,
    progress: bool,
) -> Result<HfDownload> {
    let sources = super::download_policy::effective_sources_for_model(Some(label));
    let mut last_error: Option<anyhow::Error> = None;

    for source in &sources {
        if super::download_policy::is_huggingface_source(source) {
            match fetch_hf_repo_file_from_huggingface(repo, revision, file, label, progress).await {
                Ok(download) => {
                    super::resolve::source_chain::notify_cached_hf_files(
                        repo,
                        revision,
                        &download.paths,
                    )
                    .await;
                    return Ok(download);
                }
                Err(err) => {
                    if !super::resolve::source_chain::should_fallback_hf_error_to_plugin(&err) {
                        return Err(err);
                    }
                    last_error = Some(err);
                }
            }
        } else {
            match fetch_hf_repo_file_from_plugin(source, repo, revision, file).await {
                Ok(download) => return Ok(download),
                Err(err) => {
                    tracing::warn!(
                        source = %source,
                        repo,
                        file,
                        error = %err,
                        "model_source.v1 plugin fetch failed"
                    );
                    last_error = Some(err);
                }
            }
        }
    }

    Err(last_error.unwrap_or_else(|| {
        anyhow::anyhow!("No configured download source succeeded for {repo}/{file}")
    }))
}

async fn fetch_hf_repo_file_from_plugin(
    plugin_name: &str,
    repo: &str,
    revision: Option<&str>,
    file: &str,
) -> Result<HfDownload> {
    let revision_name = revision.unwrap_or("main").to_string();
    let asset = HfAsset {
        repo: repo.to_string(),
        revision: revision_name.clone(),
        file: file.to_string(),
    };
    let plan = initial_download_plan_for_assets(vec![asset.clone()])?;
    let required_files = plan
        .into_iter()
        .filter(|(required, _)| *required)
        .map(|(_, item)| item.file)
        .collect::<Vec<_>>();
    let (committed, transfer_stats) = super::resolve::source_chain::fetch_repo_files_via_plugin(
        plugin_name,
        repo,
        revision,
        &required_files,
        &std::collections::BTreeMap::new(),
    )
    .await?;
    let mut paths: Vec<PathBuf> = committed.files.values().cloned().collect();
    paths.sort();
    let path = paths
        .iter()
        .find(|path| path_suffix_matches_ignore_case(path, &asset.file))
        .cloned()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Model source plugin '{plugin_name}' did not commit requested asset {repo}/{file}@{revision_name}"
            )
        })?;
    let display_name = Path::new(&asset.file)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(&asset.file);
    let model_ref = format!("{repo}@{}/{file}", committed.revision);
    if let Err(err) =
        track_managed_model_usage(&path, &paths, display_name, Some(&model_ref), plugin_name)
    {
        tracing::warn!(
            "failed to record managed model usage for {}: {err}",
            path.display()
        );
    }
    Ok(HfDownload {
        path,
        paths,
        transfer_stats,
    })
}

async fn fetch_hf_repo_file_from_huggingface(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    label: &str,
    progress: bool,
) -> Result<HfDownload> {
    let revision = revision.unwrap_or("main").to_string();
    let asset = HfAsset {
        repo: repo.to_string(),
        revision: revision.clone(),
        file: file.to_string(),
    };
    let mut retried_dangling_symlink = false;
    let (path, paths, transfer_stats) = loop {
        // The file request applies the usage classifier's marker. Planning
        // and local path resolution preserve their original errors.
        let HfAssetsDownload {
            mut paths,
            transfer_stats,
        } = download_hf_assets(label, vec![asset.clone()], progress).await?;
        paths.sort();
        let path = paths
            .iter()
            .find(|path| path_suffix_matches_ignore_case(path, &asset.file))
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Downloaded Hugging Face asset not found in cache: {repo}/{file}@{revision}"
                )
            })?;
        let resolution_error = match std::fs::canonicalize(&path) {
            Ok(_) => break (path, paths, transfer_stats),
            Err(err) => err,
        };
        if resolution_error.kind() != std::io::ErrorKind::NotFound {
            return Err(resolution_error).with_context(|| {
                format!(
                    "Resolve downloaded Hugging Face asset {repo}/{file}@{revision} at {}",
                    path.display()
                )
            });
        }
        let is_symlink = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata.file_type().is_symlink(),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("Inspect downloaded Hugging Face asset {}", path.display())
                });
            }
        };
        if !is_symlink {
            return Err(resolution_error).with_context(|| {
                format!(
                    "Resolve downloaded Hugging Face asset {repo}/{file}@{revision} at {}",
                    path.display()
                )
            });
        }
        std::fs::remove_file(&path).with_context(|| {
            format!(
                "Remove dangling Hugging Face snapshot pointer {}",
                path.display()
            )
        })?;
        if retried_dangling_symlink {
            anyhow::bail!(
                "Downloaded Hugging Face asset remained a dangling snapshot symlink after one retry: {repo}/{file}@{revision}"
            );
        }
        retried_dangling_symlink = true;
    };
    let display_name = Path::new(&asset.file)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(&asset.file);
    let model_ref = format!("{repo}@{revision}/{file}");
    if let Err(err) =
        track_managed_model_usage(&path, &paths, display_name, Some(&model_ref), "huggingface")
    {
        tracing::warn!(
            "failed to record managed model usage for {}: {err}",
            path.display()
        );
    }
    Ok(HfDownload {
        path,
        paths,
        transfer_stats,
    })
}

fn path_suffix_matches_ignore_case(path: &Path, expected: &str) -> bool {
    let expected_parts = expected
        .split(['/', '\\'])
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();

    if expected_parts.is_empty() {
        return false;
    }

    let mut path_parts = path.iter().rev();

    for expected_part in expected_parts.iter().rev() {
        let Some(path_part) = path_parts.next() else {
            return false;
        };

        let Some(path_part) = path_part.to_str() else {
            return false;
        };

        if !path_part.eq_ignore_ascii_case(expected_part) {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn required_config_download_stops_when_hub_retry_after_exceeds_budget() {
        use axum::response::IntoResponse;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let requests = Arc::new(AtomicUsize::new(0));
        let hub_requests = Arc::clone(&requests);
        let app = axum::Router::new().route(
            "/owner/model/resolve/main/config.json",
            axum::routing::head(move || {
                let count = hub_requests.fetch_add(1, Ordering::Relaxed);
                async move {
                    if count == 0 {
                        (
                            axum::http::StatusCode::SERVICE_UNAVAILABLE,
                            [(axum::http::header::RETRY_AFTER, "3600")],
                        )
                            .into_response()
                    } else {
                        axum::http::StatusCode::NOT_FOUND.into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let cache = tempfile::tempdir().unwrap();
        const TEST_USER_AGENT: &str = "mesh-llm-catalog-test";
        let client = hf_hub::HFClient::builder()
            .endpoint(endpoint)
            .token("")
            .user_agent(TEST_USER_AGENT)
            .client_builder(|| {
                mesh_llm_system::local_http::local_http_client_builder().user_agent(TEST_USER_AGENT)
            })
            .cache_dir(cache.path())
            .retry_max_attempts(1)
            .retry_base_delay(std::time::Duration::from_millis(1))
            .build()
            .unwrap();
        let asset = HfAsset {
            repo: "owner/model".into(),
            revision: "main".into(),
            file: "config.json".into(),
        };

        let result = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            download_hf_assets_async(&client, "required-config", vec![asset], false),
        )
        .await;
        server.abort();

        let error = result.unwrap().unwrap_err();
        assert!(
            matches!(error.downcast_ref::<hf_hub::HFError>(),
                Some(hf_hub::HFError::Http { context }) if context.status.as_u16() == 503),
            "{error:#}"
        );
        assert_eq!(requests.load(Ordering::Relaxed), 1);
        assert_eq!(std::fs::read_dir(cache.path()).unwrap().count(), 0);
    }

    #[test]
    fn test_split_gguf_detection() {
        let re = regex_lite::Regex::new(r"-00001-of-(\d{5})\.gguf$").unwrap();

        // Should match split GGUFs
        let caps = re.captures("Model-Q4_K_M-00001-of-00004.gguf");
        assert!(caps.is_some());
        assert_eq!(&caps.unwrap()[1], "00004");

        let caps = re.captures("Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf");
        assert!(caps.is_some());

        let caps = re.captures("MiniMax-M2.5-Q4_K_M-00001-of-00004.gguf");
        assert!(caps.is_some());

        // Should NOT match non-split or other parts
        assert!(re.captures("Model-Q4_K_M.gguf").is_none());
        assert!(re.captures("Model-Q4_K_M-00002-of-00004.gguf").is_none());
        assert!(re.captures("Model-Q4_K_M-00001-of-00004.bin").is_none());
    }

    #[test]
    fn test_split_url_generation() {
        let filename = "Model-Q4_K_M-00001-of-00003.gguf";
        let url = "https://huggingface.co/org/repo/resolve/main/Model-Q4_K_M-00001-of-00003.gguf";

        let mut files = Vec::new();
        for i in 1..=3u32 {
            let part_filename = filename.replace("-00001-of-", &format!("-{i:05}-of-"));
            let part_url = url.replace("-00001-of-", &format!("-{i:05}-of-"));
            files.push((part_filename, part_url));
        }

        assert_eq!(files.len(), 3);
        assert_eq!(files[0].0, "Model-Q4_K_M-00001-of-00003.gguf");
        assert_eq!(files[1].0, "Model-Q4_K_M-00002-of-00003.gguf");
        assert_eq!(files[2].0, "Model-Q4_K_M-00003-of-00003.gguf");
        assert!(files[0].1.contains("-00001-of-"));
        assert!(files[1].1.contains("-00002-of-"));
        assert!(files[2].1.contains("-00003-of-"));
    }

    #[test]
    fn path_file_name_matches_nested_path_ignore_case() {
        let path = Path::new("/tmp/cache/Subdir/Model.Q4_K_M.gguf");
        assert!(path_suffix_matches_ignore_case(
            path,
            "subdir/model.q4_k_m.gguf"
        ));
    }

    #[test]
    fn path_file_name_matches_rejects_wrong_suffix() {
        let path = Path::new("/tmp/cache/other/Model.Q4_K_M.gguf");
        assert!(!path_suffix_matches_ignore_case(
            path,
            "subdir/model.q4_k_m.gguf"
        ));
    }

    #[test]
    fn mlx_sidecars_include_required_tokenizer_and_optional_templates() {
        let asset = HfAsset {
            repo: "mlx-community/qwen2.5-0.5b-instruct-q2".to_string(),
            revision: "main".to_string(),
            file: "model.safetensors".to_string(),
        };
        let sidecars = mlx_sidecar_assets(&asset);
        assert_eq!(sidecars.len(), 4);
        assert!(sidecars[0].0);
        assert_eq!(sidecars[0].1.file, "tokenizer.json");
        assert!(
            sidecars
                .iter()
                .any(|(_, a)| a.file == "tokenizer_config.json")
        );
        assert!(
            sidecars
                .iter()
                .any(|(_, a)| a.file == "chat_template.jinja")
        );
        assert!(sidecars.iter().any(|(_, a)| a.file == "chat_template.json"));
    }

    #[test]
    fn parse_safetensors_index_shards_extracts_unique_shards() {
        let index = serde_json::json!({
            "weight_map": {
                "layer.0.q": "model-00001-of-00002.safetensors",
                "layer.0.k": "model-00001-of-00002.safetensors",
                "layer.1.q": "model-00002-of-00002.safetensors"
            }
        });
        let shards = parse_safetensors_index_shards(&index).unwrap();
        assert_eq!(
            shards,
            vec![
                "model-00001-of-00002.safetensors".to_string(),
                "model-00002-of-00002.safetensors".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn download_hf_repo_file_matches_cache_file_case_insensitively() {
        let cache_dir = tempfile::tempdir().unwrap();
        let cached_file = cache_dir
            .path()
            .join("qwen2.5-coder-7b-instruct-q4_k_m.gguf");
        std::fs::write(&cached_file, b"gguf").unwrap();

        {
            let label =
                "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf@main"
                    .to_string();
            let _guard = DownloadHfAssetsOverrideGuard::set(
                label,
                Arc::new({
                    let cached = cached_file.clone();
                    move |_, _| Ok(vec![cached.clone()])
                }),
            );
            let resolved = download_hf_repo_file(
                "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
                Some("main"),
                "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
            )
            .await
            .unwrap();
            assert_eq!(resolved, cached_file);
        }

        {
            let label =
                "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf@main"
                    .to_string();
            let _guard = DownloadHfAssetsOverrideGuard::set(label, Arc::new(|_, _| Ok(Vec::new())));
            assert!(
                download_hf_repo_file(
                    "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
                    Some("main"),
                    "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
                )
                .await
                .is_err()
            );
        }
    }

    #[tokio::test]
    async fn download_hf_repo_file_matches_nested_cache_path_case_insensitively() {
        let cache_dir = tempfile::tempdir().unwrap();
        let cached_file = cache_dir
            .path()
            .join("nested")
            .join("Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf");
        std::fs::create_dir_all(cached_file.parent().unwrap()).unwrap();
        std::fs::write(&cached_file, b"gguf").unwrap();

        let label =
            "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/nested/qwen2.5-coder-7b-instruct-q4_k_m.gguf@main"
                .to_string();
        let _guard = DownloadHfAssetsOverrideGuard::set(
            label,
            Arc::new({
                let cached = cached_file.clone();
                move |_, _| Ok(vec![cached.clone()])
            }),
        );

        let resolved = download_hf_repo_file(
            "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
            Some("main"),
            "nested/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        )
        .await
        .unwrap();
        assert_eq!(resolved, cached_file);
    }

    #[test]
    fn download_progress_state_merges_http_events_consistently() {
        let mut state = MeshDownloadProgressState {
            filename: "model.gguf".to_string(),
            total: 0,
            downloaded: 0,
            bytes_per_sec: None,
            drawn_line: false,
            last_draw: None,
        };

        MeshDownloadProgress::apply_download_event(
            &mut state,
            &DownloadEvent::Start {
                total_files: 1,
                total_bytes: 1_000,
            },
        );
        MeshDownloadProgress::apply_download_event(
            &mut state,
            &DownloadEvent::Progress {
                files: vec![FileProgress {
                    filename: "model.gguf".to_string(),
                    bytes_completed: 250,
                    total_bytes: 1_000,
                    status: FileStatus::InProgress,
                }],
            },
        );
        MeshDownloadProgress::apply_download_event(
            &mut state,
            &DownloadEvent::Progress {
                files: vec![FileProgress {
                    filename: "model.gguf".to_string(),
                    bytes_completed: 700,
                    total_bytes: 1_000,
                    status: FileStatus::InProgress,
                }],
            },
        );

        assert_eq!(state.filename, "model.gguf");
        assert_eq!(state.downloaded, 700);
        assert_eq!(state.total, 1_000);
        assert_eq!(state.bytes_per_sec, None);
    }

    #[test]
    fn download_progress_state_keeps_xet_progress_monotonic_when_per_file_lags() {
        let mut state = MeshDownloadProgressState {
            filename: "model.gguf".to_string(),
            total: 0,
            downloaded: 0,
            bytes_per_sec: None,
            drawn_line: false,
            last_draw: None,
        };

        MeshDownloadProgress::apply_download_event(
            &mut state,
            &DownloadEvent::AggregateProgress {
                bytes_completed: 32_000_000,
                total_bytes: 17_300_000_000,
                bytes_per_sec: Some(128_000_000.0),
            },
        );
        MeshDownloadProgress::apply_download_event(
            &mut state,
            &DownloadEvent::Progress {
                files: vec![FileProgress {
                    filename: "gemma-4-31B-it-Q4_0.gguf".to_string(),
                    bytes_completed: 4_000_000,
                    total_bytes: 17_300_000_000,
                    status: FileStatus::InProgress,
                }],
            },
        );

        assert_eq!(state.filename, "gemma-4-31B-it-Q4_0.gguf");
        assert_eq!(state.downloaded, 32_000_000);
        assert_eq!(state.total, 17_300_000_000);
        assert_eq!(state.bytes_per_sec, Some(128_000_000.0));
    }

    #[test]
    fn download_progress_state_clears_speed_and_finishes_at_total() {
        let mut state = MeshDownloadProgressState {
            filename: "model.gguf".to_string(),
            total: 1_000,
            downloaded: 700,
            bytes_per_sec: Some(42_000_000.0),
            drawn_line: false,
            last_draw: None,
        };

        MeshDownloadProgress::apply_download_event(&mut state, &DownloadEvent::Complete);

        assert_eq!(state.downloaded, 1_000);
        assert_eq!(state.total, 1_000);
        assert_eq!(state.bytes_per_sec, None);
    }

    #[test]
    fn silent_download_progress_records_transfer_stats() {
        let transfer = Arc::new(Mutex::new(DownloadTransferTracker::default()));
        let progress = HfDownloadProgress {
            visible: None,
            transfer: Arc::clone(&transfer),
        };

        progress.on_progress(&ProgressEvent::Download(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: "model.gguf".to_string(),
                bytes_completed: 1_024,
                total_bytes: 2_048,
                status: FileStatus::InProgress,
            }],
        }));

        let stats = std::mem::take(&mut *transfer.lock().unwrap())
            .finish()
            .expect("silent transfer stats");
        assert_eq!(stats.bytes, 1_024);
    }

    #[test]
    fn is_split_mlx_first_shard_file_identifies_correct_patterns() {
        assert!(is_split_mlx_first_shard_file(
            "model-00001-of-00004.safetensors"
        ));
        assert!(is_split_mlx_first_shard_file(
            "model-00001-of-00048.safetensors"
        ));
        assert!(!is_split_mlx_first_shard_file(
            "model-00002-of-00004.safetensors"
        ));
        assert!(!is_split_mlx_first_shard_file("model.safetensors"));
        assert!(!is_split_mlx_first_shard_file(
            "model.safetensors.index.json"
        ));
        assert!(!is_split_mlx_first_shard_file("model-00001-of-00004.gguf"));
    }

    #[test]
    fn expand_split_mlx_first_shard_generates_all_shards() {
        let asset = HfAsset {
            repo: "org/repo".to_string(),
            revision: "main".to_string(),
            file: "model-00001-of-00003.safetensors".to_string(),
        };
        let shards = expand_split_mlx_first_shard(&asset);
        assert_eq!(shards.len(), 3);
        assert_eq!(shards[0].file, "model-00001-of-00003.safetensors");
        assert_eq!(shards[1].file, "model-00002-of-00003.safetensors");
        assert_eq!(shards[2].file, "model-00003-of-00003.safetensors");
        for shard in &shards {
            assert_eq!(shard.repo, "org/repo");
            assert_eq!(shard.revision, "main");
        }
    }

    #[test]
    fn expand_split_mlx_first_shard_returns_empty_for_non_first_shard() {
        let asset = HfAsset {
            repo: "org/repo".to_string(),
            revision: "main".to_string(),
            file: "model-00002-of-00003.safetensors".to_string(),
        };
        let shards = expand_split_mlx_first_shard(&asset);
        assert!(shards.is_empty());
    }

    #[test]
    fn gemma_bf16_first_shard_plans_full_split_download() {
        let plan = initial_download_plan_for_assets(vec![HfAsset {
            repo: "unsloth/gemma-4-31B-it-GGUF".to_string(),
            revision: "main".to_string(),
            file: "BF16/gemma-4-31B-it-BF16-00001-of-00002.gguf".to_string(),
        }])
        .unwrap();

        let files: Vec<_> = plan
            .into_iter()
            .map(|(required, asset)| (required, asset.file))
            .collect();

        assert_eq!(
            files,
            vec![
                (false, "config.json".to_string()),
                (
                    true,
                    "BF16/gemma-4-31B-it-BF16-00001-of-00002.gguf".to_string()
                ),
                (
                    true,
                    "BF16/gemma-4-31B-it-BF16-00002-of-00002.gguf".to_string()
                ),
            ]
        );
    }

    #[test]
    fn multipart_download_progress_tracks_required_parts_only() {
        let mut progress = MultipartDownloadProgress::new("repo/model", 3);

        assert_eq!(progress.snapshot(), (0, 3));
        progress.complete_optional_metadata();
        assert_eq!(progress.snapshot(), (0, 3));
        progress.complete_required_part();
        assert_eq!(progress.snapshot(), (1, 3));
        progress.complete_required_part();
        assert_eq!(progress.snapshot(), (2, 3));
        progress.complete_required_part();
        assert_eq!(progress.snapshot(), (3, 3));
        progress.complete_required_part();
        assert_eq!(progress.snapshot(), (3, 3));
    }

    #[test]
    fn multipart_progress_terminal_line_reports_part_counts() {
        let mut progress = MultipartDownloadProgress::new("repo/model", 3);
        progress.complete_required_part();
        progress.complete_required_part();

        let line = multipart_progress_terminal_line(&progress);

        assert!(line.contains("Parts"));
        assert!(line.contains("2/3"));
        assert!(!line.contains('📦'));
        assert_eq!(line.find('['), Some(21));
    }

    #[test]
    fn multipart_progress_terminal_frame_repaints_in_place() {
        let mut progress = MultipartDownloadProgress::new("repo/model", 3);
        progress.complete_required_part();

        let first = multipart_progress_terminal_frame(
            &progress,
            MultipartTerminalFrameMode::AppendFreshLine,
        );
        let next = multipart_progress_terminal_frame(
            &progress,
            MultipartTerminalFrameMode::RepaintPreviousLine,
        );

        assert!(first.starts_with("\r\x1b[2KParts"));
        assert_eq!(first.matches('\n').count(), 1);
        assert!(next.starts_with("\x1b[1A\r\x1b[2KParts"));
        assert_eq!(next.matches('\n').count(), 1);
    }

    #[test]
    fn multipart_progress_terminal_frame_repaints_after_first_asset_boundary() {
        let mut progress = MultipartDownloadProgress::new("repo/model", 3);
        progress.complete_required_part();

        let first_asset = multipart_progress_terminal_frame(
            &progress,
            MultipartTerminalFrameMode::AppendFreshLine,
        );
        let next_asset = multipart_progress_terminal_frame(
            &progress,
            MultipartTerminalFrameMode::RepaintPreviousLine,
        );

        assert!(first_asset.starts_with("\r\x1b[2KParts"));
        assert!(next_asset.starts_with("\x1b[1A\r\x1b[2KParts"));
        assert_eq!(first_asset.matches('\n').count(), 1);
        assert_eq!(next_asset.matches('\n').count(), 1);
    }

    #[test]
    fn multipart_non_tui_progress_suppresses_interleaved_asset_ensuring() {
        assert!(!should_emit_required_asset_ensuring(true, true, true));
        assert!(should_emit_required_asset_ensuring(true, true, false));
        assert!(!should_emit_required_asset_ensuring(true, false, false));
        assert!(!should_emit_required_asset_ensuring(false, true, false));
    }

    #[tokio::test]
    async fn download_hf_repo_file_returns_all_split_primary_paths() {
        let cache_dir = tempfile::tempdir().unwrap();
        let shard_one = cache_dir.path().join("model-00001-of-00003.gguf");
        let shard_two = cache_dir.path().join("model-00002-of-00003.gguf");
        let shard_three = cache_dir.path().join("model-00003-of-00003.gguf");
        std::fs::write(&shard_one, b"gguf").unwrap();
        std::fs::write(&shard_two, b"gguf").unwrap();
        std::fs::write(&shard_three, b"gguf").unwrap();

        let label = "org/repo/model-00001-of-00003.gguf@main".to_string();
        let _guard = DownloadHfAssetsOverrideGuard::set(
            label,
            Arc::new({
                let shard_one = shard_one.clone();
                let shard_two = shard_two.clone();
                let shard_three = shard_three.clone();
                move |_, _| {
                    Ok(vec![
                        shard_three.clone(),
                        shard_one.clone(),
                        shard_two.clone(),
                    ])
                }
            }),
        );

        let download = download_hf_repo_file_with_progress_label(
            "org/repo",
            Some("main"),
            "model-00001-of-00003.gguf",
            "org/repo/model-00001-of-00003.gguf@main",
            false,
        )
        .await
        .unwrap();

        assert_eq!(download.path, shard_one);
        assert_eq!(download.paths, vec![shard_one, shard_two, shard_three]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn download_hf_repo_file_retries_dangling_snapshot_symlink_once() {
        use std::os::unix::fs::symlink;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = tempfile::tempdir().unwrap();
        let snapshot_dir = cache.path().join("snapshots/commit");
        let blob_dir = cache.path().join("blobs");
        let snapshot = snapshot_dir.join("model.gguf");
        let blob = blob_dir.join("etag");
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        std::fs::create_dir_all(&blob_dir).unwrap();
        symlink("../../blobs/etag", &snapshot).unwrap();
        assert!(
            std::fs::symlink_metadata(&snapshot)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            std::fs::metadata(&snapshot).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );

        let calls = Arc::new(AtomicUsize::new(0));
        let label = format!("dangling-snapshot-retry-{}", cache.path().display());
        let _guard = DownloadHfAssetsOverrideGuard::set(
            label.clone(),
            Arc::new({
                let calls = Arc::clone(&calls);
                let snapshot = snapshot.clone();
                let blob = blob.clone();
                move |_, _| match calls.fetch_add(1, Ordering::SeqCst) {
                    0 => Ok(vec![snapshot.clone()]),
                    1 => {
                        assert_eq!(
                            std::fs::symlink_metadata(&snapshot).unwrap_err().kind(),
                            std::io::ErrorKind::NotFound
                        );
                        std::fs::write(&blob, b"gguf").unwrap();
                        symlink("../../blobs/etag", &snapshot).unwrap();
                        Ok(vec![snapshot.clone()])
                    }
                    attempt => panic!("unexpected download attempt {attempt}"),
                }
            }),
        );

        let download = download_hf_repo_file_with_progress_label(
            "org/repo",
            Some("commit"),
            "model.gguf",
            &label,
            false,
        )
        .await
        .unwrap();

        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "a dangling Ok(path) must not be trusted"
        );
        assert_eq!(download.path, snapshot);
        assert!(download.path.exists());
        assert_eq!(std::fs::read(&download.path).unwrap(), b"gguf");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn download_hf_repo_file_removes_second_dangling_snapshot_symlink() {
        use std::os::unix::fs::symlink;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = tempfile::tempdir().unwrap();
        let snapshot_dir = cache.path().join("snapshots/commit");
        let snapshot = snapshot_dir.join("model.gguf");
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        symlink("../../blobs/first-etag", &snapshot).unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let label = format!("double-dangling-snapshot-{}", cache.path().display());
        let _guard = DownloadHfAssetsOverrideGuard::set(
            label.clone(),
            Arc::new({
                let calls = Arc::clone(&calls);
                let snapshot = snapshot.clone();
                move |_, _| match calls.fetch_add(1, Ordering::SeqCst) {
                    0 => Ok(vec![snapshot.clone()]),
                    1 => {
                        assert_eq!(
                            std::fs::symlink_metadata(&snapshot).unwrap_err().kind(),
                            std::io::ErrorKind::NotFound
                        );
                        symlink("../../blobs/second-etag", &snapshot).unwrap();
                        Ok(vec![snapshot.clone()])
                    }
                    attempt => panic!("unexpected download attempt {attempt}"),
                }
            }),
        );

        let result = download_hf_repo_file_with_progress_label(
            "org/repo",
            Some("commit"),
            "model.gguf",
            &label,
            false,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            std::fs::symlink_metadata(&snapshot).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
    }

    #[tokio::test]
    async fn a_failed_download_plan_is_not_marked_as_a_download_failure() {
        let label = "catalog-download-plan-failure".to_string();
        let _guard = DownloadHfAssetsOverrideGuard::set(
            label.clone(),
            Arc::new(|_, _| Err(anyhow::anyhow!("cannot determine the download plan"))),
        );

        let error = download_hf_repo_file_with_progress_label(
            "org/repo",
            Some("main"),
            "model.gguf",
            &label,
            false,
        )
        .await
        .unwrap_err();

        assert!(
            error
                .downcast_ref::<skippy_model_hf::ModelDownloadError>()
                .is_none(),
            "{error:#}"
        );
    }

    #[test]
    fn a_failed_file_request_keeps_its_source_and_is_marked_as_a_download_failure() {
        let asset = HfAsset {
            repo: "org/repo".into(),
            revision: "main".into(),
            file: "model.gguf".into(),
        };
        let error = hf_file_download_error(anyhow::anyhow!("file request failed"), &asset);
        assert!(error.is::<skippy_model_hf::ModelDownloadError>());
        assert_eq!(error.root_cause().to_string(), "file request failed");
    }

    /// A file the cache returned that then cannot be resolved is not a failed
    /// download: it keeps its io error, so a refused permission there is
    /// reported as one.
    #[tokio::test]
    async fn a_returned_file_that_cannot_be_resolved_is_not_marked_as_a_download_failure() {
        let cache = tempfile::tempdir().unwrap();
        let missing = cache.path().join("model.gguf");
        let label = format!("unresolved-returned-file-{}", cache.path().display());
        let _guard = DownloadHfAssetsOverrideGuard::set(
            label.clone(),
            Arc::new({
                let missing = missing.clone();
                move |_, _| Ok(vec![missing.clone()])
            }),
        );

        let error = download_hf_repo_file_with_progress_label(
            "org/repo",
            Some("main"),
            "model.gguf",
            &label,
            false,
        )
        .await
        .unwrap_err();

        assert!(
            error
                .downcast_ref::<skippy_model_hf::ModelDownloadError>()
                .is_none(),
            "{error:#}"
        );
        assert!(
            error
                .chain()
                .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
                .any(|io| io.kind() == std::io::ErrorKind::NotFound),
            "{error:#}"
        );
    }

    #[tokio::test]
    async fn download_hf_repo_file_does_not_retry_missing_non_symlink_path() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = tempfile::tempdir().unwrap();
        let fixture = cache.path().join("fixture");
        let missing = fixture.join("model.gguf");
        let sentinel = fixture.join("sentinel");
        std::fs::create_dir_all(&fixture).unwrap();
        std::fs::write(&sentinel, b"keep").unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let label = format!("missing-non-symlink-{}", cache.path().display());
        let _guard = DownloadHfAssetsOverrideGuard::set(
            label.clone(),
            Arc::new({
                let calls = Arc::clone(&calls);
                let missing = missing.clone();
                move |_, _| match calls.fetch_add(1, Ordering::SeqCst) {
                    0 => Ok(vec![missing.clone()]),
                    attempt => panic!("unexpected download attempt {attempt}"),
                }
            }),
        );

        let result = download_hf_repo_file_with_progress_label(
            "org/repo",
            Some("commit"),
            "model.gguf",
            &label,
            false,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(fixture.is_dir());
        assert_eq!(std::fs::read(sentinel).unwrap(), b"keep");
        assert!(!missing.exists());
    }

    #[test]
    fn is_mlx_primary_asset_includes_first_shard() {
        assert!(is_mlx_primary_asset("model.safetensors"));
        assert!(is_mlx_primary_asset("model.safetensors.index.json"));
        assert!(is_mlx_primary_asset("model-00001-of-00048.safetensors"));
        assert!(!is_mlx_primary_asset("model-00002-of-00048.safetensors"));
        assert!(!is_mlx_primary_asset("model-00048-of-00048.safetensors"));
    }
}
