pub(super) mod decode_speed;
pub(super) mod device_budget;
use decode_speed::LocalStageResources;
use device_budget::StageDevices;

use super::split_planning::{
    RuntimeSliceStagePlan, split_participant_exclusion_labels, split_participant_labels,
};
#[cfg(test)]
use super::split_planning::{SplitCapacityModel, split_stage_plan_labels, validate_split_capacity};
use crate::inference::{election, skippy};
use crate::mesh::{self, NodeRole};
use crate::models;
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use skippy_coordinator::topology::PairwiseRtt;
use std::collections::BTreeMap;
use std::path::Path;

pub(super) const SPLIT_DEFAULT_MIN_PARTICIPANTS: usize = 2;

/// Try to extract GGUF architecture metadata from a layer package's shared
/// metadata file.  Layer packages store a `shared/metadata.gguf` that carries
/// the model's KV pairs (context_length, head counts, etc.) without any tensor
/// data.  This gives the context planner the information it needs for accurate
/// KV cache budget calculations on split models.
pub(super) fn scan_layer_package_metadata(
    package: &skippy::SkippyPackageIdentity,
) -> Option<models::gguf::GgufCompactMeta> {
    // Runtime-slice packages point straight at a cached GGUF. Resolve it
    // before attempting the layer-package-only shared metadata lookup.
    if package.source_model_path.is_file() {
        return models::gguf::scan_gguf_compact_meta(&package.source_model_path);
    }

    // The source_model_path in a layer package identity points to the original
    // GGUF.  But for HF layer packages the source model is not downloaded
    // locally.  Instead, look for the shared metadata file in the package dir.
    //
    // The package_ref looks like "hf://meshllm/Qwen3-layers@rev" which resolves
    // to a local cache directory.  Try to find shared/metadata.gguf there.
    if let Ok(local_ref) =
        skippy::resolve_hf_package_to_local(&package.package_ref, 0, 0, false, false)
    {
        let metadata_path = std::path::Path::new(&local_ref).join("shared/metadata.gguf");
        if metadata_path.is_file() {
            return models::gguf::scan_gguf_compact_meta(&metadata_path);
        }
    }
    None
}

pub(super) async fn local_gguf_metadata(
    path: &Path,
    package: Option<&skippy::SkippyPackageIdentity>,
) -> Option<models::gguf::GgufCompactMeta> {
    let path = path.to_path_buf();
    let package = package.cloned();
    tokio::task::spawn_blocking(move || match package.as_ref() {
        Some(package) => scan_layer_package_metadata(package),
        None => models::gguf::scan_gguf_compact_meta(&path),
    })
    .await
    .ok()
    .flatten()
}

pub(super) struct RuntimeModelSizing {
    pub(super) model_bytes: u64,
    pub(super) compact_meta: Option<models::gguf::GgufCompactMeta>,
    pub(super) is_onnx: bool,
}

impl RuntimeModelSizing {
    pub(super) fn with_clef_context(mut self, context: Option<u32>) -> Result<Self> {
        if let Some(meta) = self
            .compact_meta
            .as_ref()
            .filter(|meta| super::local_clef::is_clef(Some(meta)))
        {
            self.model_bytes =
                super::local_clef::clef_resident_bytes(self.model_bytes, meta, context)?;
        }
        Ok(self)
    }
}

pub(super) fn runtime_model_sizing(model_path: &Path) -> Result<RuntimeModelSizing> {
    if let Some(model_bytes) = super::local_synthetic::model_bytes(model_path) {
        return Ok(RuntimeModelSizing {
            model_bytes,
            compact_meta: None,
            is_onnx: false,
        });
    }
    if let Some(model_bytes) = super::local_onnx::bundle_bytes(model_path)? {
        return Ok(RuntimeModelSizing {
            model_bytes,
            compact_meta: None,
            is_onnx: true,
        });
    }
    if model_path.join("model-package.json").is_file() {
        let package = skippy::identity_from_package_v2(model_path)?;
        let compact_meta = scan_layer_package_metadata(&package);
        return Ok(runtime_model_sizing_from_metadata(
            package.source_model_bytes,
            compact_meta,
        ));
    }
    let package_ref = model_path.to_string_lossy().to_string();
    if skippy::is_layer_package_ref(&package_ref) {
        let package = skippy::identity_from_layer_package(&package_ref)?;
        let compact_meta = scan_layer_package_metadata(&package);
        return Ok(runtime_model_sizing_from_metadata(
            package.source_model_bytes,
            compact_meta,
        ));
    }
    let weight_bytes = election::total_model_bytes(model_path);
    let compact_meta = models::gguf::scan_gguf_compact_meta(model_path);
    Ok(runtime_model_sizing_from_metadata(
        weight_bytes,
        compact_meta,
    ))
}

fn runtime_model_sizing_from_metadata(
    weight_bytes: u64,
    compact_meta: Option<models::gguf::GgufCompactMeta>,
) -> RuntimeModelSizing {
    // A Laya model holds a worst-case read reserve on top of its weights; the
    // capacity ledger reserves from this, so charge it here.
    let model_bytes = match compact_meta.as_ref() {
        Some(meta) if super::local_laya::is_laya(Some(meta)) => {
            super::local_laya::laya_resident_bytes(weight_bytes, meta)
        }
        _ => weight_bytes,
    };
    RuntimeModelSizing {
        model_bytes,
        compact_meta,
        is_onnx: false,
    }
}

pub(super) async fn split_runtime_compact_meta(
    package: &skippy::SkippyPackageIdentity,
) -> Result<models::gguf::GgufCompactMeta> {
    let package = package.clone();
    let meta = tokio::task::spawn_blocking(move || scan_layer_package_metadata(&package))
        .await
        .ok()
        .flatten()
        .context("split topology planning requires GGUF metadata")?;
    anyhow::ensure!(
        !super::local_clef::is_clef(Some(&meta)),
        "Clef requires a complete local GGUF file"
    );
    Ok(meta)
}

/// The aggregate solver folds NextN state into the final trunk block.
/// Keep the original vectors for device-specific placement.
#[cfg(test)]
pub(super) fn split_recurrent_bytes_by_layer(
    meta: &models::gguf::GgufCompactMeta,
    layer_count: u32,
) -> Result<Vec<u64>> {
    anyhow::ensure!(
        meta.executable_layer_count() == Some(layer_count),
        "GGUF executable layer count does not match split package ({layer_count})"
    );
    split_block_costs(
        meta.recurrent_bytes_per_configured_lane_by_layer(),
        layer_count,
    )
}

pub(super) fn split_block_costs(mut bytes: Vec<u64>, layer_count: u32) -> Result<Vec<u64>> {
    let last = (layer_count as usize)
        .checked_sub(1)
        .context("empty split package")?;
    anyhow::ensure!(last < bytes.len(), "missing split block costs");
    bytes[last] = bytes[last..]
        .iter()
        .try_fold(0u64, |total, &cost| total.checked_add(cost))
        .context("split final layer memory size overflow")?;
    bytes.truncate(layer_count as usize);
    Ok(bytes)
}

#[cfg(test)]
pub(super) fn split_kv_costs(
    package: &skippy::SkippyPackageIdentity,
    compact_meta: &models::gguf::GgufCompactMeta,
    cache_type_k_override: Option<&str>,
    cache_type_v_override: Option<&str>,
) -> Result<(u64, Vec<u64>)> {
    let blocks = split_kv_blocks(
        package,
        compact_meta,
        cache_type_k_override,
        cache_type_v_override,
    )?;
    split_kv_totals(blocks, package.layer_count)
}

pub(super) fn split_kv_totals(blocks: Vec<u64>, layer_count: u32) -> Result<(u64, Vec<u64>)> {
    if blocks.is_empty() {
        return Ok((0, Vec::new()));
    }
    let costs = split_block_costs(blocks, layer_count)?;
    let total = costs
        .iter()
        .try_fold(0u64, |sum, &n| sum.checked_add(n))
        .context("split KV size overflow")?;
    Ok((total, costs))
}

pub(super) fn split_kv_blocks(
    package: &skippy::SkippyPackageIdentity,
    compact_meta: &models::gguf::GgufCompactMeta,
    cache_type_k_override: Option<&str>,
    cache_type_v_override: Option<&str>,
) -> Result<Vec<u64>> {
    anyhow::ensure!(
        compact_meta.executable_layer_count() == Some(package.layer_count),
        "GGUF executable layer count does not match split package"
    );
    let kv_cache_quant = split_effective_kv_cache_quant(
        package,
        compact_meta,
        cache_type_k_override,
        cache_type_v_override,
    );
    if let Some(bytes) = kv_cache_quant.kv_cache_bytes_per_token_by_layer(compact_meta) {
        return Ok(bytes);
    }
    if compact_meta.has_only_recurrent_layers_without_kv_cache() {
        return Ok(Vec::new());
    }
    anyhow::bail!("split topology planning requires KV cache byte metadata")
}

/// Resolve the K/V cache types that split stages will actually load with.
///
/// Planning uses the same package-backed default as stage loading so it
/// budgets the allocation that will actually be created.
pub(super) fn split_effective_kv_cache_quant(
    package: &skippy::SkippyPackageIdentity,
    compact_meta: &models::gguf::GgufCompactMeta,
    cache_type_k_override: Option<&str>,
    cache_type_v_override: Option<&str>,
) -> models::gguf::GgufKvCacheQuant {
    let package_policy =
        skippy::KvCachePolicy::from_publisher_defaults(package.publisher_defaults.as_ref())
            .guarded_for_model(Some(compact_meta));
    let effective_k = cache_type_k_override.unwrap_or(package_policy.cache_type_k());
    let effective_v = cache_type_v_override.unwrap_or(package_policy.cache_type_v());

    models::gguf::GgufKvCacheQuant::from_llama_args(effective_k, effective_v).unwrap_or_else(|| {
        split_kv_cache_quant(
            &package_policy,
            cache_type_k_override,
            cache_type_v_override,
        )
    })
}
pub(super) async fn resolve_split_runtime_package(
    model_path: &Path,
    model_ref: &str,
    local_source_required: bool,
) -> Result<skippy::SkippyPackageIdentity> {
    let model_path = model_path.to_path_buf();
    let model_ref = model_ref.to_string();
    tokio::task::spawn_blocking(move || {
        let package_ref = model_path.to_string_lossy().into_owned();
        if skippy::is_package_v2_ref(&package_ref) {
            let identity = skippy::identity_from_package_v2(&model_path)?;
            return if local_source_required {
                skippy::into_content_addressed_identity(identity)
            } else {
                Ok(identity)
            };
        }
        if skippy::is_layer_package_ref(&package_ref) {
            let identity = skippy::identity_from_layer_package(&package_ref)?;
            return if local_source_required {
                skippy::into_content_addressed_identity(identity)
            } else {
                Ok(identity)
            };
        }
        anyhow::ensure!(
            model_path.is_file(),
            "generation-11 split source must be a package-v2 directory or direct GGUF file: {}",
            model_path.display()
        );
        if local_source_required {
            skippy::synthetic_content_addressed_gguf_package(&model_ref, &model_path)
        } else {
            skippy::synthetic_direct_gguf_package(&model_ref, &model_path)
        }
    })
    .await
    .context("join identify split source task")?
}

pub(super) fn split_kv_cache_quant(
    split_kv_policy: &skippy::KvCachePolicy,
    cache_type_k_override: Option<&str>,
    cache_type_v_override: Option<&str>,
) -> models::gguf::GgufKvCacheQuant {
    let policy_quant = models::gguf::GgufKvCacheQuant::from_llama_args(
        split_kv_policy.cache_type_k(),
        split_kv_policy.cache_type_v(),
    )
    .unwrap_or(models::gguf::GgufKvCacheQuant::F16);

    match (cache_type_k_override, cache_type_v_override) {
        (None, None) => policy_quant,
        (k_override, v_override) => models::gguf::GgufKvCacheQuant::from_llama_args(
            k_override.unwrap_or(split_kv_policy.cache_type_k()),
            v_override.unwrap_or(split_kv_policy.cache_type_v()),
        )
        .unwrap_or(policy_quant),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitParticipantSnapshot {
    pub(super) participants: Vec<SplitParticipant>,
    pub(super) excluded: Vec<SplitParticipantExclusion>,
    /// Measured round trips between node pairs: this node's own, plus what
    /// each peer gossips about its peers. Orders split stages along the
    /// cheapest ring when it covers every planned node.
    pub(super) pairwise_rtt: PairwiseRtt,
}

/// Every node-pair round trip this node knows: its own measurements to its
/// peers, and each peer's gossiped measurements to the nodes it talks to.
pub(super) fn split_pairwise_rtt(
    local_id: iroh::EndpointId,
    peers: &[mesh_llm_membership::peer_state::PeerInfo],
) -> PairwiseRtt {
    pairwise_rtt_from(
        &local_id.to_string(),
        peers.iter().map(|peer| {
            (
                peer.id.to_string(),
                peer.stage_path_rtt_ms(),
                &peer.peer_rtt_ms,
            )
        }),
    )
}

/// `peers` yields each peer's id, this node's RTT to it, and the RTTs it gossips.
pub(super) fn pairwise_rtt_from<'a>(
    local: &str,
    peers: impl IntoIterator<
        Item = (
            String,
            Option<u32>,
            &'a std::collections::BTreeMap<String, u32>,
        ),
    >,
) -> PairwiseRtt {
    let mut rtt = PairwiseRtt::new();
    for (id, local_ms, gossiped) in peers {
        if let Some(ms) = local_ms.filter(|ms| *ms > 0) {
            rtt.insert(local, &id, ms);
        }
        for (other, ms) in gossiped {
            // A reverse report cannot turn a relayed or unmeasured path
            // back into a direct hop. Still take the worse of two probes.
            if *ms > 0 && *other != id && (other != local || local_ms.is_some_and(|ms| ms > 0)) {
                rtt.insert(&id, other, *ms);
            }
        }
    }
    rtt
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitParticipantExclusion {
    pub(super) node_id: iroh::EndpointId,
    pub(super) reason: SplitParticipantExclusionReason,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SplitParticipantExclusionReason {
    /// The operator's local peer block covers this peer (or a plugin's block
    /// the operator has not lifted). Split stages receive the user's content,
    /// so a blocked peer is never a candidate.
    Blocked,
    RequiresChannel,
    Client,
    MissingVram,
    MissingModelInterest,
    StageProtocolGeneration,
    StageControlUnreachable,
    ArtifactTransferUnavailable,
    StageInventoryEmpty,
    PackageManifestMismatch,
    UnverifiedLocalSource,
    MissingModelSource,
    /// The peer advertises `runtime.peer_model_downloads = false` and does not
    /// have the package on local disk, so it would refuse a stage load.
    PeerModelDownloadsRefused,
}

impl SplitParticipantExclusionReason {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Blocked => "blocked",
            Self::RequiresChannel => "requires_channel",
            Self::Client => "client",
            Self::MissingVram => "missing_vram",
            Self::MissingModelInterest => "missing_model_interest",
            Self::StageProtocolGeneration => "stage_protocol_generation",
            Self::StageControlUnreachable => "stage_control_unreachable",
            Self::ArtifactTransferUnavailable => "artifact_transfer_unavailable",
            Self::StageInventoryEmpty => "stage_inventory_empty",
            Self::PackageManifestMismatch => "package_manifest_mismatch",
            Self::UnverifiedLocalSource => "unverified_local_source",
            Self::MissingModelSource => "missing_model_source",
            Self::PeerModelDownloadsRefused => "peer_model_downloads_refused",
        }
    }

    pub(super) const fn recommendation(self) -> &'static str {
        match self {
            Self::RequiresChannel => "A required plugin channel is unavailable locally",
            Self::Blocked => {
                "Unblock this peer, or remove the plugin block, to let it join split serving."
            }
            Self::Client => "Run this peer in serve mode if it should contribute compute.",
            Self::MissingVram => {
                "This peer offers no memory. Without a GPU, start it with --max-vram <GB>. With one, check that its backend is detected."
            }
            Self::MissingModelInterest => {
                "Start the peer with the same --model value or explicit split model interest."
            }
            Self::StageProtocolGeneration => {
                "Upgrade this peer so it advertises current stage protocol support."
            }
            Self::StageControlUnreachable => {
                "Check stage-control connectivity and peer runtime logs before retrying split serving."
            }
            Self::ArtifactTransferUnavailable => {
                "Enable artifact transfer, use an HF-resolvable package, or choose a peer with the package already cached."
            }
            Self::StageInventoryEmpty => {
                "Wait for stage inventory refresh or load the requested package on this peer."
            }
            Self::PackageManifestMismatch => {
                "Refresh stale layer packages so this peer advertises the requested package manifest."
            }
            Self::UnverifiedLocalSource => {
                "Pre-copy the identical GGUF to this peer, configure the same logical model, and restart it so the content is indexed."
            }
            Self::MissingModelSource => {
                "Start the peer with a resolvable package source or wait for stage inventory to prove the package is available."
            }
            Self::PeerModelDownloadsRefused => {
                "This peer refuses peer model downloads. Download the model on it first, or turn runtime.peer_model_downloads back on."
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitParticipantBlockerSummary {
    reason: &'static str,
    count: usize,
    short_node_ids: Vec<String>,
    recommendation: &'static str,
}

type SplitParticipantSignature = Vec<(String, u64, u64, u64, Option<u32>, bool, u32)>;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitParticipant {
    pub(super) node_id: iroh::EndpointId,
    /// Coordinator election must be independent of the current model's
    /// pins and main GPU, which may reduce the usable stage budget.
    pub(super) advertised_vram_bytes: u64,
    pub(super) vram_bytes: u64,
    pub(super) devices: StageDevices,
    first_joined_mesh_ts: Option<u64>,
    pub(super) cached_slice_bytes: u64,
    pub(super) missing_artifact_bytes: u64,
    pub(super) rtt_ms: Option<u32>,
    pub(super) artifact_transfer_supported: bool,
    /// Whether this peer honours `StageLoad.last_stage_decode_batch`. A peer
    /// predating the field ignores it and serves unbatched, which looks like
    /// nothing but lower throughput, so placement warns rather than leaving it
    /// to be inferred.
    pub(super) decode_batch_policy_supported: bool,
    availability_score: u32,
    /// Estimated weight bytes per second during decode. Missing or stale
    /// bandwidth leaves this unknown until a running stage can be observed.
    pub(super) decode_bytes_per_second: Option<u64>,
}

impl SplitParticipant {
    pub(super) fn new(
        node_id: iroh::EndpointId,
        vram_bytes: u64,
        first_joined_mesh_ts: Option<u64>,
    ) -> Self {
        Self {
            node_id,
            advertised_vram_bytes: vram_bytes,
            vram_bytes,
            devices: StageDevices::default(),
            first_joined_mesh_ts,
            cached_slice_bytes: 0,
            missing_artifact_bytes: 0,
            rtt_ms: None,
            artifact_transfer_supported: false,
            decode_batch_policy_supported: false,
            availability_score: 0,
            decode_bytes_per_second: None,
        }
    }

    pub(super) fn with_stage_capacity(mut self, capacity: u64) -> Self {
        self.vram_bytes = capacity.min(self.advertised_vram_bytes);
        self
    }

    fn with_devices(mut self, devices: StageDevices) -> Self {
        self.vram_bytes = devices.capacity(self.vram_bytes);
        self.devices = devices;
        self
    }

    pub(super) fn with_decode_speed(mut self, decode_bytes_per_second: Option<u64>) -> Self {
        self.decode_bytes_per_second = decode_bytes_per_second;
        self
    }

    pub(super) fn local_package(
        node_id: iroh::EndpointId,
        vram_bytes: u64,
        first_joined_mesh_ts: Option<u64>,
        package: &skippy::SkippyPackageIdentity,
    ) -> Self {
        let mut participant = Self::new(node_id, vram_bytes, first_joined_mesh_ts);
        participant.cached_slice_bytes = package.source_model_bytes;
        participant.artifact_transfer_supported = true;
        // Ourselves: this build honours the field by construction.
        participant.decode_batch_policy_supported = true;
        participant.availability_score = package.layer_count;
        participant
    }

    pub(super) fn with_package_signals(
        mut self,
        signal: SplitParticipantPackageSignal,
        rtt_ms: Option<u32>,
        artifact_transfer_supported: bool,
    ) -> Self {
        self.cached_slice_bytes = signal.cached_slice_bytes;
        self.missing_artifact_bytes = signal.missing_artifact_bytes;
        self.availability_score = signal.availability_score;
        self.rtt_ms = rtt_ms;
        self.artifact_transfer_supported = artifact_transfer_supported;
        self
    }

    /// Its own builder rather than another positional argument on
    /// `with_package_signals`, which has a dozen call sites that have nothing
    /// to say about this capability. Mirrors `with_decode_speed`.
    pub(super) fn with_decode_batch_policy(mut self, supported: bool) -> Self {
        self.decode_batch_policy_supported = supported;
        self
    }

    #[cfg(test)]
    pub(super) fn to_topology_participant(&self) -> skippy::StageTopologyParticipant {
        skippy::StageTopologyParticipant {
            node_id: self.node_id,
            vram_bytes: self.vram_bytes,
            cached_slice_bytes: self.cached_slice_bytes,
            missing_artifact_bytes: self.missing_artifact_bytes,
            rtt_ms: self.rtt_ms,
            artifact_transfer_supported: self.artifact_transfer_supported,
            availability_score: self.availability_score,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SplitParticipantPackageSignal {
    pub(super) cached_slice_bytes: u64,
    pub(super) missing_artifact_bytes: u64,
    pub(super) availability_score: u32,
}

impl SplitParticipantPackageSignal {
    pub(super) fn can_stage_with(
        self,
        package: &skippy::SkippyPackageIdentity,
        artifact_transfer_supported: bool,
    ) -> bool {
        self.missing_artifact_bytes == 0
            || (!skippy::is_content_addressed_gguf_ref(&package.package_ref)
                && artifact_transfer_supported)
            || package_ref_has_independent_load_source(&package.package_ref)
    }
}

pub(super) fn package_ref_has_independent_load_source(package_ref: &str) -> bool {
    // HF layer packages can be resolved by the selected worker during load;
    // peer artifact transfer is only an optional cache warm path.
    skippy_runtime::package::is_hf_package_ref(package_ref)
}

pub(super) fn ensure_split_participant_timeout_has_quorum(
    model_ref: &str,
    best: &[SplitParticipant],
    best_excluded: &[SplitParticipantExclusion],
) -> Result<()> {
    if best.len() >= SPLIT_DEFAULT_MIN_PARTICIPANTS {
        return Ok(());
    }
    anyhow::bail!(
        "split runtime needs at least two participating nodes for {model_ref}; found {} eligible [{}]; excluded [{}]; blockers [{}]; next_step: {}",
        best.len(),
        split_participant_labels(best).join(", "),
        split_participant_exclusion_labels(best_excluded).join(", "),
        split_participant_blocker_labels(best_excluded).join("; "),
        split_participant_next_step(best_excluded)
    )
}

pub(super) fn split_participant_blocker_labels(
    excluded: &[SplitParticipantExclusion],
) -> Vec<String> {
    split_participant_blockers(excluded)
        .into_iter()
        .map(|blocker| {
            format!(
                "{}={} nodes=[{}]",
                blocker.reason,
                blocker.count,
                blocker.short_node_ids.join(", ")
            )
        })
        .collect()
}

pub(super) fn split_participant_next_step(excluded: &[SplitParticipantExclusion]) -> &'static str {
    split_participant_blockers(excluded)
        .first()
        .map(|blocker| blocker.recommendation)
        .unwrap_or("Start at least one more worker/host with the same --model value and --split.")
}

pub(super) fn split_participant_blockers(
    excluded: &[SplitParticipantExclusion],
) -> Vec<SplitParticipantBlockerSummary> {
    let mut blockers = split_participant_exclusion_reason_order()
        .into_iter()
        .filter_map(|reason| split_participant_blocker(excluded, reason))
        .collect::<Vec<_>>();
    blockers.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| blocker_reason_rank(left.reason).cmp(&blocker_reason_rank(right.reason)))
    });
    blockers
}

fn split_participant_blocker(
    excluded: &[SplitParticipantExclusion],
    reason: SplitParticipantExclusionReason,
) -> Option<SplitParticipantBlockerSummary> {
    let matching = excluded
        .iter()
        .filter(|item| item.reason == reason)
        .collect::<Vec<_>>();
    if matching.is_empty() {
        return None;
    }
    Some(SplitParticipantBlockerSummary {
        reason: reason.as_str(),
        count: matching.len(),
        short_node_ids: matching
            .into_iter()
            .map(|item| item.node_id.fmt_short().to_string())
            .collect(),
        recommendation: reason.recommendation(),
    })
}

pub(super) const fn split_participant_exclusion_reason_order()
-> [SplitParticipantExclusionReason; 13] {
    [
        SplitParticipantExclusionReason::Blocked,
        SplitParticipantExclusionReason::RequiresChannel,
        SplitParticipantExclusionReason::StageControlUnreachable,
        SplitParticipantExclusionReason::PackageManifestMismatch,
        SplitParticipantExclusionReason::UnverifiedLocalSource,
        SplitParticipantExclusionReason::PeerModelDownloadsRefused,
        SplitParticipantExclusionReason::ArtifactTransferUnavailable,
        SplitParticipantExclusionReason::StageInventoryEmpty,
        SplitParticipantExclusionReason::MissingModelSource,
        SplitParticipantExclusionReason::StageProtocolGeneration,
        SplitParticipantExclusionReason::MissingVram,
        SplitParticipantExclusionReason::MissingModelInterest,
        SplitParticipantExclusionReason::Client,
    ]
}

pub(super) fn blocker_reason_rank(reason: &str) -> usize {
    split_participant_exclusion_reason_order()
        .iter()
        .position(|candidate| candidate.as_str() == reason)
        .unwrap_or(usize::MAX)
}

pub(super) async fn collect_split_participant_membership(
    node: &mesh::Node,
    model_name: &str,
    model_ref: &str,
    local_source_required: bool,
) -> SplitParticipantSnapshot {
    let mut participants = vec![SplitParticipant::new(
        node.id(),
        node.vram_bytes(),
        Some(node.first_joined_mesh_ts().await.unwrap_or(0)),
    )];
    let mut excluded = Vec::new();
    let blocked_now_ms = crate::network::peer_blocks::now_ms();
    let peers = node.peers().await;
    let pairwise_rtt = split_pairwise_rtt(node.id(), &peers);
    for peer in peers {
        if node.peer_blocks.is_blocked(&peer.id, blocked_now_ms) {
            excluded.push(SplitParticipantExclusion {
                node_id: peer.id,
                reason: SplitParticipantExclusionReason::Blocked,
            });
            continue;
        }
        if node.model_channels_unavailable(&peer, model_name).await
            || node.model_channels_unavailable(&peer, model_ref).await
        {
            excluded.push(SplitParticipantExclusion {
                node_id: peer.id,
                reason: SplitParticipantExclusionReason::RequiresChannel,
            });
            continue;
        }
        if let Some(reason) = split_peer_preflight_exclusion_reason(
            &peer,
            model_name,
            model_ref,
            local_source_required,
        ) {
            excluded.push(SplitParticipantExclusion {
                node_id: peer.id,
                reason,
            });
            continue;
        }
        participants.push(SplitParticipant::new(
            peer.id,
            peer.vram_bytes,
            peer.first_joined_mesh_ts,
        ));
    }
    sort_split_participants(&mut participants);
    excluded.sort_by_key(|exclusion| exclusion.node_id.to_string());
    excluded.dedup_by_key(|exclusion| exclusion.node_id);
    SplitParticipantSnapshot {
        participants,
        excluded,
        pairwise_rtt,
    }
}

pub(super) async fn collect_split_participants(
    node: &mesh::Node,
    model_name: &str,
    model_ref: &str,
    runtime_profile: &str,
    package: &skippy::SkippyPackageIdentity,
    local: LocalStageResources,
    local_source_required: bool,
) -> SplitParticipantSnapshot {
    let local_bandwidth = node
        .current_gpu_benchmark()
        .await
        .map(|r| r.mem_bandwidth_gbps);
    let mut participants = vec![
        SplitParticipant::local_package(
            node.id(),
            node.vram_bytes(),
            Some(node.first_joined_mesh_ts().await.unwrap_or(0)),
            package,
        )
        .with_stage_capacity(local.capacity(node.vram_bytes()))
        .with_devices(local.local_devices(node))
        .with_decode_speed(local.local_rate(local_bandwidth.as_deref())),
    ];
    let mut excluded = Vec::new();
    let blocked_now_ms = crate::network::peer_blocks::now_ms();
    let peers = node.peers().await;
    let pairwise_rtt = split_pairwise_rtt(node.id(), &peers);
    for peer in peers {
        if node.peer_blocks.is_blocked(&peer.id, blocked_now_ms) {
            excluded.push(SplitParticipantExclusion {
                node_id: peer.id,
                reason: SplitParticipantExclusionReason::Blocked,
            });
            continue;
        }
        if node.model_channels_unavailable(&peer, model_name).await
            || node.model_channels_unavailable(&peer, model_ref).await
        {
            excluded.push(SplitParticipantExclusion {
                node_id: peer.id,
                reason: SplitParticipantExclusionReason::RequiresChannel,
            });
            continue;
        }
        if let Some(reason) = split_peer_preflight_exclusion_reason(
            &peer,
            model_name,
            model_ref,
            local_source_required,
        ) {
            excluded.push(SplitParticipantExclusion {
                node_id: peer.id,
                reason,
            });
            continue;
        }

        let worker = local.for_worker(&peer);
        let Some(budget) = worker.worker_capacity(&peer) else {
            excluded.push(SplitParticipantExclusion {
                node_id: peer.id,
                reason: SplitParticipantExclusionReason::MissingVram,
            });
            continue;
        };
        // A peer that refuses downloads also skips the artifact prefetch.
        let artifact_transfer_allowed = !peer.refuses_peer_model_downloads
            && node.artifact_transfer_allowed_for_peer(&peer).await;
        let package_signal = split_peer_package_signal(
            node,
            peer.id,
            model_ref,
            runtime_profile,
            package,
            artifact_transfer_allowed,
            local_source_required,
        )
        .await;
        match split_peer_download_refusal(peer.refuses_peer_model_downloads, package_signal) {
            Ok(package_signal) => {
                participants.push(
                    SplitParticipant::new(peer.id, peer.vram_bytes, peer.first_joined_mesh_ts)
                        .with_stage_capacity(budget)
                        .with_devices(worker.worker_devices(&peer))
                        .with_package_signals(
                            package_signal,
                            peer.stage_path_rtt_ms(),
                            artifact_transfer_allowed,
                        )
                        .with_decode_batch_policy(peer.decode_batch_policy_supported)
                        .with_decode_speed(worker.worker_rate(
                            mesh::current_gpu_bandwidth(&peer),
                            peer.gpu_vram.as_deref(),
                            peer.memory.map(|memory| memory.total_bytes),
                            peer.last_seen.elapsed(),
                        )),
                );
            }
            Err(reason) => {
                excluded.push(SplitParticipantExclusion {
                    node_id: peer.id,
                    reason,
                });
            }
        }
    }
    sort_split_participants(&mut participants);
    excluded.sort_by_key(|exclusion| exclusion.node_id.to_string());
    excluded.dedup_by_key(|exclusion| exclusion.node_id);
    SplitParticipantSnapshot {
        participants,
        excluded,
        pairwise_rtt,
    }
}

fn sort_split_participants(participants: &mut Vec<SplitParticipant>) {
    participants.sort_by_key(|participant| participant.node_id.to_string());
    participants.dedup_by_key(|participant| participant.node_id);
}

pub(super) fn split_peer_preflight_exclusion_reason(
    peer: &mesh::PeerInfo,
    model_name: &str,
    model_ref: &str,
    local_source_required: bool,
) -> Option<SplitParticipantExclusionReason> {
    if let Some(reason) = split_peer_stage_host_exclusion_reason(peer) {
        return Some(reason);
    }
    if !split_peer_wants_model(peer, model_name, model_ref) {
        return Some(SplitParticipantExclusionReason::MissingModelInterest);
    }
    if !peer.stage_protocol_generation_supported {
        return Some(SplitParticipantExclusionReason::StageProtocolGeneration);
    }
    if local_source_required && !peer.local_gguf_content_id_supported {
        return Some(SplitParticipantExclusionReason::UnverifiedLocalSource);
    }
    None
}

pub(super) fn split_peer_stage_host_exclusion_reason(
    peer: &mesh::PeerInfo,
) -> Option<SplitParticipantExclusionReason> {
    if !split_peer_can_run_stage_runtime(peer) {
        return Some(SplitParticipantExclusionReason::Client);
    }
    if peer.vram_bytes == 0 {
        return Some(SplitParticipantExclusionReason::MissingVram);
    }
    None
}

pub(super) fn split_peer_can_run_stage_runtime(peer: &mesh::PeerInfo) -> bool {
    matches!(peer.role, NodeRole::Worker | NodeRole::Host { .. })
}

pub(super) fn split_peer_wants_model(
    peer: &mesh::PeerInfo,
    model_name: &str,
    model_ref: &str,
) -> bool {
    peer.requested_models
        .iter()
        .any(|model| model == model_name)
        || crate::mesh::routes_model(peer, model_ref)
        || peer.serving_models.iter().any(|model| model == model_name)
        || peer
            .available_models
            .iter()
            .any(|model| model == model_name)
        || peer
            .explicit_model_interests
            .iter()
            .any(|model| model == model_ref)
}

pub(super) async fn split_peer_package_signal(
    node: &mesh::Node,
    peer_id: iroh::EndpointId,
    model_ref: &str,
    runtime_profile: &str,
    package: &skippy::SkippyPackageIdentity,
    artifact_transfer_supported: bool,
    local_source_required: bool,
) -> std::result::Result<SplitParticipantPackageSignal, SplitParticipantExclusionReason> {
    let request = skippy::StageInventoryRequest {
        model_id: model_ref.to_string(),
        runtime_profile: Some(runtime_profile.to_string()),
        package_ref: package.package_ref.clone(),
        manifest_sha256: package.manifest_sha256.clone(),
        expected_source_model_sha256: Some(package.source_model_sha256.clone()),
        local_source_required,
    };
    let Ok(response) = node
        .send_stage_control_to_member(peer_id, skippy::StageControlRequest::Inventory(request))
        .await
    else {
        return Err(SplitParticipantExclusionReason::StageControlUnreachable);
    };
    let skippy::StageControlResponse::Inventory(inventory) = response else {
        return Err(SplitParticipantExclusionReason::StageControlUnreachable);
    };
    split_inventory_package_signal_result(
        &inventory,
        model_ref,
        package,
        artifact_transfer_supported,
        local_source_required,
    )
}

pub(super) fn split_inventory_package_signal_result(
    inventory: &skippy::StageLayerInventory,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    artifact_transfer_supported: bool,
    local_source_required: bool,
) -> std::result::Result<SplitParticipantPackageSignal, SplitParticipantExclusionReason> {
    if split_inventory_identity_mismatch(inventory, model_ref, package) {
        return Err(SplitParticipantExclusionReason::PackageManifestMismatch);
    }
    if local_source_required
        && (inventory.content_addressed_local_source != Some(true)
            || inventory.source_model_sha256.as_deref()
                != Some(package.source_model_sha256.as_str()))
    {
        return Err(SplitParticipantExclusionReason::UnverifiedLocalSource);
    }
    if split_inventory_has_no_stage_surface(inventory) {
        return Err(SplitParticipantExclusionReason::StageInventoryEmpty);
    }
    let signal = split_inventory_package_signal(inventory, package);
    if signal.can_stage_with(package, artifact_transfer_supported) {
        return Ok(signal);
    }
    if signal.missing_artifact_bytes > 0 && !artifact_transfer_supported {
        return Err(SplitParticipantExclusionReason::ArtifactTransferUnavailable);
    }
    Err(SplitParticipantExclusionReason::MissingModelSource)
}

/// A peer that advertises `refuses_peer_model_downloads` only runs a stage
/// from files already on its disk. Exclude it when its inventory shows it
/// would have to fetch, so the coordinator never sends it a doomed load.
pub(super) fn split_peer_download_refusal(
    refuses_peer_model_downloads: bool,
    package_signal: std::result::Result<
        SplitParticipantPackageSignal,
        SplitParticipantExclusionReason,
    >,
) -> std::result::Result<SplitParticipantPackageSignal, SplitParticipantExclusionReason> {
    if !refuses_peer_model_downloads {
        return package_signal;
    }
    match package_signal {
        Ok(signal) if signal.missing_artifact_bytes > 0 => {
            Err(SplitParticipantExclusionReason::PeerModelDownloadsRefused)
        }
        // A refusing peer reports nothing for a package it has not cached.
        Err(
            SplitParticipantExclusionReason::StageInventoryEmpty
            | SplitParticipantExclusionReason::ArtifactTransferUnavailable
            | SplitParticipantExclusionReason::MissingModelSource,
        ) => Err(SplitParticipantExclusionReason::PeerModelDownloadsRefused),
        other => other,
    }
}

pub(super) fn split_inventory_identity_mismatch(
    inventory: &skippy::StageLayerInventory,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
) -> bool {
    inventory.model_id != model_ref
        || inventory.package_ref != package.package_ref
        || inventory.manifest_sha256 != package.manifest_sha256
}

pub(super) fn split_inventory_has_no_stage_surface(
    inventory: &skippy::StageLayerInventory,
) -> bool {
    inventory.layer_count == 0
        && inventory.ready_ranges.is_empty()
        && inventory.available_ranges.is_empty()
        && inventory.missing_ranges.is_empty()
        && inventory.source_model_path.is_none()
        && inventory.source_model_bytes.is_none()
        && matches!(
            inventory.source_model_kind,
            skippy::SourceModelKind::Unknown
        )
}

pub(super) fn split_inventory_package_signal(
    inventory: &skippy::StageLayerInventory,
    package: &skippy::SkippyPackageIdentity,
) -> SplitParticipantPackageSignal {
    let cached_slice_bytes = split_inventory_range_bytes(
        inventory
            .available_ranges
            .iter()
            .chain(inventory.ready_ranges.iter()),
        package,
    );
    let explicit_missing_bytes =
        split_inventory_range_bytes(inventory.missing_ranges.iter(), package);
    let missing_artifact_bytes = if explicit_missing_bytes > 0 {
        explicit_missing_bytes
    } else if cached_slice_bytes >= package.source_model_bytes {
        0
    } else if inventory.layer_count == 0 && cached_slice_bytes == 0 {
        package.source_model_bytes
    } else {
        package
            .source_model_bytes
            .saturating_sub(cached_slice_bytes)
    };
    SplitParticipantPackageSignal {
        cached_slice_bytes,
        missing_artifact_bytes,
        availability_score: split_inventory_covered_layers(
            inventory
                .available_ranges
                .iter()
                .chain(inventory.ready_ranges.iter()),
            package.layer_count,
        ),
    }
}

fn split_inventory_range_bytes<'a>(
    ranges: impl Iterator<Item = &'a skippy::LayerRange>,
    package: &skippy::SkippyPackageIdentity,
) -> u64 {
    if package.layer_count == 0 || package.source_model_bytes == 0 {
        return 0;
    }
    let covered_layers = u128::from(split_inventory_covered_layers(ranges, package.layer_count));
    let layer_count = u128::from(package.layer_count);
    let bytes = u128::from(package.source_model_bytes).saturating_mul(covered_layers) / layer_count;
    bytes.min(u128::from(package.source_model_bytes)) as u64
}

fn split_inventory_covered_layers<'a>(
    ranges: impl Iterator<Item = &'a skippy::LayerRange>,
    layer_count: u32,
) -> u32 {
    let mut ranges = ranges
        .filter_map(|range| {
            let start = range.layer_start.min(layer_count);
            let end = range.layer_end.min(layer_count);
            (start < end).then_some((start, end))
        })
        .collect::<Vec<_>>();
    ranges.sort_unstable();
    let mut covered = 0u32;
    let mut current: Option<(u32, u32)> = None;
    for (start, end) in ranges {
        match current {
            Some((current_start, current_end)) if start <= current_end => {
                current = Some((current_start, current_end.max(end)));
            }
            Some((current_start, current_end)) => {
                covered = covered.saturating_add(current_end.saturating_sub(current_start));
                current = Some((start, end));
            }
            None => current = Some((start, end)),
        }
    }
    if let Some((start, end)) = current {
        covered = covered.saturating_add(end.saturating_sub(start));
    }
    covered
}

pub(super) fn split_participant_signature(
    participants: &[SplitParticipant],
) -> SplitParticipantSignature {
    participants
        .iter()
        .map(|participant| {
            (
                participant.node_id.to_string(),
                participant.vram_bytes,
                participant.cached_slice_bytes,
                participant.missing_artifact_bytes,
                participant.rtt_ms,
                participant.artifact_transfer_supported,
                participant.availability_score,
            )
        })
        .collect()
}

pub(super) fn split_participant_set_hash(participants: &[SplitParticipant]) -> String {
    let mut hasher = Sha256::new();
    for participant in split_participant_signature(participants) {
        hasher.update(participant.0.as_bytes());
        hasher.update(participant.1.to_le_bytes());
        hasher.update(participant.2.to_le_bytes());
        hasher.update(participant.3.to_le_bytes());
        hasher.update(participant.4.unwrap_or_default().to_le_bytes());
        hasher.update([u8::from(participant.5)]);
        hasher.update(participant.6.to_le_bytes());
    }
    hex::encode(hasher.finalize())
}

pub(super) fn split_topology_hash(
    stages: &[RuntimeSliceStagePlan],
    admissions: &BTreeMap<String, skippy_protocol::StageAdmissionDescriptor>,
    activation_codec: skippy_protocol::StageActivationCodec,
    activation_codec_policy: skippy_protocol::StageActivationCodecPolicy,
) -> String {
    let mut hasher = Sha256::new();
    hash_field(&mut hasher, b"skippy-topology:v2");
    hash_field(
        &mut hasher,
        activation_codec_policy
            .identity(activation_codec)
            .as_bytes(),
    );
    for stage in stages {
        hash_field(&mut hasher, stage.stage_id.as_bytes());
        hasher.update(stage.stage_index.to_le_bytes());
        hash_field(&mut hasher, stage.node_id.to_string().as_bytes());
        hasher.update(stage.layer_start.to_le_bytes());
        hasher.update(stage.layer_end.to_le_bytes());
        hasher.update(stage.parameter_bytes.to_le_bytes());
        if let Some(admission) = admissions.get(&stage.stage_id) {
            hasher.update([1]);
            hasher.update(admission.version.to_le_bytes());
            hash_field(&mut hasher, admission.package_id.as_bytes());
            hash_field(&mut hasher, admission.plan_id.as_bytes());
            hasher.update(admission.layer_start.to_le_bytes());
            hasher.update(admission.layer_end.to_le_bytes());
            hasher.update((admission.resident_tensor_ids.len() as u64).to_le_bytes());
            for tensor_id in &admission.resident_tensor_ids {
                hash_field(&mut hasher, tensor_id.as_bytes());
            }
            hasher.update((admission.sidecars.len() as u64).to_le_bytes());
            for sidecar in &admission.sidecars {
                hasher.update([match sidecar.kind {
                    skippy_protocol::StageAdmissionSidecarKind::Mmproj => 1,
                }]);
                hash_field(&mut hasher, sidecar.artifact_id.as_bytes());
                match &sidecar.name {
                    Some(name) => {
                        hasher.update([1]);
                        hash_field(&mut hasher, name.as_bytes());
                    }
                    None => hasher.update([0]),
                }
            }
            hasher.update((admission.profiles.len() as u64).to_le_bytes());
            for profile in &admission.profiles {
                for value in [
                    &profile.profile_id,
                    &profile.graph_identity,
                    &profile.profile_identity,
                    &profile.slice_identity,
                    &profile.source_snapshot_identity,
                    &profile.graph_configuration_id,
                    &profile.backend_id,
                ] {
                    hash_field(&mut hasher, value.as_bytes());
                }
            }
        } else {
            hasher.update([0]);
        }
    }
    hex::encode(hasher.finalize())
}

fn hash_field(hasher: &mut Sha256, value: &[u8]) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value);
}

pub(super) fn split_node_labels(nodes: &[iroh::EndpointId]) -> Vec<String> {
    nodes
        .iter()
        .map(|node| node.fmt_short().to_string())
        .collect()
}

#[cfg(test)]
pub(super) fn plan_runtime_slice_topology(
    topology_id: &str,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
) -> Result<Vec<RuntimeSliceStagePlan>> {
    plan_runtime_slice_topology_with_exclusions(topology_id, model_ref, package, participants, &[])
}

#[cfg(test)]
pub(super) fn plan_runtime_slice_topology_with_exclusions(
    topology_id: &str,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    excluded: &[SplitParticipantExclusion],
) -> Result<Vec<RuntimeSliceStagePlan>> {
    tracing::info!(
        topology_id,
        model_ref,
        participants = ?split_participant_labels(participants),
        layer_count = package.layer_count,
        "planning split runtime topology"
    );
    let topology_participants = collect_topology_participants(participants);
    let plan = skippy::plan_package_identity_topology(
        topology_id,
        model_ref,
        package,
        &topology_participants,
    )?;
    log_topology_plan_diagnostics(topology_id, model_ref, &plan.diagnostics);
    let mut stages = plan
        .stages
        .into_iter()
        .map(|stage| RuntimeSliceStagePlan {
            stage_id: stage.stage_id,
            stage_index: stage.stage_index,
            node_id: stage.node_id,
            layer_start: stage.layer_start,
            layer_end: stage.layer_end,
            parameter_bytes: stage.parameter_bytes,
        })
        .collect::<Vec<_>>();
    stages.sort_by_key(|stage| stage.stage_index);
    // The package-identity planner has no context model of its own, so this
    // test-only path validates stages against the weight-only backstop.
    validate_split_capacity(
        model_ref,
        package,
        participants,
        &stages,
        excluded,
        &SplitCapacityModel::weights_only(),
    )?;
    tracing::info!(
        topology_id,
        model_ref,
        stages = ?split_stage_plan_labels(&stages),
        "planned split runtime topology"
    );
    Ok(stages)
}

#[cfg(test)]
pub(super) fn collect_topology_participants(
    participants: &[SplitParticipant],
) -> Vec<skippy::StageTopologyParticipant> {
    participants
        .iter()
        .map(SplitParticipant::to_topology_participant)
        .collect()
}

#[cfg(test)]
pub(super) fn log_topology_plan_diagnostics(
    topology_id: &str,
    model_ref: &str,
    diagnostics: &[String],
) {
    if !diagnostics.is_empty() {
        tracing::debug!(
            topology_id,
            model_ref,
            diagnostics = ?diagnostics,
            "package-aware split topology planner emitted diagnostics"
        );
    }
}
