// ============================================================
// STATUS API TYPES (GET /api/status + SSE /api/events)
// ============================================================

import type { WakeableNode } from '@/features/app-shell/lib/status-types'

export type { WakeableNode }

export interface GpuInfo {
  idx?: number
  name: string
  rated_vram_gb?: number
  total_vram_gb?: number
  vram_bytes?: number
  reserved_bytes?: number
  allocatable_vram_bytes?: number
  used_vram_gb?: number
  free_vram_gb?: number
  temperature?: number
  utilization?: number
  bandwidth_gbps?: number
  mem_bandwidth_gbps?: number
}

/**
 * Itemized capacity behind a node's advertised VRAM, in bytes, as the node
 * announces it on the mesh: total = reserved + platform_reserve +
 * configured_reserve + usable. System RAM and the RAM-backed share of the
 * local budget are informational only.
 */
export interface MemoryBreakdown {
  total_bytes: number
  reserved_bytes: number
  platform_reserve_bytes?: number
  configured_reserve_bytes: number
  usable_bytes: number
  system_ram_bytes?: number
  ram_offload_bytes: number
}

export interface ServingModel {
  name: string
  node_id: string
  status: 'warm' | 'loading' | 'unloading'
  loaded_at?: string
  vram_gb?: number
}

export type ServingModelEntry = ServingModel | string

export interface ModelCapabilities {
  vision: boolean
  moe: boolean
  [capability: string]: boolean | undefined
}

/**
 * The primary inference contract a warm model's runtime advertises, as the
 * model endpoints admit against it. A plain string because a newer node can
 * advertise a class this console has never seen; callers must treat anything
 * they do not recognise as not chat-capable.
 */
export type ModelWorkloadClass = string

export interface MeshModelRaw {
  name: string
  quant_alias?: string
  display_name?: string
  status: 'warm' | 'cold'
  workload_class?: ModelWorkloadClass
  size_gb?: number
  node_count: number
  mesh_vram_gb?: number
  capabilities?: ModelCapabilities
  quantization?: string
  context_length?: number
  tokenizer?: string
  layer_count?: number
  head_count?: number
  embedding_size?: number
  family?: string
  tags?: string[]
  params_b?: number
  disk_gb?: number
  source_file?: string
  source_ref?: string
  moe?: boolean
  vision?: boolean
  license?: string
  fit_label?: string
}

export enum LatencySource {
  UNSPECIFIED = 'unspecified',
  DIRECT = 'direct',
  ESTIMATED = 'estimated',
  UNKNOWN = 'unknown'
}

export type ReleaseAttestationStatus = 'valid' | 'missing' | 'invalid'

export interface ReleaseAttestationSummary {
  status: ReleaseAttestationStatus
  signer_key_id?: string
  node_version?: string
  build_id?: string
  commit?: string
  target_triple?: string
  artifact_digest?: string
  issued_at_unix_ms?: number
  expires_at_unix_ms?: number
  supported_protocol_generation_min?: number
  supported_protocol_generation_max?: number
  error?: string
  verified: boolean
}

export interface PeerInfo {
  node_id?: string
  id?: string
  hostname?: string
  region?: string
  node_state?: 'client' | 'standby' | 'loading' | 'serving'
  state?: 'client' | 'standby' | 'loading' | 'serving' | string
  role?: string
  serving_models?: string[]
  hosted_models?: string[]
  hosted_models_known?: boolean
  models?: string[]
  available_models?: string[]
  requested_models?: string[]
  my_vram_gb?: number
  vram_gb?: number
  memory?: MemoryBreakdown
  latency_ms?: number
  latency_source?: LatencySource
  latency_age_ms?: number
  latency_observer_id?: string
  rtt_ms?: number
  load_pct?: number
  version?: string
  share_pct?: number
  tok_per_sec?: number
  hardware_label?: string
  owner?: string | { status?: string; verified?: boolean; name?: string; display_name?: string }
  release_attestation?: ReleaseAttestationSummary
  gpus?: GpuInfo[]
  first_joined_mesh_ts?: number
}

export type MeshPublicationState = 'private' | 'public' | 'publish_failed'

export interface RuntimeStageInfo {
  stage_id: string
  model_id: string
  node_id?: string
  layer_start: number
  layer_end: number
  state: string
}

/// One axis a serving strategy either filled in or deferred on.
export interface ServingStrategyAxis {
  axis: string
  value?: string
  because: string
}

/// What `--strategy` resolved to. `declined` matters as much as `applied`: an
/// operator who set a flag by hand should be able to see that it won.
export interface ServingStrategyInfo {
  strategy: string
  applied: ServingStrategyAxis[]
  declined: ServingStrategyAxis[]
}

export interface RuntimeInfo {
  backend?: string
  models?: { name: string; status: string; port?: number }[]
  stages?: RuntimeStageInfo[]
  serving_strategy?: ServingStrategyInfo
}

export interface LoggingStatus {
  metadata_available: boolean
  metadata_state?: 'ready' | 'disabled' | 'storage_unavailable' | 'schema_incompatible'
  schema_version?: number
  supported_schema_version?: number
  capture_mode: 'metadata_only' | 'redacted_artifacts' | 'unavailable'
  artifact_capture_available: boolean
  artifact_capture_ready: boolean
  artifact_capture_degradation?: string
}

export interface StatusPayload {
  node_id: string
  mesh_name?: string | null
  node_state: 'client' | 'standby' | 'loading' | 'serving'
  is_client?: boolean
  model_name: string
  llama_ready?: boolean
  runtime?: RuntimeInfo
  peers: PeerInfo[]
  models: string[]
  available_models?: string[]
  requested_models?: string[]
  wanted_model_refs?: string[]
  hosted_models?: string[]
  my_vram_gb: number
  my_is_soc?: boolean
  my_memory?: MemoryBreakdown
  api_port?: number
  api_listen_all?: boolean
  gpus: GpuInfo[]
  serving_models: ServingModelEntry[]
  hostname?: string
  my_hostname?: string
  region?: string
  version?: string
  token?: string
  uptime_s?: number
  load_pct?: number
  tok_per_sec?: number
  inflight_requests?: number
  mesh_id?: string
  owner?: PeerInfo['owner']
  release_attestation?: ReleaseAttestationSummary
  nostr_discovery?: boolean
  publication_state?: MeshPublicationState
  first_joined_mesh_ts?: number
  wakeable_nodes?: WakeableNode[]
  logging?: LoggingStatus
}

// ============================================================
// RUNTIME API TYPES (GET /api/runtime/llama + SSE /api/runtime/events)
// ============================================================

export type LlamaRuntimeEndpointStatus = 'ready' | 'error' | 'unavailable' | string

export interface LlamaRuntimeMetricSample {
  name: string
  labels?: Record<string, string>
  value: number
}

export interface LlamaRuntimeSlotItem {
  index: number
  id?: number
  id_task?: number
  n_ctx?: number
  is_processing: boolean
}

export interface LlamaRuntimeMetricsPayload {
  status: LlamaRuntimeEndpointStatus
  last_attempt_unix_ms?: number
  last_success_unix_ms?: number
  error?: string
  raw_text?: string
  samples?: LlamaRuntimeMetricSample[]
}

export interface LlamaRuntimeSlotsPayload {
  status: LlamaRuntimeEndpointStatus
  last_attempt_unix_ms?: number
  last_success_unix_ms?: number
  error?: string
  slots?: {
    index?: number
    id?: number
    id_task?: number
    n_ctx?: number
    speculative?: boolean
    is_processing?: boolean
  }[]
}

export interface LlamaRuntimeItemsPayload {
  metrics: LlamaRuntimeMetricSample[]
  slots: LlamaRuntimeSlotItem[]
  slots_total: number
  slots_busy: number
}

export interface LlamaRuntimePayload {
  metrics: LlamaRuntimeMetricsPayload
  slots: LlamaRuntimeSlotsPayload
  items?: LlamaRuntimeItemsPayload
}

// ============================================================
// MODELS API TYPES (GET /api/models)
// ============================================================

export interface ModelsResponse {
  mesh_models: MeshModelRaw[]
}

// ============================================================
// CHAT STREAMING TYPES (POST /api/responses → SSE stream)
// ============================================================

export interface ResponsesInputTextBlock {
  type: 'input_text'
  text: string
}

export interface ResponsesInputImageBlock {
  type: 'input_image'
  image_url: string
}

export interface ResponsesInputAudioBlock {
  type: 'input_audio'
  audio_url: string
}

export interface ResponsesInputFileBlock {
  type: 'input_file'
  file_data?: string
  file_url?: string
  mime_type?: string
  filename?: string
}

export type ResponsesInputContentBlock =
  ResponsesInputTextBlock | ResponsesInputImageBlock | ResponsesInputAudioBlock | ResponsesInputFileBlock

export interface ResponsesInputMessage {
  role: 'system' | 'user' | 'assistant'
  content: ResponsesInputContentBlock[] | string
}

export interface ResponsesRequest {
  model: string
  client_id: string
  request_id: string
  input: ResponsesInputMessage[]
  stream: boolean
  stream_options?: { include_usage: boolean }
}

export interface ChatSSEDeltaEvent {
  type: 'response.output_text.delta'
  delta: string
  response_id?: string
  output_index?: number
  content_index?: number
}

export interface ChatSSEReasoningDeltaEvent {
  type: 'response.reasoning.delta' | 'response.reasoning_text.delta'
  delta: string
  response_id?: string
  output_index?: number
  content_index?: number
}

export interface ChatUsage {
  input_tokens: number
  output_tokens: number
  total_tokens?: number
}

export interface ChatTimings {
  decode_time_ms?: number
  ttft_ms?: number
  total_time_ms?: number
}

export interface ChatSSECompletedEvent {
  // `response.incomplete` ends an answer that was cut, e.g. by the output limit
  type: 'response.completed' | 'response.incomplete'
  response: {
    id?: string
    model?: string
    usage: ChatUsage
    timings?: ChatTimings
    served_by?: string
    incomplete_details?: { reason?: string } | null
  }
}

export type ChatSSEEvent = ChatSSEDeltaEvent | ChatSSEReasoningDeltaEvent | ChatSSECompletedEvent

// ============================================================
// ATTACHMENT / OBJECTS API TYPES (POST /api/objects)
// ============================================================

export interface AttachmentUploadRequest {
  request_id: string
  mime_type: string
  file_name: string
  bytes_base64: string
}

export interface AttachmentUploadResponse {
  token: string
}
