import type { ReactNode } from 'react'
import type { LatencySource } from '@/lib/api/types'
import type { MemoryBreakdownGB } from '@/lib/vram'
import type { ChatMessage } from '@/features/chat/lib/chat-types'
import type { WakeableNode } from '@/features/app-shell/lib/status-types'

export type { WakeableNode }

export type ResolvedTheme = 'light' | 'dark'
export type Theme = 'auto' | ResolvedTheme
export type Accent = 'blue' | 'cyan' | 'violet' | 'green' | 'amber' | 'pink'
export type Density = 'compact' | 'normal' | 'sparse'
export type PanelStyle = 'solid' | 'soft'
export type AppTab = 'network' | 'reserves' | 'logs' | 'chat' | 'configuration'

export type StatusBadgeTone = 'good' | 'warn' | 'bad' | 'muted' | 'accent'
export type StatusMetric = {
  id: string
  icon?: ReactNode
  label: string
  value: string | number
  unit?: string
  meta?: string
  sparkline?: number[]
  badge?: { label: string; tone?: StatusBadgeTone }
  variant?: 'metric' | 'identity'
  mono?: boolean
}
export type LinkItem = { label: string; href: string }
export type HeroAction = LinkItem & { tone?: 'primary' | 'secondary' | 'link' }
export type Peer = {
  id: string
  hostname: string
  region: string
  status: 'online' | 'degraded' | 'offline'
  hostedModels: string[]
  sharePct: number
  latencyMs: number | null
  loadPct: number
  shortId?: string
  role?: 'you' | 'host' | 'peer' | 'client' | 'worker'
  nodeState?: 'client' | 'standby' | 'loading' | 'serving'
  version?: string
  vramGB?: number
  /** Itemized view of `vramGB` when the node advertised one. */
  memory?: MemoryBreakdownGB
  toksPerSec?: number
  hardwareLabel?: string
  ownership?: string
  owner?: string
  latencySource?: LatencySource | null
  latencyAgeMs?: number | null
  latencyObserverId?: string | null
  firstJoinedMeshTs?: number
}
export type PeerSummary = { total: number; online: number; capacity: string }

export type PeerHostedModel = {
  name: string
  paramsB?: number
  sizeGB?: number
}

export type PeerDTO = Omit<Peer, 'hostedModels'> & {
  hostedModels: PeerHostedModel[]
}
export type ModelFamilyColorKey =
  'family-0' | 'family-1' | 'family-2' | 'family-3' | 'family-4' | 'family-5' | 'family-6' | 'family-7'
export type ModelCapabilities = Partial<Record<string, boolean>>
export type ModelSummary = {
  name: string
  quantAlias?: string
  displayName?: string
  family: string
  familyColor?: ModelFamilyColorKey
  size: string
  context: string
  status: 'ready' | 'warming' | 'offline' | 'warm'
  /** See `MeshModelRaw['workload_class']`. Undefined means unadvertised, not unclassified. */
  workloadClass?: string
  tags: string[]
  nodeCount?: number
  fullId?: string
  paramsB?: number
  paramsLabel?: string
  quant?: string
  sizeGB?: number
  meshVramGB?: number
  diskGB?: number
  ctxMaxK?: number
  ctxPerGB?: number
  moe?: boolean
  vision?: boolean
  capabilities?: ModelCapabilities
  license?: string
  activitySummary?: string
  fitLabel?: string
}
export type MeshNodeRenderKind = 'client' | 'worker' | 'active' | 'serving' | 'self'
export type MeshNodeState = 'serving' | 'loading' | 'standby' | 'client'
export type MeshNode = {
  id: string
  peerId?: string
  label: string
  x: number
  y: number
  status: 'online' | 'degraded' | 'offline'
  role?: 'self' | 'peer'
  subLabel?: string
  renderKind?: MeshNodeRenderKind
  meshState?: MeshNodeState
  host?: boolean
  client?: boolean
  servingModels?: string[]
  latencyMs?: number | null
  hostname?: string
  vramGB?: number
  firstJoinedMeshTs?: number
}
export type ModelSelectStatus = { label: string; tone?: StatusBadgeTone }
export type ModelSelectOption = { value: string; label: string; meta?: string; status?: ModelSelectStatus }
export type MessageRole = 'user' | 'assistant'
export type Conversation = {
  id: string
  title: string
  subtitle?: string
  updatedAt: string
  createdAt?: number
  messages?: ChatMessage[]
  active?: boolean
}
export type TransparencyNode = {
  id: string
  label: string
  region?: string
  status?: 'online' | 'degraded' | 'offline'
  isLocal?: boolean
}
export type TomlValidationWarning = { kind: 'ok' | 'warn' | 'info'; text: string }
/**
 * `endpoint`: this browser can reach an OpenAI-compatible endpoint, so the header shows API access.
 * `connect-public-mesh`: a remote Console on a public mesh, which does not serve `/v1`. The header
 * invites visitors to run their own node and use its loopback endpoint instead.
 * `none`: any other remote Console without a reachable endpoint. The header shows no API access.
 */
export type TopNavApiAccess = 'endpoint' | 'connect-public-mesh' | 'none'

export type TopNavJoinCommand = {
  label: string
  value: string
  prefix?: string
  hint?: string
  noWrapValue?: boolean
  copyValue?: string
  disabled?: boolean
}
export type Decision = { id: string; ok: boolean; label: string; detail?: string }
export type TraceSegment = { id: string; label: string; ms: number; tone?: 'neutral' | 'good' | 'warn' | 'bad' }
export type InboundTransparencyMessage = {
  kind: 'assistant'
  id: string
  text: string
  at: string
  servedBy: string
  route: string[]
  model: string
  receipt: string
  metrics: { rttMs: number; ttftMs: number; throughput: string; tokens: number }
  decisions: Decision[]
  trace: TraceSegment[]
}
export type OutboundTransparencyMessage = {
  kind: 'user'
  id: string
  text: string
  at: string
  requestId: string
  dispatch: { picked: string; candidates: number; bytes: number; tokens: number; model: string }
  security: Decision[]
  route: string[]
}
export type TransparencyMessage = InboundTransparencyMessage | OutboundTransparencyMessage
/** A document attached to a message; `value` is its content in base64, or empty when this browser no longer has it. */
export type ThreadDocument = { value: string; mimeType: string; fileName?: string }
export type ThreadMessage = {
  id: string
  messageRole: MessageRole
  timestamp: string
  model?: string
  body: string
  route?: string
  routeNode?: string
  tokens?: string
  tokPerSec?: string
  ttft?: string
  /** Why the server ended the answer early, e.g. `max_output_tokens`. */
  incompleteReason?: string
  documents?: ThreadDocument[]
  /** The per-request client nonce the serving frontend echoed
   *  (`x-capsule-client-nonce`); absent when the response carried none. */
  clientNonce?: string
  inspectMessage?: TransparencyMessage
  inspectLabel?: string
}
export type DashboardConnectData = {
  installHref: string
  apiStatus: string
  runCommand: string | null
  description: string
}
export type ShellHarnessData = {
  productName: string
  brand: { primary: string; accent: string }
  footerLinks: LinkItem[]
  footerTrailingLink: LinkItem
  topNavApiAccessLinks: LinkItem[]
  topNavJoinCommands: TopNavJoinCommand[]
  topNavJoinLinks: LinkItem[]
}
export type DashboardHarnessData = {
  hero: { title: string; description: string; actions: HeroAction[] }
  statusMetrics: StatusMetric[]
  peers: Peer[]
  peerSummary: PeerSummary
  models: ModelSummary[]
  meshNodeSeeds: MeshNode[]
  meshId: string
  connect: DashboardConnectData
  wakeableNodes?: WakeableNode[]
}
export type ConversationGroup = { title: string; conversationIds: string[] }
export type ChatHarnessData = {
  title: string
  conversations: Conversation[]
  conversationGroups: ConversationGroup[]
  transparencyNodes: TransparencyNode[]
  threads: Record<string, ThreadMessage[]>
  models: ModelSummary[]
  modelLabel: string
}
export type ConfigGpu = {
  idx: number
  name: string
  totalGB: number
  systemTotalGB?: number
  reservedGB?: number
  allocatableGB?: number
}
export type Placement = 'separate' | 'pooled'
export type ConfigNode = {
  id: string
  hostname: string
  region: string
  status: 'online' | 'degraded' | 'offline'
  cpu: string
  ramGB: number
  gpus: ConfigGpu[]
  placement: Placement
  memoryTopology?: 'discrete' | 'unified'
}
export type ConfigModel = {
  id: string
  name: string
  family: string
  familyColor?: ModelFamilyColorKey
  paramsB: number
  paramsLabel?: string
  quant: string
  sizeGB: number
  diskGB: number
  ctxMaxK: number
  ctxPerGB?: number
  layers?: number
  heads?: number
  embed?: number
  tokenizer?: string
  moe: boolean
  vision: boolean
  tags: string[]
}
export type ConfigAssignModelConfig = {
  slots?: number
  batchProfile?: 'auto' | 'balanced' | 'throughput' | 'saver'
  splitMode?: 'auto' | 'layer' | 'row'
  tensorSplit?: string
  mmproj?: string
  draftModelPath?: string
  flashAttention?: 'auto' | 'enabled' | 'disabled'
  cacheTypeK?: string
  cacheTypeV?: string
}
export type ConfigAssign = {
  id: string
  modelId: string
  nodeId: string
  containerIdx: number
  ctx: number
  config?: ConfigAssignModelConfig
}
export type ConfigurationDefaultsCategoryId =
  | 'meshllm'
  | 'network'
  | 'attestation'
  | 'audit'
  | 'telemetry'
  | 'runtime-policy'
  | 'runtime'
  | 'memory'
  | 'speculative-decoding'
  | 'advanced'
  | 'request-defaults'
  | 'skippy-transport'
  | 'multimodal'
  | 'advanced-server'
  | (string & {})
export type ConfigurationTomlSectionId =
  | 'gpu'
  | 'runtime'
  | 'owner_control'
  | 'mesh_requirements'
  | 'telemetry'
  | 'telemetry.metrics'
  | 'logging'
  | 'defaults'
  | 'defaults.model_fit'
  | 'defaults.hardware'
  | 'defaults.throughput'
  | 'defaults.skippy'
  | 'defaults.speculative'
  | 'defaults.request_defaults'
  | 'defaults.multimodal'
  | 'defaults.advanced.server'
export type ConfigurationDefaultsCategory = {
  id: ConfigurationDefaultsCategoryId
  label: string
  summary: string
  help: string
  tomlSection?: string
  order?: number
}
export type ConfigurationDefaultsChoice = { value: string; label: string; description?: string }
export type ConfigurationDisplayUnit = { value: string; label: string; multiplier: number }
export type ConfigurationControlTextFormat =
  'plain' | 'path' | 'url' | 'socket_addr' | 'semver' | 'ed25519_key' | 'csv_positive_ints'
export type ConfigurationControlOptionsSource =
  | 'static'
  | 'runtime_gpus'
  | 'runtime_native_backends'
  | 'runtime_local_models'
  | 'runtime_installed_plugins'
  | 'runtime_mesh_peers'
export type ConfigurationControlAvailabilitySource = 'static' | 'runtime' | 'dependency' | 'conflict'
export type ConfigurationDisabledWritePolicy = 'preserve_existing' | 'omit_when_disabled' | 'reject_when_disabled'
export type ConfigurationControlConditionOperator =
  'equals' | 'not_equals' | 'in' | 'not_in' | 'present' | 'absent' | 'truthy' | 'falsy' | 'range'
export type ConfigurationControlConditionValue =
  | { kind: 'bool'; value: boolean }
  | { kind: 'integer'; value: number }
  | { kind: 'float'; value: number }
  | { kind: 'string'; value: string }
export type ConfigurationControlPath = {
  segments: readonly unknown[]
}
export type ConfigurationNumericControl = {
  min?: number
  max?: number
  step?: number
  soft_min?: number
  soft_max?: number
  unit?: string
}
export type ConfigurationControlAvailability = {
  enabled: boolean
  reason?: string
  note?: string
  source: ConfigurationControlAvailabilitySource
}
export type ConfigurationControlCondition = {
  path: ConfigurationControlPath
  operator: ConfigurationControlConditionOperator
  values?: readonly ConfigurationControlConditionValue[]
}
export type ConfigurationConditionalDisable = {
  condition: ConfigurationControlCondition
  reason: string
  note?: string
  write_policy: ConfigurationDisabledWritePolicy
}
export type ConfigurationConflictRule = {
  group: string
  condition: ConfigurationControlCondition
  reason: string
  preferred_path?: ConfigurationControlPath
}
export type ConfigurationSettingControlBehavior = {
  numeric?: ConfigurationNumericControl
  text_format?: ConfigurationControlTextFormat
  options_source?: ConfigurationControlOptionsSource
  availability?: ConfigurationControlAvailability
  enable_when?: readonly ConfigurationControlCondition[]
  disable_when?: readonly ConfigurationConditionalDisable[]
  conflicts?: readonly ConfigurationConflictRule[]
  write_policy?: ConfigurationDisabledWritePolicy
}
export type ConfigurationSettingValidationConstraint =
  | { readonly kind: 'non_empty' }
  | { readonly kind: 'positive' }
  | { readonly kind: 'range'; readonly min?: string; readonly max?: string }
  | { readonly kind: 'requires'; readonly path: unknown }
  | { readonly kind: 'allowed_values'; readonly values: readonly string[] }
  | { readonly kind: 'allowed_pattern'; readonly pattern: string }
export type ConfigurationRuntimeControlOption = {
  value: ConfigurationControlConditionValue
  label?: string
  note?: string
  disabled: boolean
  reason?: string
  source: ConfigurationControlOptionsSource
}
export type ConfigurationRuntimeControlStateEntry = {
  enabled: boolean
  reason?: string
  note?: string
  source: ConfigurationControlAvailabilitySource
  write_policy: ConfigurationDisabledWritePolicy
  options?: readonly ConfigurationRuntimeControlOption[]
}
export type ConfigurationSettingObjectProperty = {
  readonly label: string
  readonly name: string
  readonly required: boolean
  readonly value_schema: ConfigurationSettingValueSchema
}
export type ConfigurationSettingObjectSchema = {
  readonly kind: 'object'
  readonly properties?: readonly ConfigurationSettingObjectProperty[]
}
export type ConfigurationSettingValueSchema =
  | { kind: 'boolean' }
  | { kind: 'integer' }
  | { kind: 'float' }
  | { kind: 'string' }
  | { kind: 'path' }
  | { kind: 'url' }
  | { kind: 'socket_addr' }
  | { kind: 'enum'; values: readonly string[] }
  | { kind: 'one_of'; variants: readonly ConfigurationSettingValueSchema[] }
  | { kind: 'array'; items: ConfigurationSettingValueSchema }
  | ConfigurationSettingObjectSchema
export type ConfigurationDefaultsControl =
  | {
      kind: 'choice'
      name: string
      options: readonly ConfigurationDefaultsChoice[]
      value: string
      presentation?: 'segmented' | 'select' | 'toggle'
    }
  | { kind: 'text'; name: string; value: string; placeholder?: string }
  | { kind: 'range'; name: string; value: string; min: number; max: number; step: number; unit?: string }
  | { kind: 'metric'; value: string; unit?: string }
export type ConfigurationDefaultsSettingIcon =
  | 'brain'
  | 'cpu'
  | 'layers'
  | 'memory'
  | 'binary'
  | 'folder'
  | 'gauge'
  | 'shield'
  | 'cog'
  | 'filter'
  | 'zap'
  | 'image'
  | 'server'
export type ConfigurationDefaultsSetting = {
  id: string
  categoryId: ConfigurationDefaultsCategoryId
  canonicalPath?: string
  tomlSection?: string
  tomlKey?: string
  // The plugin whose `[[plugin]]` entry holds the setting. Names may contain dots, so paths can't supply it.
  pluginName?: string
  rendererId?: string
  controlHint?: string
  displayUnits?: readonly ConfigurationDisplayUnit[]
  categoryOrder?: number
  settingOrder?: number
  icon: ConfigurationDefaultsSettingIcon
  label: string
  description: string
  inheritedLabel: string
  valueSchema?: ConfigurationSettingValueSchema
  control: ConfigurationDefaultsControl
  baselineValue?: string
  // Default declared by the setting's owner, shown while the key is not in the config. It is never written for
  // the operator, and control conditions do not count it as a configured value.
  declaredDefault?: string
  // Value of the key in the loaded config; undefined when the key is absent.
  storedValue?: string
  // A stored value is written back even when it equals the baseline (plugin-owned settings: dropping the key
  // can make a required setting missing, or move the setting to whatever the plugin's fallback becomes).
  keepsStoredValue?: boolean
  visibility?: 'standard' | 'advanced'
  mutability?: 'runtime' | 'restart-required'
  applyMode?: 'static_on_load' | 'dynamic_validation_only' | 'dynamic_apply'
  restartScope?: 'none' | 'model_reload' | 'process_restart' | 'mesh_restart'
  controlBehavior?: ConfigurationSettingControlBehavior
  validationConstraints?: readonly ConfigurationSettingValidationConstraint[]
  controlState?: ConfigurationRuntimeControlStateEntry
  dependsOn?: { settingId: string; condition: (value: string) => boolean }
}
export type ConfigurationDefaultsPreviewItem = { label: string; value: string; meta?: string }
export type ConfigurationDefaultsValues = Record<string, string>
export type ConfigurationDefaultsHarnessData = {
  categories: readonly ConfigurationDefaultsCategory[]
  settings: readonly ConfigurationDefaultsSetting[]
  preview: readonly ConfigurationDefaultsPreviewItem[]
}
export type ConfigurationIntegrationsHarnessData = ConfigurationDefaultsHarnessData
export type ConfigurationSettingsHarnessData = ConfigurationDefaultsHarnessData
export type ConfigurationModelPlacementPaths = {
  model: string
  ctxSize: string
  device: string
  gpuLayers: string
  cacheTypeK?: string
  cacheTypeV?: string
  flashAttention?: string
  mmproj?: string
}
export type ConfigurationModelPlacementOptions = {
  cacheTypeK?: string[]
  cacheTypeV?: string[]
}
export type RuntimeStatus = {
  daemon_state: 'stopping' | 'degraded' | 'ready_serving' | 'ready_proxying' | 'ready_idle' | 'starting'
  capabilities: {
    worker_capable: boolean
    local_serving: boolean
    proxying: boolean
    plugin_ingress: boolean
    accepting_local: boolean
    accepting_remote: boolean
  }
  lifecycle_instances: Array<{ instance_id: string; model_ref: string; lifecycle_state: string }>
  intent_summary: { durable_count: number; session_count: number; recent_errors: number }
  runtime_events?: {
    node_state?: string
    native_runtime_status?: string
    diagnostics_degraded: boolean
    fatal: boolean
    fatal_reason_code?: string
    active_warning_count: number
  }
}

export type ConfigurationHarnessData = {
  title: string
  description: string
  nodes: ConfigNode[]
  assigns: ConfigAssign[]
  catalog: ConfigModel[]
  preferredAssignId?: string
  defaults: ConfigurationDefaultsHarnessData
  configFilePath?: string
  validationWarnings?: TomlValidationWarning[]
  launchSummaryConfig?: { httpBind?: string; mmap?: string }
  meshllm?: ConfigurationSettingsHarnessData
  audit?: ConfigurationSettingsHarnessData
  runtimeSettings?: ConfigurationSettingsHarnessData
  modelSettings?: ConfigurationSettingsHarnessData
  network?: ConfigurationSettingsHarnessData
  attestation?: ConfigurationSettingsHarnessData
  plugins?: ConfigurationIntegrationsHarnessData
  integrations?: ConfigurationIntegrationsHarnessData
  modelConfigEntries?: readonly Record<string, unknown>[]
  modelPlacementPaths?: ConfigurationModelPlacementPaths
  modelPlacementOptions?: ConfigurationModelPlacementOptions
  attestationStatus?: {
    owner?: string | { status?: string; verified?: boolean; name?: string; display_name?: string }
    release_attestation?: import('@/lib/api/types').ReleaseAttestationSummary
  }
  runtime?: Partial<RuntimeStatus>
}
