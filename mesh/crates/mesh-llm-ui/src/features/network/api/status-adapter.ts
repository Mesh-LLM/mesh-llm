import { DASHBOARD_HARNESS } from '@/features/app-tabs/data'
import type { StatusPayload, PeerInfo, ServingModelEntry } from '@/lib/api/types'
import {
  isCommunityPublicMesh,
  isPublicMesh,
  publicMeshJoinFlag,
  publicMeshServeCommand,
  resolveInviteToken
} from '@/lib/api/mesh-visibility'
import {
  isClientPeer,
  memoryBreakdownGB,
  meshAdvertisedVramGB,
  meshCapacityInputFromStatus,
  nodeAdvertisedVramGB
} from '@/lib/vram'
import type {
  DashboardHarnessData,
  DashboardConnectData,
  HeroAction,
  Peer,
  PeerSummary,
  StatusMetric,
  MeshNode,
  ModelSummary
} from '@/features/app-tabs/types'

const DASHBOARD_HERO_ACTIONS: HeroAction[] = DASHBOARD_HARNESS.hero.actions

const PUBLIC_MESH_HERO: DashboardHarnessData['hero'] = {
  title: 'Welcome to the public mesh',
  description:
    'Run open models with shared community capacity. Start a local node to contribute compute or use the OpenAI-compatible endpoint.',
  actions: DASHBOARD_HERO_ACTIONS
}

const PUBLIC_MESH_CONNECT: DashboardConnectData = {
  ...DASHBOARD_HARNESS.connect,
  runCommand: 'mesh-llm --auto',
  description: 'join the public mesh'
}

function adaptHero(payload: StatusPayload): DashboardHarnessData['hero'] {
  if (isCommunityPublicMesh(payload)) return PUBLIC_MESH_HERO
  if (!isPublicMesh(payload)) return DASHBOARD_HARNESS.hero
  return {
    title: payload.mesh_name?.trim() || 'Public mesh',
    description: 'Join this mesh to run open models on its shared compute.',
    actions: DASHBOARD_HERO_ACTIONS
  }
}

function adaptConnect(payload: StatusPayload): DashboardConnectData {
  if (isCommunityPublicMesh(payload)) return PUBLIC_MESH_CONNECT
  const joinFlag = publicMeshJoinFlag(payload)
  if (joinFlag) {
    return { ...DASHBOARD_HARNESS.connect, runCommand: publicMeshServeCommand(joinFlag), description: 'join this mesh' }
  }
  const token = resolveInviteToken(payload)
  return { ...DASHBOARD_HARNESS.connect, runCommand: token ? `mesh-llm --auto --join ${token}` : null }
}

type NodeState = NonNullable<Peer['nodeState']>

function isNodeState(state: string | undefined): state is NodeState {
  return state === 'client' || state === 'standby' || state === 'loading' || state === 'serving'
}

function mapNodeState(state: string | undefined): Peer['status'] {
  if (state === 'loading') return 'degraded'
  if (isNodeState(state)) return 'online'
  return 'offline'
}

function servingModelName(model: ServingModelEntry): string {
  return typeof model === 'string' ? model : model.name
}

function resolvePeerId(peer: PeerInfo, fallbackIndex: number): string {
  return peer.node_id ?? peer.id ?? peer.hostname ?? `peer-${fallbackIndex}`
}

function resolvePeerState(peer: PeerInfo): string | undefined {
  return peer.node_state ?? peer.state ?? peer.role?.toLowerCase()
}

function resolvePeerNodeState(peer: PeerInfo): Peer['nodeState'] | undefined {
  const state = resolvePeerState(peer)
  if (isNodeState(state)) return state
  return undefined
}

function resolvePeerRole(peer: PeerInfo): NonNullable<Peer['role']> {
  const role = peer.role?.toLowerCase()
  const state = resolvePeerNodeState(peer)

  if (role === 'host') return 'host'
  if (role === 'worker') return 'worker'
  if (role === 'client' || state === 'client') return 'client'
  return 'peer'
}

function normalizeModelList(models: (string | undefined)[]): string[] {
  const seen = new Set<string>()
  const normalized: string[] = []

  for (const model of models) {
    const trimmed = model?.trim()
    if (!trimmed || seen.has(trimmed)) continue
    seen.add(trimmed)
    normalized.push(trimmed)
  }

  return normalized
}

function resolveHostedModels(peer: PeerInfo): string[] {
  const modelLists = [peer.serving_models, peer.hosted_models, peer.models]

  for (const models of modelLists) {
    const normalized = normalizeModelList(models ?? [])
    if (normalized.length > 0) return normalized
  }

  return []
}

function normalizeSharePct(sharePct: number | undefined): number {
  if (typeof sharePct !== 'number' || !Number.isFinite(sharePct)) return 0
  return Math.min(Math.max(Math.round(sharePct), 0), 100)
}

function resolveOwner(owner: PeerInfo['owner']): string | undefined {
  if (typeof owner === 'string') return owner
  return owner?.display_name ?? owner?.name ?? owner?.status
}

function finiteMetric(value: number | undefined): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0
}

// Node and mesh VRAM figures use the capacity each node advertises to the mesh,
// so the dashboard agrees with `/api/status`, `doctor split`, and the scheduler.
// Per-GPU labels elsewhere keep the rated class (see mesh/docs/specs/vram-accounting.md).
function peerVramGb(peer: PeerInfo): number {
  return finiteMetric(nodeAdvertisedVramGB({ ...peer, client: isClientPeer(peer) }) ?? undefined)
}

function selfVramGb(payload: StatusPayload): number {
  const { peers: _peers, ...self } = meshCapacityInputFromStatus(payload)
  return finiteMetric(nodeAdvertisedVramGB(self) ?? undefined)
}

function resolveInflightRequests(payload: StatusPayload): number {
  return finiteMetric(payload.inflight_requests)
}

function adaptPeer(peer: PeerInfo, fallbackIndex: number): Peer {
  const id = resolvePeerId(peer, fallbackIndex)
  const nodeState = resolvePeerNodeState(peer)

  return {
    id,
    hostname: peer.hostname ?? id,
    region: peer.region ?? '',
    status: mapNodeState(resolvePeerState(peer)),
    hostedModels: resolveHostedModels(peer),
    sharePct: normalizeSharePct(peer.share_pct),
    latencyMs: peer.latency_ms ?? peer.rtt_ms ?? null,
    latencySource: peer.latency_source ?? null,
    latencyAgeMs: peer.latency_age_ms ?? null,
    latencyObserverId: peer.latency_observer_id ?? null,
    loadPct: peer.load_pct ?? 0,
    shortId: id.slice(0, 8),
    version: peer.version,
    vramGB: peerVramGb(peer),
    memory: memoryBreakdownGB(peer.memory) ?? undefined,
    role: resolvePeerRole(peer),
    nodeState,
    toksPerSec: peer.tok_per_sec,
    hardwareLabel: peer.hardware_label,
    owner: resolveOwner(peer.owner),
    firstJoinedMeshTs: peer.first_joined_mesh_ts
  }
}

function isSplitParticipant(payload: StatusPayload): boolean {
  const stages = payload.runtime?.stages ?? []
  return stages.some((s) => s.node_id === payload.node_id)
}

function adaptSelfPeer(payload: StatusPayload): Peer {
  const splitParticipant = isSplitParticipant(payload)
  const servingModels = normalizeModelList([
    ...payload.serving_models.map(servingModelName),
    payload.node_state === 'serving' ? payload.model_name : undefined
  ])

  // A split worker is in standby but actively participating — treat it as serving
  const effectiveState = splitParticipant && payload.node_state === 'standby' ? 'serving' : payload.node_state

  return {
    id: payload.node_id,
    hostname: payload.hostname ?? payload.my_hostname ?? 'localhost',
    region: payload.region ?? '',
    status: mapNodeState(effectiveState),
    hostedModels: servingModels,
    sharePct: 0,
    latencyMs: 0,
    latencySource: null,
    latencyAgeMs: null,
    latencyObserverId: null,
    loadPct: payload.load_pct ?? 0,
    shortId: payload.node_id.slice(0, 8),
    role: 'you' as const,
    nodeState: effectiveState,
    version: payload.version,
    vramGB: selfVramGb(payload),
    memory: memoryBreakdownGB(payload.my_memory) ?? undefined,
    toksPerSec: payload.tok_per_sec,
    firstJoinedMeshTs: payload.first_joined_mesh_ts
  }
}

function normalizePeerShares(peers: Peer[]): Peer[] {
  if (peers.some((peer) => peer.sharePct > 0)) return peers

  const peersWithShareCapacity = peers.filter((peer) => peer.nodeState === 'serving' || peer.hostedModels.length > 0)
  const totalVram = peersWithShareCapacity.reduce((sum, peer) => sum + (peer.vramGB ?? 0), 0)
  if (totalVram <= 0) return peers

  return peers.map((peer) => ({
    ...peer,
    sharePct:
      peer.nodeState === 'serving' || peer.hostedModels.length > 0
        ? normalizeSharePct(((peer.vramGB ?? 0) / totalVram) * 100)
        : peer.sharePct
  }))
}

function adaptPeerSummary(peers: Peer[]): PeerSummary {
  const online = peers.filter((p) => p.status === 'online').length
  const totalVram = peers.reduce((sum, p) => sum + (p.vramGB ?? 0), 0)
  return { total: peers.length, online, capacity: `${totalVram.toFixed(0)} GB` }
}

function adaptStatusMetrics(payload: StatusPayload): StatusMetric[] {
  const localServingModelNames = normalizeModelList([
    ...payload.serving_models.map(servingModelName),
    payload.node_state === 'serving' ? payload.model_name : undefined
  ])
  const remoteServingModelNames = normalizeModelList(payload.peers.flatMap(resolveHostedModels))
  const activeModelNames = normalizeModelList([...localServingModelNames, ...remoteServingModelNames])
  const totalMeshVram = meshAdvertisedVramGB(meshCapacityInputFromStatus(payload))
  const peerCount = payload.peers.length
  const inflightRequests = resolveInflightRequests(payload)
  const owner = resolveOwner(payload.owner) ?? 'Unsigned'

  return [
    {
      id: 'node-id',
      label: 'Node ID',
      value: payload.node_id || 'n/a',
      variant: 'identity',
      mono: true,
      badge: {
        label: payload.node_state,
        tone: payload.node_state === 'serving' ? 'good' : payload.node_state === 'loading' ? 'warn' : 'muted'
      }
    },
    {
      id: 'owner',
      label: 'Owner',
      value: owner,
      variant: 'identity',
      mono: true,
      badge: {
        label: owner.toLowerCase() === 'unsigned' ? 'not cryptographically bound' : 'verified identity',
        tone: 'muted'
      }
    },
    {
      id: 'nodes',
      label: 'Nodes',
      value: peerCount + 1,
      meta: `1 you · ${peerCount} peers`
    },
    {
      id: 'active-models',
      label: 'Active models',
      value: activeModelNames.length,
      meta: `${localServingModelNames.length} loaded locally · ${remoteServingModelNames.length} remote`
    },
    {
      id: 'mesh-vram',
      label: 'Mesh Capacity',
      value: totalMeshVram.toFixed(1),
      unit: 'GB'
    },
    {
      id: 'inflight',
      label: 'Inflight',
      value: inflightRequests
    },
    servingStrategyMetric(payload)
  ]
}

/// The resolved serving strategy, as a badge on the status strip.
///
/// Shown always rather than only when set, because "no strategy" is itself the
/// answer somebody needs when a split is slower than they expected — an absent
/// tile reads as a missing feature, not as a node on built-in defaults.
///
/// The badge counts composed axes rather than naming them: the full list, with
/// the reason for each and the ones the strategy deferred on, is in
/// `mesh-llm doctor split` and in `runtime.serving_strategy`.
function servingStrategyMetric(payload: StatusPayload): StatusMetric {
  const strategy = payload.runtime?.serving_strategy
  if (!strategy) {
    return {
      id: 'serving-strategy',
      label: 'Strategy',
      value: 'none',
      meta: 'running built-in defaults',
      badge: { label: 'not set', tone: 'muted' }
    }
  }
  const applied = strategy.applied?.length ?? 0
  const declined = strategy.declined?.length ?? 0
  return {
    id: 'serving-strategy',
    label: 'Strategy',
    value: strategy.strategy,
    meta:
      declined > 0
        ? `${applied} composed · ${declined} left to your settings`
        : `${applied} default${applied === 1 ? '' : 's'} composed`,
    badge: {
      label: applied > 0 ? 'composed' : 'nothing to compose',
      tone: applied > 0 ? 'accent' : 'muted'
    }
  }
}

function adaptMeshNodeSeeds(payload: StatusPayload): MeshNode[] {
  const selfNode: MeshNode = {
    id: payload.node_id,
    label: payload.hostname ?? payload.my_hostname ?? 'localhost',
    x: 50,
    y: 50,
    status: mapNodeState(payload.node_state),
    role: 'self',
    meshState: payload.node_state,
    servingModels: payload.serving_models.map(servingModelName),
    hostname: payload.hostname ?? payload.my_hostname,
    vramGB: payload.my_vram_gb,
    firstJoinedMeshTs: payload.first_joined_mesh_ts
  }

  return [selfNode]
}

export function adaptStatusToDashboard(payload: StatusPayload, models: ModelSummary[] = []): DashboardHarnessData {
  const selfPeer = adaptSelfPeer(payload)
  const remotePeers = payload.peers.map(adaptPeer)
  const allPeers = normalizePeerShares([selfPeer, ...remotePeers])
  return {
    ...DASHBOARD_HARNESS,
    hero: adaptHero(payload),
    peers: allPeers,
    peerSummary: adaptPeerSummary(allPeers),
    statusMetrics: adaptStatusMetrics(payload),
    meshNodeSeeds: adaptMeshNodeSeeds(payload),
    meshId: payload.mesh_id ?? '',
    models,
    connect: adaptConnect(payload),
    wakeableNodes: payload.wakeable_nodes
  }
}
