import { SHELL_HARNESS } from '@/features/app-tabs/data'
import type {
  LinkItem,
  PublicMeshCommands,
  ShellHarnessData,
  TopNavApiAccess,
  TopNavJoinCommand
} from '@/features/app-tabs/types'
import type { StatusPayload } from '@/lib/api/types'
import { env } from '@/lib/env'
import { isPublicMesh } from '@/lib/api/mesh-visibility'

export type TopNavShellData = {
  apiUrl: string
  apiAccess: TopNavApiAccess
  publicMeshCommands: PublicMeshCommands
  topNavApiAccessLinks: LinkItem[]
  topNavJoinCommands: TopNavJoinCommand[]
  topNavJoinLinks: LinkItem[]
}

const LOCAL_API_HOSTS = new Set(['localhost', '127.0.0.1', '0.0.0.0'])

function normalizeOpenAIBaseUrl(value: string) {
  const trimmed = value.trim().replace(/\/+$/, '')
  return trimmed.endsWith('/v1') ? trimmed : `${trimmed}/v1`
}

export function isLocalConsole() {
  return typeof window !== 'undefined' && LOCAL_API_HOSTS.has(window.location.hostname)
}

type ResolvedOpenAIBaseUrl = {
  url: string
  /** False when the URL is only the loopback fallback for a remote Console. */
  reachableFromConsole: boolean
}

function resolveOpenAIEndpoint(status?: StatusPayload): ResolvedOpenAIBaseUrl {
  if (isLocalConsole()) {
    return {
      url: normalizeOpenAIBaseUrl(`http://127.0.0.1:${status?.api_port ?? 9337}`),
      reachableFromConsole: true
    }
  }

  if (
    !env.apiUrlConfigured &&
    status?.api_listen_all &&
    typeof window !== 'undefined' &&
    window.location.protocol === 'http:'
  ) {
    return {
      url: normalizeOpenAIBaseUrl(`http://${window.location.hostname}:${status.api_port ?? 9337}`),
      reachableFromConsole: true
    }
  }

  return { url: normalizeOpenAIBaseUrl(env.apiUrl), reachableFromConsole: env.apiUrlConfigured }
}

export function resolveOpenAIBaseUrl(status?: StatusPayload) {
  return resolveOpenAIEndpoint(status).url
}

export function resolveTopNavApiAccess(status?: StatusPayload): TopNavApiAccess {
  if (!status || !isPublicMesh(status)) return 'endpoint'
  return resolveOpenAIEndpoint(status).reachableFromConsole ? 'endpoint' : 'connect-public-mesh'
}

function resolveInviteToken(status?: StatusPayload) {
  return status?.token?.trim() || null
}

function buildAvailableJoinCommands(inviteToken: string): TopNavJoinCommand[] {
  return [
    {
      label: 'Invite token',
      value: inviteToken,
      hint: 'Use the issued live token from /api/status.',
      noWrapValue: true
    },
    {
      label: 'Auto join and serve command',
      value: `mesh-llm --auto --join ${inviteToken}`,
      prefix: '$',
      hint: 'Matches the Connect panel flow: join, select a model, and serve the API.'
    },
    { label: 'Client-only join command', value: `mesh-llm client --join ${inviteToken}`, prefix: '$' }
  ]
}

// `--auto` only considers the community mesh: unnamed listings and the name
// "mesh-llm" (see `is_auto_eligible` in the host runtime). Any other published
// name has to be targeted with `--discover=<name>`.
const COMMUNITY_MESH_NAME = 'mesh-llm'

function shellQuote(value: string) {
  return /^[A-Za-z0-9._-]+$/.test(value) ? value : `'${value.replace(/'/g, `'\\''`)}'`
}

export function resolvePublicMeshCommands(status?: StatusPayload): PublicMeshCommands {
  const name = status?.mesh_name?.trim()
  if (!name || name.toLowerCase() === COMMUNITY_MESH_NAME) {
    return { serve: 'mesh-llm serve --auto', client: 'mesh-llm client --auto' }
  }
  const target = `--discover=${shellQuote(name)}`
  return { serve: `mesh-llm serve ${target}`, client: `mesh-llm client ${target}` }
}

function buildPublicJoinCommands(status: StatusPayload): TopNavJoinCommand[] {
  return [
    {
      label: 'Public mesh command',
      value: resolvePublicMeshCommands(status).serve,
      prefix: '$',
      hint: 'Join public discovery, auto-select a model, and serve the local API.'
    }
  ]
}

function buildUnavailableJoinCommands(): TopNavJoinCommand[] {
  return [
    {
      label: 'Invite token',
      value: 'Invite token unavailable',
      hint: 'Live /api/status has not reported an invite token yet.',
      noWrapValue: true,
      disabled: true
    },
    {
      label: 'Auto join and serve command',
      value: 'Auto join command unavailable',
      prefix: '$',
      hint: 'This command becomes available after the backend issues a live invite token.',
      disabled: true
    },
    {
      label: 'Client-only join command',
      value: 'Client-only join command unavailable',
      prefix: '$',
      hint: 'This command becomes available after the backend issues a live invite token.',
      disabled: true
    }
  ]
}

export function resolveHarnessTopNavData(data: ShellHarnessData): TopNavShellData {
  return {
    apiUrl: env.apiUrl,
    apiAccess: 'endpoint',
    publicMeshCommands: resolvePublicMeshCommands(),
    topNavApiAccessLinks: data.topNavApiAccessLinks,
    topNavJoinCommands: data.topNavJoinCommands,
    topNavJoinLinks: data.topNavJoinLinks
  }
}

export function resolveLiveTopNavData(status?: StatusPayload): TopNavShellData {
  const inviteToken = resolveInviteToken(status)
  const topNavJoinCommands =
    status && isPublicMesh(status)
      ? buildPublicJoinCommands(status)
      : inviteToken
        ? buildAvailableJoinCommands(inviteToken)
        : buildUnavailableJoinCommands()

  return {
    apiUrl: resolveOpenAIBaseUrl(status),
    apiAccess: resolveTopNavApiAccess(status),
    publicMeshCommands: resolvePublicMeshCommands(status),
    topNavApiAccessLinks: SHELL_HARNESS.topNavApiAccessLinks,
    topNavJoinCommands,
    topNavJoinLinks: SHELL_HARNESS.topNavJoinLinks
  }
}
