import type { StatusPayload } from '@/lib/api/types'

type MeshVisibilityFields = Pick<StatusPayload, 'nostr_discovery' | 'publication_state'>

export function isPublicMesh(payload: MeshVisibilityFields): boolean {
  if (payload.publication_state === 'public') return true
  if (payload.publication_state === 'publish_failed') return false
  return payload.nostr_discovery === true
}

type MeshDiscoveryFields = MeshVisibilityFields & Pick<StatusPayload, 'mesh_name'>

// Match the host runtime's is_auto_eligible predicate for public listings.
export function isCommunityPublicMesh(payload: MeshDiscoveryFields): boolean {
  const name = payload.mesh_name
  return isPublicMesh(payload) && (name == null || name.toLowerCase() === 'mesh-llm')
}

export function publicMeshJoinFlag(payload: MeshDiscoveryFields): string | null {
  if (isCommunityPublicMesh(payload)) return '--auto'
  const name = payload.mesh_name
  // Only generate copyable commands for names safe to pass verbatim to a shell.
  return isPublicMesh(payload) && name && /^[a-zA-Z0-9_.-]+$/.test(name) ? `--discover=${name}` : null
}

export function publicMeshServeCommand(joinFlag: string): string {
  return joinFlag === '--auto' ? 'mesh-llm serve --auto' : `mesh-llm serve --auto ${joinFlag}`
}

export function resolveInviteToken(status?: Pick<StatusPayload, 'token'>): string | null {
  const token = status?.token?.trim()
  return token && /^[a-zA-Z0-9_-]+$/.test(token) ? token : null
}
