import { useEffect, useRef } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { wasOwnerControlPromptCancelled } from '@/features/configuration/api/owner-control-credential'
import { configKeys, modelKeys, pluginKeys, statusKeys } from '@/lib/query/query-keys'
import type { PeerInfo, StatusPayload } from '@/lib/api/types'
import { env } from '@/lib/env'

const MIN_BACKOFF = 1000
const MAX_BACKOFF = 15_000

function sortedStrings(values?: readonly string[]): string[] {
  return [...(values ?? [])].sort()
}

function peerHasModels(peer: PeerInfo): boolean {
  return (
    (peer.models?.length ?? 0) > 0 ||
    (peer.available_models?.length ?? 0) > 0 ||
    (peer.requested_models?.length ?? 0) > 0 ||
    (peer.serving_models?.length ?? 0) > 0 ||
    (peer.hosted_models?.length ?? 0) > 0
  )
}

function peerModelSummary(peer: PeerInfo): string {
  return JSON.stringify([
    peer.node_id ?? peer.id ?? '',
    peer.role ?? '',
    sortedStrings(peer.models),
    sortedStrings(peer.available_models),
    sortedStrings(peer.requested_models),
    sortedStrings(peer.serving_models),
    sortedStrings(peer.hosted_models),
    Boolean(peer.hosted_models_known)
  ])
}

function modelCatalogKeyFromStatus(status: StatusPayload): string {
  const serving = (status.serving_models ?? [])
    .map((entry) =>
      typeof entry === 'string' ? JSON.stringify(entry) : JSON.stringify([entry.node_id, entry.name, entry.status])
    )
    .sort()
  const runtimeModels = (status.runtime?.models ?? [])
    .map((model) => JSON.stringify([model.name, model.status, model.port ?? null]))
    .sort()
  const peers = (status.peers ?? []).filter(peerHasModels).map(peerModelSummary).sort()
  return JSON.stringify([
    status.node_id,
    status.model_name,
    serving,
    runtimeModels,
    sortedStrings(status.models),
    sortedStrings(status.available_models),
    sortedStrings(status.requested_models),
    sortedStrings(status.wanted_model_refs),
    sortedStrings(status.hosted_models),
    peers
  ])
}

export function useStatusStream(options?: { enabled?: boolean }) {
  const queryClient = useQueryClient()
  const enabled = options?.enabled ?? true
  const esRef = useRef<EventSource | null>(null)
  const backoffRef = useRef<number>(MIN_BACKOFF)
  const timerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  useEffect(() => {
    if (!enabled) return
    let active = true
    let needsResync = false
    let lastModelCatalogKey: string | null = null

    function clearReconnectTimer() {
      if (timerRef.current === undefined) return
      clearTimeout(timerRef.current)
      timerRef.current = undefined
    }

    function closeEventSource() {
      const es = esRef.current
      if (!es) return
      es.onopen = null
      es.onmessage = null
      es.onerror = null
      es.close()
      esRef.current = null
    }

    function scheduleReconnect(connect: () => void) {
      if (!active || timerRef.current !== undefined) return

      timerRef.current = setTimeout(() => {
        timerRef.current = undefined
        if (!active) return
        backoffRef.current = Math.min(backoffRef.current * 2, MAX_BACKOFF)
        connect()
      }, backoffRef.current)
    }

    function connect() {
      if (!active) return
      clearReconnectTimer()
      closeEventSource()

      const es = new EventSource(`${env.managementApiUrl}/api/events`)
      esRef.current = es

      es.onopen = () => {
        if (!active) return
        backoffRef.current = MIN_BACKOFF
        if (needsResync) {
          needsResync = false
          lastModelCatalogKey = null
          if (!wasOwnerControlPromptCancelled()) {
            if (queryClient.isFetching({ queryKey: configKeys.all }) > 0) {
              void queryClient.cancelQueries({ queryKey: configKeys.all }).then(() => {
                if (active && esRef.current === es && !wasOwnerControlPromptCancelled()) {
                  return queryClient.invalidateQueries({ queryKey: configKeys.all })
                }
              })
            } else {
              void queryClient.invalidateQueries({ queryKey: configKeys.all })
            }
          }
          void queryClient.invalidateQueries({ queryKey: modelKeys.all })
          void queryClient.invalidateQueries({ queryKey: pluginKeys.all })
        }
      }

      es.onmessage = (event: MessageEvent) => {
        if (!active) return
        try {
          const parsed: unknown = JSON.parse(event.data as string)
          if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return
          const payload = parsed as StatusPayload
          queryClient.setQueryData(statusKeys.detail(), payload)
          const nextModelCatalogKey = modelCatalogKeyFromStatus(payload)
          if (lastModelCatalogKey !== null && lastModelCatalogKey !== nextModelCatalogKey) {
            void queryClient.invalidateQueries({ queryKey: modelKeys.all })
          }
          lastModelCatalogKey = nextModelCatalogKey
        } catch (_) {
          void _
        }
      }

      es.onerror = () => {
        if (esRef.current === es) {
          closeEventSource()
        } else {
          es.close()
        }
        needsResync = true
        scheduleReconnect(connect)
      }
    }

    connect()

    return () => {
      active = false
      clearReconnectTimer()
      closeEventSource()
    }
  }, [queryClient, enabled])
}
