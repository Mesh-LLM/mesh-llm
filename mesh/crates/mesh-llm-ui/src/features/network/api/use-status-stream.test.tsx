// @vitest-environment jsdom

import { act, renderHook } from '@testing-library/react'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ReactNode } from 'react'

import {
  getOwnerControlCredential,
  setOwnerControlCredential
} from '@/features/configuration/api/owner-control-credential'
import { useStatusStream } from '@/features/network/api/use-status-stream'
import { configKeys, modelKeys, pluginKeys, statusKeys } from '@/lib/query/query-keys'
import type { PeerInfo, StatusPayload } from '@/lib/api/types'

class FakeEventSource {
  static instances: FakeEventSource[] = []

  readonly url: string
  onopen: ((event: Event) => void) | null = null
  onmessage: ((event: MessageEvent) => void) | null = null
  onerror: ((event: Event) => void) | null = null
  closed = false

  constructor(url: string) {
    this.url = url
    FakeEventSource.instances.push(this)
  }

  close() {
    this.closed = true
  }

  emitOpen() {
    this.onopen?.(new Event('open'))
  }

  emitMessage(data: unknown) {
    const raw = typeof data === 'string' ? data : JSON.stringify(data)
    this.onmessage?.(new MessageEvent('message', { data: raw }))
  }

  emitError() {
    this.onerror?.(new Event('error'))
  }
}

function makePeer(overrides: Partial<PeerInfo> = {}): PeerInfo {
  return {
    id: 'peer-a',
    node_id: 'peer-a',
    role: 'Host',
    models: ['m1'],
    available_models: ['m1'],
    requested_models: [],
    serving_models: ['m1'],
    hosted_models: ['m1'],
    hosted_models_known: true,
    ...overrides
  }
}

function makeStatus(overrides: Partial<StatusPayload> = {}): StatusPayload {
  return {
    node_id: 'node-1',
    node_state: 'serving',
    model_name: 'Qwen3-8B-Q4_K_M',
    models: ['Qwen3-8B-Q4_K_M'],
    available_models: ['Qwen3-8B-Q4_K_M'],
    requested_models: [],
    wanted_model_refs: [],
    serving_models: ['Qwen3-8B-Q4_K_M'],
    hosted_models: ['Qwen3-8B-Q4_K_M'],
    runtime: {
      models: [{ name: 'Qwen3-8B-Q4_K_M', status: 'ready', port: 9400 }]
    },
    peers: [],
    my_vram_gb: 16,
    gpus: [],
    ...overrides
  }
}

function createWrapper(queryClient: QueryClient) {
  return function Wrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  }
}

describe('useStatusStream', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    FakeEventSource.instances = []
    setOwnerControlCredential(null)
    document.body.replaceChildren()
    vi.stubGlobal('EventSource', FakeEventSource)
  })

  afterEach(() => {
    vi.useRealTimers()
    setOwnerControlCredential(null)
    document.body.replaceChildren()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('updates status cache without invalidating config, models, or plugins on initial connect', () => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    expect(FakeEventSource.instances).toHaveLength(1)
    const es = FakeEventSource.instances[0]

    act(() => {
      es.emitOpen()
      es.emitMessage(makeStatus())
      es.emitMessage(makeStatus({ load_pct: 42, uptime_s: 120 }))
    })

    expect(queryClient.getQueryData(statusKeys.detail())).toEqual(makeStatus({ load_pct: 42, uptime_s: 120 }))
    expect(invalidateSpy).not.toHaveBeenCalled()
  })

  it('invalidates configuration, models, and plugins once when reconnecting after an error', () => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const first = FakeEventSource.instances[0]
    act(() => {
      first.emitOpen()
      first.emitMessage(makeStatus())
      first.emitError()
    })

    expect(first.closed).toBe(true)
    expect(invalidateSpy).not.toHaveBeenCalled()

    act(() => {
      vi.advanceTimersByTime(1000)
    })

    expect(FakeEventSource.instances).toHaveLength(2)
    const reconnected = FakeEventSource.instances[1]

    act(() => {
      reconnected.emitOpen()
      reconnected.emitMessage(
        makeStatus({
          model_name: 'Llama-3.3-70B-Q4_K_M',
          models: ['Llama-3.3-70B-Q4_K_M'],
          serving_models: ['Llama-3.3-70B-Q4_K_M']
        })
      )
    })

    expect(invalidateSpy).toHaveBeenCalledTimes(3)
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: configKeys.all })
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: pluginKeys.all })
  })

  it('recovers queries when the initial connection fails before opening', () => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    act(() => {
      FakeEventSource.instances[0].emitError()
      vi.advanceTimersByTime(1000)
    })

    expect(FakeEventSource.instances).toHaveLength(2)

    act(() => {
      FakeEventSource.instances[1].emitOpen()
    })

    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: configKeys.all })
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: pluginKeys.all })
  })

  it('refetches a failed retry:false config query after the status stream reconnects', async () => {
    const queryClient = new QueryClient()
    let attempt = 0
    const fetchConfig = vi.fn(async () => {
      attempt += 1
      if (attempt === 1) throw new Error('node restarting')
      return { revision: 2 }
    })

    const { result } = renderHook(
      () => {
        useStatusStream({ enabled: true })
        return useQuery({
          queryKey: configKeys.runtimeControl(),
          queryFn: fetchConfig,
          staleTime: 30_000,
          retry: false
        })
      },
      { wrapper: createWrapper(queryClient) }
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(result.current.isError).toBe(true)
    expect(fetchConfig).toHaveBeenCalledTimes(1)

    await act(async () => {
      FakeEventSource.instances[0].emitError()
      await vi.advanceTimersByTimeAsync(1000)
      FakeEventSource.instances[1].emitOpen()
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(fetchConfig).toHaveBeenCalledTimes(2)
    expect(result.current.data).toEqual({ revision: 2 })
    expect(result.current.isError).toBe(false)
  })

  it('cancels an in-flight dying config fetch on reconnect so retry:false recovers', async () => {
    const queryClient = new QueryClient()
    let rejectFirstAttempt: (error: Error) => void = () => undefined
    const fetchConfig = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<{ revision: number }>((_resolve, reject) => {
            rejectFirstAttempt = reject
          })
      )
      .mockResolvedValueOnce({ revision: 2 })

    const { result } = renderHook(
      () => {
        useStatusStream({ enabled: true })
        return useQuery({
          queryKey: configKeys.runtimeControl(),
          queryFn: fetchConfig,
          staleTime: 30_000,
          retry: false
        })
      },
      { wrapper: createWrapper(queryClient) }
    )

    expect(fetchConfig).toHaveBeenCalledTimes(1)

    // Reconnect while the first config fetch is still pending against the dying node.
    await act(async () => {
      FakeEventSource.instances[0].emitError()
      await vi.advanceTimersByTimeAsync(1000)
      FakeEventSource.instances[1].emitOpen()
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(fetchConfig).toHaveBeenCalledTimes(2)

    // The cancelled first attempt later fails; the fresh attempt must stay in place.
    await act(async () => {
      rejectFirstAttempt(new Error('socket closed'))
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(result.current.data).toEqual({ revision: 2 })
    expect(result.current.isError).toBe(false)
  })

  it('skips config invalidation if the stream disconnects before cancelQueries settles', async () => {
    const queryClient = new QueryClient()
    let resolveCancel: () => void = () => undefined
    vi.spyOn(queryClient, 'isFetching').mockReturnValue(1)
    vi.spyOn(queryClient, 'cancelQueries').mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveCancel = resolve
        })
    )
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    act(() => {
      FakeEventSource.instances[0].emitError()
      vi.advanceTimersByTime(1000)
      FakeEventSource.instances[1].emitOpen()
      // Disconnect again before cancelQueries settles.
      FakeEventSource.instances[1].emitError()
    })

    await act(async () => {
      resolveCancel()
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(invalidateSpy).not.toHaveBeenCalledWith({ queryKey: configKeys.all })
  })

  it('ignores non-object JSON frames without overwriting status cache or model tracking', () => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const es = FakeEventSource.instances[0]
    const initial = makeStatus()

    act(() => {
      es.emitOpen()
      es.emitMessage(initial)
      es.emitMessage('null')
      es.emitMessage('42')
      es.emitMessage('[]')
      es.emitMessage('"keepalive"')
    })

    expect(queryClient.getQueryData(statusKeys.detail())).toEqual(initial)
    expect(invalidateSpy).not.toHaveBeenCalled()

    act(() => {
      es.emitMessage(makeStatus({ model_name: 'Llama-3.3-70B-Q4_K_M' }))
    })

    expect(invalidateSpy).toHaveBeenCalledTimes(1)
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
  })

  it('does not invalidate config on reconnect after the user cancels the owner-control prompt', async () => {
    Object.defineProperty(HTMLDialogElement.prototype, 'showModal', { configurable: true, value: vi.fn() })
    Object.defineProperty(HTMLDialogElement.prototype, 'close', { configurable: true, value: vi.fn() })

    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const pendingCredential = getOwnerControlCredential()
    const cancelButton = Array.from(document.querySelectorAll('button')).find((button) =>
      button.textContent?.includes('Cancel')
    )
    cancelButton?.click()
    await expect(pendingCredential).rejects.toThrow('Owner-control credential was not provided.')

    act(() => {
      FakeEventSource.instances[0].emitError()
      vi.advanceTimersByTime(1000)
      FakeEventSource.instances[1].emitOpen()
    })

    expect(invalidateSpy).not.toHaveBeenCalledWith({ queryKey: configKeys.all })
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: pluginKeys.all })

    // Once the user unlocks, subsequent reconnects resume resyncing config.
    invalidateSpy.mockClear()
    setOwnerControlCredential('unlocked-token')

    act(() => {
      FakeEventSource.instances[1].emitError()
      vi.advanceTimersByTime(1000)
      FakeEventSource.instances[2].emitOpen()
    })

    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: configKeys.all })
  })

  it('ignores list reordering, malformed JSON, and peers without models', () => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const es = FakeEventSource.instances[0]
    const peerA = makePeer({
      id: 'peer-a',
      node_id: 'peer-a',
      models: ['m1', 'm2'],
      available_models: ['m1', 'm2'],
      requested_models: ['r1', 'r2'],
      serving_models: ['s1', 's2'],
      hosted_models: ['h1', 'h2']
    })
    const peerB = makePeer({ id: 'peer-b', node_id: 'peer-b', models: ['m3'], serving_models: [], hosted_models: [] })
    const emptyClientPeer = {
      id: 'client-1',
      node_id: 'client-1',
      role: 'Client',
      models: [],
      available_models: [],
      requested_models: [],
      serving_models: [],
      hosted_models: []
    }

    const base = makeStatus({
      models: ['a', 'b'],
      available_models: ['a', 'b'],
      requested_models: ['r1', 'r2'],
      wanted_model_refs: ['w1', 'w2'],
      serving_models: ['s1', 's2'],
      hosted_models: ['h1', 'h2'],
      runtime: {
        models: [
          { name: 'a', status: 'ready', port: 9400 },
          { name: 'b', status: 'ready', port: 9401 }
        ]
      },
      peers: [peerA, peerB]
    })

    act(() => {
      es.emitOpen()
      es.emitMessage(base)
      // Reordering every list and adding/removing peers with no models must not invalidate.
      es.emitMessage({
        ...base,
        models: ['b', 'a'],
        available_models: ['b', 'a'],
        requested_models: ['r2', 'r1'],
        wanted_model_refs: ['w2', 'w1'],
        serving_models: ['s2', 's1'],
        hosted_models: ['h2', 'h1'],
        runtime: {
          models: [
            { name: 'b', status: 'ready', port: 9401 },
            { name: 'a', status: 'ready', port: 9400 }
          ]
        },
        peers: [
          emptyClientPeer,
          peerB,
          {
            ...peerA,
            models: ['m2', 'm1'],
            available_models: ['m2', 'm1'],
            requested_models: ['r2', 'r1'],
            serving_models: ['s2', 's1'],
            hosted_models: ['h2', 'h1']
          }
        ]
      })
      es.emitMessage('{not json')
    })

    expect(invalidateSpy).not.toHaveBeenCalled()
  })

  it.each<{ label: string; next: (base: StatusPayload) => StatusPayload }>([
    { label: 'node_id', next: (base) => ({ ...base, node_id: 'node-2' }) },
    { label: 'model_name', next: (base) => ({ ...base, model_name: 'Gemma-3-4B-Q4_K_M' }) },
    { label: 'local models', next: (base) => ({ ...base, models: ['Qwen3-8B-Q4_K_M', 'Gemma-3-4B-Q4_K_M'] }) },
    {
      label: 'local available_models',
      next: (base) => ({ ...base, available_models: ['Qwen3-8B-Q4_K_M', 'Gemma-3-4B-Q4_K_M'] })
    },
    { label: 'local requested_models', next: (base) => ({ ...base, requested_models: ['Gemma-3-4B-Q4_K_M'] }) },
    { label: 'local wanted_model_refs', next: (base) => ({ ...base, wanted_model_refs: ['org/model:Q4_K_M'] }) },
    { label: 'local hosted_models', next: (base) => ({ ...base, hosted_models: ['Qwen3-8B-Q4_K_M', 'extra'] }) },
    { label: 'local serving_models (string)', next: (base) => ({ ...base, serving_models: ['Gemma-3-4B-Q4_K_M'] }) },
    {
      label: 'runtime.models name',
      next: (base) => ({
        ...base,
        runtime: { models: [{ name: 'Gemma-3-4B-Q4_K_M', status: 'ready', port: 9400 }] }
      })
    },
    {
      label: 'runtime.models status',
      next: (base) => ({
        ...base,
        runtime: { models: [{ name: 'Qwen3-8B-Q4_K_M', status: 'starting', port: 9400 }] }
      })
    },
    {
      label: 'runtime.models port',
      next: (base) => ({
        ...base,
        runtime: { models: [{ name: 'Qwen3-8B-Q4_K_M', status: 'ready', port: 9405 }] }
      })
    },
    {
      label: 'peer identity (node_id / id)',
      next: (base) => ({
        ...base,
        peers: [makePeer({ id: 'peer-b', node_id: 'peer-b' })]
      })
    },
    {
      label: 'peer models',
      next: (base) => ({
        ...base,
        peers: [makePeer({ models: ['m1', 'm2'] })]
      })
    },
    {
      label: 'peer available_models',
      next: (base) => ({
        ...base,
        peers: [makePeer({ available_models: ['m1', 'm2'] })]
      })
    },
    {
      label: 'peer requested_models',
      next: (base) => ({
        ...base,
        peers: [makePeer({ requested_models: ['m2'] })]
      })
    },
    {
      label: 'peer serving_models',
      next: (base) => ({
        ...base,
        peers: [makePeer({ serving_models: ['m1', 'm2'] })]
      })
    },
    {
      label: 'peer hosted_models',
      next: (base) => ({
        ...base,
        peers: [makePeer({ hosted_models: ['m1', 'm2'] })]
      })
    },
    {
      label: 'peer hosted_models_known',
      next: (base) => ({
        ...base,
        peers: [makePeer({ hosted_models_known: false })]
      })
    },
    {
      label: 'peer unloading its last model',
      next: (base) => ({
        ...base,
        peers: [
          makePeer({
            models: [],
            available_models: [],
            requested_models: [],
            serving_models: [],
            hosted_models: []
          })
        ]
      })
    }
  ])('invalidates models when $label changes', ({ next }) => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const es = FakeEventSource.instances[0]
    const base = makeStatus({ peers: [makePeer()] })

    act(() => {
      es.emitOpen()
      es.emitMessage(base)
    })
    expect(invalidateSpy).not.toHaveBeenCalled()

    act(() => {
      es.emitMessage(next(base))
    })

    expect(invalidateSpy).toHaveBeenCalledTimes(1)
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
  })

  it('invalidates models when a peer transitions from Worker to Host with unchanged model lists', () => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const es = FakeEventSource.instances[0]
    act(() => {
      es.emitOpen()
      es.emitMessage(makeStatus({ peers: [makePeer({ role: 'Worker' })] }))
    })
    expect(invalidateSpy).not.toHaveBeenCalled()

    act(() => {
      es.emitMessage(makeStatus({ peers: [makePeer({ role: 'Host' })] }))
    })

    expect(invalidateSpy).toHaveBeenCalledTimes(1)
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
  })

  it.each<{ label: string; field: Partial<PeerInfo> }>([
    { label: 'models', field: { models: ['m1'] } },
    { label: 'available_models', field: { available_models: ['m1'] } },
    { label: 'requested_models', field: { requested_models: ['m1'] } },
    { label: 'serving_models', field: { serving_models: ['m1'] } },
    { label: 'hosted_models', field: { hosted_models: ['m1'] } }
  ])('tracks a peer that only advertises $label', ({ field }) => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const es = FakeEventSource.instances[0]
    act(() => {
      es.emitOpen()
      es.emitMessage(makeStatus({ peers: [] }))
    })
    expect(invalidateSpy).not.toHaveBeenCalled()

    act(() => {
      es.emitMessage(
        makeStatus({
          peers: [
            {
              id: 'peer-single',
              node_id: 'peer-single',
              role: 'Host',
              models: [],
              available_models: [],
              requested_models: [],
              serving_models: [],
              hosted_models: [],
              ...field
            }
          ]
        })
      )
    })

    expect(invalidateSpy).toHaveBeenCalledTimes(1)
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
  })

  it.each<{ label: string; entry: { name: string; node_id: string; status: 'warm' | 'loading' | 'unloading' } }>([
    { label: 'name', entry: { name: 'Gemma-3-4B-Q4_K_M', node_id: 'node-1', status: 'warm' } },
    { label: 'node_id', entry: { name: 'Qwen3-8B-Q4_K_M', node_id: 'node-2', status: 'warm' } },
    { label: 'status', entry: { name: 'Qwen3-8B-Q4_K_M', node_id: 'node-1', status: 'loading' } }
  ])('invalidates models when object-form serving_models entry $label changes', ({ entry }) => {
    const queryClient = new QueryClient()
    const invalidateSpy = vi.spyOn(queryClient, 'invalidateQueries')

    renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const es = FakeEventSource.instances[0]
    act(() => {
      es.emitOpen()
      es.emitMessage(
        makeStatus({
          serving_models: [{ name: 'Qwen3-8B-Q4_K_M', node_id: 'node-1', status: 'warm' }]
        })
      )
    })
    expect(invalidateSpy).not.toHaveBeenCalled()

    act(() => {
      es.emitMessage(makeStatus({ serving_models: [entry] }))
    })

    expect(invalidateSpy).toHaveBeenCalledTimes(1)
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: modelKeys.all })
  })

  it('closes the active stream and cancels pending reconnect timers on unmount', () => {
    const queryClient = new QueryClient()

    const { unmount } = renderHook(() => useStatusStream({ enabled: true }), {
      wrapper: createWrapper(queryClient)
    })

    const es = FakeEventSource.instances[0]
    act(() => {
      es.emitError()
    })

    unmount()

    act(() => {
      vi.advanceTimersByTime(20_000)
    })

    expect(es.closed).toBe(true)
    expect(FakeEventSource.instances).toHaveLength(1)
  })
})
