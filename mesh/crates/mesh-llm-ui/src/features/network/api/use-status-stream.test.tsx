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
import type { StatusPayload } from '@/lib/api/types'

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

function makeStatus(overrides: Partial<StatusPayload> = {}): StatusPayload {
  return {
    node_id: 'node-1',
    node_state: 'serving',
    model_name: 'Qwen3-8B-Q4_K_M',
    models: [],
    serving_models: ['Qwen3-8B-Q4_K_M'],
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

  it('ignores malformed and non-object JSON frames without overwriting status cache', () => {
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
      es.emitMessage('{not valid json')
      es.emitMessage('null')
      es.emitMessage('42')
      es.emitMessage('[]')
      es.emitMessage('"keepalive"')
    })

    expect(queryClient.getQueryData(statusKeys.detail())).toEqual(initial)
    expect(invalidateSpy).not.toHaveBeenCalled()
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
