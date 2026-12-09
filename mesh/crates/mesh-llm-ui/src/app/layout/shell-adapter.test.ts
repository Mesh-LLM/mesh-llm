import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  isLocalConsole,
  resolveLiveTopNavData,
  resolveOpenAIBaseUrl,
  resolvePublicMeshCommands,
  resolveTopNavApiAccess
} from '@/app/layout/shell-adapter'
import { env } from '@/lib/env'
import type { StatusPayload } from '@/lib/api/types'

const originalEnv = { ...env }

describe('Console inference endpoint instructions', () => {
  beforeEach(() => {
    env.isDevelopment = false
    env.apiUrl = 'http://127.0.0.1:9337'
    env.apiUrlConfigured = false
  })

  afterEach(() => {
    Object.assign(env, originalEnv)
    vi.unstubAllGlobals()
  })

  it.each(['https://console.example.com', 'http://[::1]:3131'])(
    'does not substitute the Console origin or status port at %s',
    (origin) => {
      vi.stubGlobal('location', new URL(origin))
      expect(resolveOpenAIBaseUrl({ api_port: 9447 } as StatusPayload)).toBe('http://127.0.0.1:9337/v1')
      expect(isLocalConsole()).toBe(false)
    }
  )

  it.each(['https://console.example.com', 'http://[::1]:3131'])(
    'keeps an explicitly configured native endpoint at %s',
    (origin) => {
      vi.stubGlobal('location', new URL(origin))
      env.apiUrl = 'https://inference.example.com/v1/'
      env.apiUrlConfigured = true
      expect(resolveOpenAIBaseUrl({ api_port: 9447 } as StatusPayload)).toBe('https://inference.example.com/v1')
    }
  )

  it('advertises the exposed native listener for a Console reached over LAN HTTP', () => {
    vi.stubGlobal('location', new URL('http://gpubox.local:3131'))
    expect(resolveOpenAIBaseUrl({ api_port: 9447, api_listen_all: true } as StatusPayload)).toBe(
      'http://gpubox.local:9447/v1'
    )
    expect(resolveOpenAIBaseUrl({ api_port: 9447, api_listen_all: false } as StatusPayload)).toBe(
      'http://127.0.0.1:9337/v1'
    )
    env.apiUrl = 'https://inference.example.com'
    env.apiUrlConfigured = true
    expect(resolveOpenAIBaseUrl({ api_port: 9447, api_listen_all: true } as StatusPayload)).toBe(
      'https://inference.example.com/v1'
    )
  })

  it('keeps the loopback fallback for a Console behind an HTTPS proxy', () => {
    vi.stubGlobal('location', new URL('https://console.example.com'))
    expect(resolveOpenAIBaseUrl({ api_port: 9447, api_listen_all: true } as StatusPayload)).toBe(
      'http://127.0.0.1:9337/v1'
    )
  })

  it('uses the native listener port for a local Console', () => {
    vi.stubGlobal('location', new URL('http://localhost:3131'))
    expect(resolveOpenAIBaseUrl({ api_port: 9447 } as StatusPayload)).toBe('http://127.0.0.1:9447/v1')
    expect(isLocalConsole()).toBe(true)
  })

  describe('API access mode', () => {
    const publicStatus = { api_port: 9337, publication_state: 'public' } as StatusPayload
    const privateStatus = { api_port: 9337, publication_state: 'private' } as StatusPayload

    it('swaps API access for the connect bar on a hosted public Console', () => {
      vi.stubGlobal('location', new URL('https://public.meshllm.cloud'))
      expect(resolveTopNavApiAccess({ ...publicStatus, api_listen_all: true })).toBe('connect-public-mesh')
      expect(resolveLiveTopNavData(publicStatus)).toMatchObject({
        apiAccess: 'connect-public-mesh',
        apiUrl: 'http://127.0.0.1:9337/v1'
      })
    })

    it('treats nostr discovery without a publication state as public', () => {
      vi.stubGlobal('location', new URL('https://console.example.com'))
      expect(resolveTopNavApiAccess({ api_port: 9337, nostr_discovery: true } as StatusPayload)).toBe(
        'connect-public-mesh'
      )
    })

    it('keeps API access for a local Console on a public mesh', () => {
      vi.stubGlobal('location', new URL('http://localhost:3131'))
      expect(resolveTopNavApiAccess(publicStatus)).toBe('endpoint')
    })

    it('keeps API access for a public mesh Console reached over LAN HTTP with the listener exposed', () => {
      vi.stubGlobal('location', new URL('http://gpubox.local:3131'))
      expect(resolveTopNavApiAccess({ ...publicStatus, api_listen_all: true })).toBe('endpoint')
      expect(resolveTopNavApiAccess({ ...publicStatus, api_listen_all: false })).toBe('connect-public-mesh')
    })

    it('keeps API access when a native endpoint is configured', () => {
      vi.stubGlobal('location', new URL('https://public.meshllm.cloud'))
      env.apiUrl = 'https://inference.example.com'
      env.apiUrlConfigured = true
      expect(resolveTopNavApiAccess(publicStatus)).toBe('endpoint')
    })

    it('keeps API access for private meshes and before status loads', () => {
      vi.stubGlobal('location', new URL('https://console.example.com'))
      expect(resolveTopNavApiAccess(privateStatus)).toBe('endpoint')
      expect(resolveTopNavApiAccess(undefined)).toBe('endpoint')
    })
  })

  describe('public mesh commands', () => {
    it.each([undefined, null, '', '  ', 'mesh-llm', 'Mesh-LLM'])(
      'uses plain --auto for the community mesh (%s)',
      (name) => {
        expect(resolvePublicMeshCommands({ mesh_name: name } as StatusPayload)).toEqual({
          serve: 'mesh-llm serve --auto',
          client: 'mesh-llm client --auto'
        })
      }
    )

    it('targets a named public mesh, which --auto would skip', () => {
      expect(resolvePublicMeshCommands({ mesh_name: 'lab-a' } as StatusPayload)).toEqual({
        serve: 'mesh-llm serve --discover=lab-a',
        client: 'mesh-llm client --discover=lab-a'
      })
      expect(resolveLiveTopNavData({ mesh_name: 'lab-a', publication_state: 'public' } as StatusPayload)).toMatchObject(
        {
          publicMeshCommands: { serve: 'mesh-llm serve --discover=lab-a' },
          topNavJoinCommands: [{ value: 'mesh-llm serve --discover=lab-a' }]
        }
      )
    })

    it('shell-quotes mesh names with spaces or quotes', () => {
      expect(resolvePublicMeshCommands({ mesh_name: "Bob's lab" } as StatusPayload).serve).toBe(
        "mesh-llm serve --discover='Bob'\\''s lab'"
      )
    })
  })
})
