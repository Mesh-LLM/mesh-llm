import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { MeshPluginUiConfigMountContext } from '@/features/plugins/web-ui/host-contract'
import type { PluginSummaryRaw } from '@/lib/api/plugin-types'

const navigateInConsole = vi.hoisted(() => vi.fn())
const importBundle = vi.hoisted(() => vi.fn())

vi.mock('@/features/plugins/web-ui/in-console-navigation', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/features/plugins/web-ui/in-console-navigation')>()),
  navigateInConsole
}))

vi.mock('@/features/plugins/web-ui/bundle-loader', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/features/plugins/web-ui/bundle-loader')>()),
  importPluginUiBundle: importBundle
}))

import { PluginConfigSectionMount } from '@/features/configuration/components/PluginConfigSectionMount'

const webUi: PluginSummaryRaw['web_ui'] = {
  state: 'ready',
  declared: true,
  enabled: true,
  available: true,
  primary_tab_enabled: false,
  asset_base_url: '/api/plugins/notes/web-ui/assets/'
}

describe('PluginConfigSectionMount', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    navigateInConsole.mockReset()
    importBundle.mockReset()
  })

  it('navigates for a section without reloading the console', async () => {
    importBundle.mockResolvedValue({
      registerMeshPluginUi: () => ({
        pages: {},
        configSections: {
          prefs: ({ host }: MeshPluginUiConfigMountContext) => {
            host.navigation.navigateTo('/configuration/plugins')
            host.navigation.openPluginPage('overview')
            return { unmount: () => undefined }
          }
        }
      })
    })
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    queryClient.setQueryData(['plugins', 'web-ui-config', 'notes'], { plugin: 'notes', settings: {} })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ plugin: 'notes', settings: {} }), { status: 200 }))
    )

    render(
      <QueryClientProvider client={queryClient}>
        <PluginConfigSectionMount
          pluginName="notes"
          section={{ id: 'prefs', title: 'Preferences', bundle_id: 'main', entry_script: 'prefs.js' }}
          webUi={webUi}
        />
      </QueryClientProvider>
    )

    await waitFor(() => expect(navigateInConsole).toHaveBeenCalledTimes(2))
    expect(navigateInConsole.mock.calls.map(([, path]) => path)).toEqual([
      '/configuration/plugins',
      '/plugins/notes/overview'
    ])
  })
})
