import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { MeshPluginUiConfigMountContext } from '@/features/plugins/web-ui/host-contract'
import type { PluginSummaryRaw } from '@/lib/api/plugin-types'
import { FeatureFlagProvider } from '@/lib/feature-flags'

const importBundle = vi.hoisted(() => vi.fn())

vi.mock('@/features/plugins/web-ui/bundle-loader', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/features/plugins/web-ui/bundle-loader')>()),
  importPluginUiBundle: importBundle
}))

import { renderInConsoleRouter } from '@/features/plugins/web-ui/console-routes.test-support'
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
    importBundle.mockReset()
  })

  it('navigates for a section without reloading the console', async () => {
    let navigation: MeshPluginUiConfigMountContext['host']['navigation'] | undefined
    importBundle.mockResolvedValue({
      registerMeshPluginUi: () => ({
        pages: {},
        configSections: {
          prefs: ({ host }: MeshPluginUiConfigMountContext) => {
            navigation = host.navigation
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

    const assign = vi.fn()
    vi.stubGlobal('location', { ...window.location, assign })

    const router = renderInConsoleRouter(
      <FeatureFlagProvider>
        <QueryClientProvider client={queryClient}>
          <PluginConfigSectionMount
            pluginName="notes"
            section={{ id: 'prefs', title: 'Preferences', bundle_id: 'main', entry_script: 'prefs.js' }}
            webUi={webUi}
          />
        </QueryClientProvider>
      </FeatureFlagProvider>
    )
    await waitFor(() => expect(navigation).toBeDefined())

    navigation?.navigateTo('/configuration/plugins?focus=abc#top')
    await waitFor(() => expect(router.history.location.href).toBe('/configuration/plugins?focus=abc#top'))
    navigation?.openPluginPage('overview')
    await waitFor(() => expect(router.history.location.pathname).toBe('/plugins/notes/overview'))
    expect(assign).not.toHaveBeenCalled()
  })
})
