import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ConfigurationPage as LiveConfigurationPage } from '@/features/configuration/pages/ConfigurationPage'
import {
  PLUGIN_ONLY_SCHEMA,
  STATUS_PAYLOAD,
  disabledPluginWebUi,
  featureFlagMocks,
  integrationsOnlyConfigurationData,
  invalidPluginWebUi,
  liveControlConfigData,
  nonePluginWebUi,
  pluginNotRunningWebUi,
  pluginOnlyConfigurationData,
  pluginOnlyMeshConfig,
  pluginQueryMocks,
  pluginSummary,
  readyPluginWebUi,
  render
} from './ConfigurationPage-test-support'
import type { RuntimeControlMeshConfig } from '@/features/configuration/api/config-adapter'
import { setOwnerControlCredential } from '@/features/configuration/api/owner-control-credential'
import * as configQueryModule from '@/features/configuration/api/use-config-query'
import { defaultQueryClient } from '@/lib/query/query-client'

vi.mock('@tanstack/react-router', () => ({
  useBlocker: (...args: unknown[]) => globalThis.__meshConfigurationPageTestGlobals.useBlocker(...args),
  useRouter: () => undefined
}))

vi.mock('@/lib/feature-flags', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/lib/feature-flags')>()

  return {
    ...actual,
    useBooleanFeatureFlag: vi.fn((path: string) =>
      globalThis.__meshConfigurationPageTestGlobals.useBooleanFeatureFlag(path)
    )
  }
})

vi.mock('@/features/plugins/api/plugin-web-ui', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/features/plugins/api/plugin-web-ui')>()

  return {
    ...actual,
    usePluginSummariesQuery: vi.fn((...args: unknown[]) =>
      globalThis.__meshConfigurationPageTestGlobals.usePluginSummariesQuery(...args)
    ),
    useSetPluginWebUiEnabledMutation: vi.fn((...args: unknown[]) =>
      globalThis.__meshConfigurationPageTestGlobals.useSetPluginWebUiEnabledMutation(...args)
    ),
    usePluginWebUiConfigQuery: vi.fn((pluginName: string, ...args: unknown[]) =>
      globalThis.__meshConfigurationPageTestGlobals.usePluginWebUiConfigQuery(pluginName, ...args)
    ),
    usePluginWebUiConfigMutation: vi.fn((pluginName: string, ...args: unknown[]) =>
      globalThis.__meshConfigurationPageTestGlobals.usePluginWebUiConfigMutation(pluginName, ...args)
    )
  }
})

vi.mock('@/features/plugins/web-ui/bundle-loader', () => ({
  importPluginUiBundle: (...args: unknown[]) =>
    globalThis.__meshConfigurationPageTestGlobals.importPluginUiBundle(...args),
  assertPluginUiRegistration: vi.fn(),
  assertPluginUiMountHandle: vi.fn()
}))

describe('ConfigurationPage plugin integrations', () => {
  it('waits for runtime schema before rendering live defaults', () => {
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: undefined,
      isError: false,
      isFetching: true,
      isPending: true,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: undefined,
        isError: false,
        isFetching: true,
        isPending: true,
        refetch: vi.fn()
      } as never,
      applyDefaults: vi.fn()
    })

    render(<LiveConfigurationPage enableNavigationBlocker={false} />, { dataMode: 'live' })

    expect(document.querySelector('[data-loading-ghost-shimmer]')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /model settings/i })).not.toBeInTheDocument()
    expect(screen.queryByText('Default slots / parallel requests')).not.toBeInTheDocument()

    useConfigQuerySpy.mockRestore()
  })

  it('renders and resets a live schema that exposes only plugin settings', async () => {
    const user = userEvent.setup()
    const config = pluginOnlyMeshConfig()
    const applyDefaults = vi.fn()
    featureFlagMocks.integrationsEnabled = true
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: pluginOnlyConfigurationData(config),
      isError: false,
      isFetching: false,
      isPending: false,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: {
          ...liveControlConfigData(),
          schema: PLUGIN_ONLY_SCHEMA,
          snapshot: {
            revision: 7,
            config
          }
        },
        isError: false,
        isFetching: false,
        isPending: false
      } as never,
      applyDefaults
    })

    render(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />, { dataMode: 'live' })

    expect(screen.getByRole('heading', { name: 'Configuration' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Plugin settings' })).toBeInTheDocument()
    expect(screen.queryByText(/no runtime configuration schema/i)).not.toBeInTheDocument()
    const pluginsTab = screen.getByRole('tab', { name: 'Plugins' })
    const saveButton = screen.getByRole('button', { name: /save config/i })
    const endpointInput = screen.getByRole('textbox', { name: 'Endpoint URL' })
    expect(endpointInput).toHaveValue('https://blackboard.local/v1')
    expect(pluginsTab).not.toHaveAttribute('data-tab-dirty')
    expect(saveButton).toBeDisabled()

    await user.clear(endpointInput)
    await user.type(endpointInput, 'https://blackboard.example/v2')

    expect(pluginsTab).toHaveAttribute('data-tab-dirty', 'true')
    expect(saveButton).toBeEnabled()

    await user.click(screen.getByRole('button', { name: /reset all/i }))

    expect(screen.getByRole('textbox', { name: 'Endpoint URL' })).toHaveValue('https://blackboard.local/v1')
    expect(pluginsTab).not.toHaveAttribute('data-tab-dirty')
    expect(saveButton).toBeDisabled()
    expect(applyDefaults).not.toHaveBeenCalled()

    useConfigQuerySpy.mockRestore()
  })

  it('shows the declared default of an unset plugin enum setting under its category heading', async () => {
    const user = userEvent.setup()
    const config = pluginOnlyMeshConfig()
    const schema = {
      ...PLUGIN_ONLY_SCHEMA,
      settings: [
        ...PLUGIN_ONLY_SCHEMA.settings,
        {
          ...PLUGIN_ONLY_SCHEMA.settings[0],
          canonical_path: 'plugin.blackboard.settings.share_standard_history',
          value_schema: { kind: 'enum', values: ['on', 'off'] },
          description: 'Share standard history.',
          presentation: {
            label: 'Share standard history',
            category_id: 'history',
            category_label: 'History',
            category_order: 20
          },
          default: 'on'
        }
      ]
    } satisfies typeof PLUGIN_ONLY_SCHEMA
    featureFlagMocks.integrationsEnabled = true
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: pluginOnlyConfigurationData(config, schema),
      isError: false,
      isFetching: false,
      isPending: false,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: { ...liveControlConfigData(), schema, snapshot: { revision: 7, config } },
        isError: false,
        isFetching: false,
        isPending: false
      } as never,
      applyDefaults: vi.fn()
    })

    render(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />, { dataMode: 'live' })

    const pluginsTab = screen.getByRole('tab', { name: 'Plugins' })
    const saveButton = screen.getByRole('button', { name: /save config/i })
    const historySection = screen.getByRole('region', { name: 'Blackboard · History' })
    expect(within(historySection).getByRole('radio', { name: 'on' })).toBeChecked()
    expect(pluginsTab).not.toHaveAttribute('data-tab-dirty')
    expect(saveButton).toBeDisabled()

    await user.click(within(historySection).getByRole('radio', { name: 'off' }))

    expect(pluginsTab).toHaveAttribute('data-tab-dirty', 'true')
    expect(saveButton).toBeEnabled()

    useConfigQuerySpy.mockRestore()
  })

  it('previews stored plugin values that equal the declared default or are blank, as Save keeps them', () => {
    const config = pluginOnlyMeshConfig()
    config.plugin![0].settings = { endpoint_url: '', share_standard_history: 'on' }
    const schema = {
      ...PLUGIN_ONLY_SCHEMA,
      settings: [
        ...PLUGIN_ONLY_SCHEMA.settings,
        {
          ...PLUGIN_ONLY_SCHEMA.settings[0],
          canonical_path: 'plugin.blackboard.settings.share_standard_history',
          value_schema: { kind: 'enum', values: ['on', 'off'] },
          presentation: { label: 'Share standard history' },
          default: 'on'
        }
      ]
    } satisfies typeof PLUGIN_ONLY_SCHEMA
    featureFlagMocks.integrationsEnabled = true
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: pluginOnlyConfigurationData(config, schema),
      isError: false,
      isFetching: false,
      isPending: false,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: { ...liveControlConfigData(), schema, snapshot: { revision: 7, config } },
        isError: false,
        isFetching: false,
        isPending: false
      } as never,
      applyDefaults: vi.fn()
    })

    render(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />, { dataMode: 'live' })

    const preview = screen.getByRole('textbox', { name: '[[plugin]] preview code' }) as HTMLTextAreaElement
    expect(preview.value).toContain('share_standard_history = "on"')
    expect(preview.value).toContain('endpoint_url = ""')

    useConfigQuerySpy.mockRestore()
  })

  it('preserves reset and dirty state for integrations-only compatibility payloads', async () => {
    const user = userEvent.setup()
    const config = pluginOnlyMeshConfig()
    featureFlagMocks.integrationsEnabled = true
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: integrationsOnlyConfigurationData(),
      isError: false,
      isFetching: false,
      isPending: false,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: {
          ...liveControlConfigData(),
          schema: PLUGIN_ONLY_SCHEMA,
          snapshot: {
            revision: 7,
            config
          }
        },
        isError: false,
        isFetching: false,
        isPending: false
      } as never,
      applyDefaults: vi.fn()
    })

    render(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />, { dataMode: 'live' })

    const pluginsTab = screen.getByRole('tab', { name: 'Plugins' })
    const saveButton = screen.getByRole('button', { name: /save config/i })
    const endpointInput = screen.getByRole('textbox', { name: 'Endpoint URL' })
    expect(endpointInput).toHaveValue('https://blackboard.local/v1')
    expect(pluginsTab).not.toHaveAttribute('data-tab-dirty')

    await user.clear(endpointInput)
    await user.type(endpointInput, 'https://blackboard.example/v2')
    expect(pluginsTab).toHaveAttribute('data-tab-dirty', 'true')
    expect(saveButton).toBeEnabled()

    await user.click(screen.getByRole('button', { name: /revert/i }))

    expect(screen.getByRole('textbox', { name: 'Endpoint URL' })).toHaveValue('https://blackboard.local/v1')
    expect(pluginsTab).not.toHaveAttribute('data-tab-dirty')
    expect(saveButton).toBeDisabled()

    useConfigQuerySpy.mockRestore()
  })

  it('projects ready plugin web UI metadata, toggle, config section, and schema settings into Plugins', async () => {
    const user = userEvent.setup()
    const config = pluginOnlyMeshConfig()
    featureFlagMocks.integrationsEnabled = true
    pluginQueryMocks.summaries = [
      pluginSummary('blackboard', readyPluginWebUi(), { description: 'Team scratchpad plugin' })
    ]
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: pluginOnlyConfigurationData(config),
      isError: false,
      isFetching: false,
      isPending: false,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: {
          ...liveControlConfigData(),
          schema: PLUGIN_ONLY_SCHEMA,
          snapshot: { revision: 7, config }
        },
        isError: false,
        isFetching: false,
        isPending: false
      } as never,
      applyDefaults: vi.fn()
    })

    render(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />, { dataMode: 'live' })

    expect(await screen.findByRole('heading', { name: 'blackboard' })).toBeInTheDocument()
    const settingsBannerHeading = screen.getByRole('heading', { name: 'Plugin settings' })
    const installedPluginsHeading = screen.getByRole('heading', { name: 'Installed plugins' })
    expect(
      settingsBannerHeading.compareDocumentPosition(installedPluginsHeading) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy()
    expect(screen.getByText('Team scratchpad plugin')).toBeInTheDocument()
    expect(screen.getByText('Process enabled')).toBeInTheDocument()
    expect(screen.getByText('running')).toBeInTheDocument()
    expect(screen.getByText('Web UI ready')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Settings' })).toBeInTheDocument()
    expect(await screen.findByText('Mounted blackboard settings')).toBeInTheDocument()
    expect(screen.getByText('https://blackboard.local/v1')).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Endpoint URL' })).toHaveValue('https://blackboard.local/v1')

    const toggle = screen.getByRole('switch', { name: 'blackboard web UI projection' })
    expect(toggle).toHaveAttribute('aria-checked', 'true')

    await user.click(toggle)

    expect(pluginQueryMocks.toggle).toHaveBeenCalledWith(false)
    await user.click(screen.getByRole('button', { name: 'Save retention' }))
    await waitFor(() =>
      expect(pluginQueryMocks.mutateConfig).toHaveBeenCalledWith('blackboard', {
        plugin: 'blackboard',
        settings: { retention_days: 45 }
      })
    )
    expect(await screen.findByText('Plugin settings saved.')).toBeInTheDocument()
    expect(pluginQueryMocks.importBundle).toHaveBeenCalledWith(
      'http://localhost:3000/api/plugins/blackboard/web-ui/assets/settings.js'
    )
    expect(pluginQueryMocks.mountConfig).toHaveBeenCalledTimes(1)

    useConfigQuerySpy.mockRestore()
  })

  it('keeps failure and nondeclaring plugin web UI states visible without mounting config sections', async () => {
    const config = pluginOnlyMeshConfig()
    featureFlagMocks.integrationsEnabled = true
    pluginQueryMocks.summaries = [
      pluginSummary('disabled-ui', disabledPluginWebUi()),
      pluginSummary('invalid-ui', invalidPluginWebUi()),
      pluginSummary('stopped-ui', pluginNotRunningWebUi()),
      {
        ...pluginSummary('legacy-plugin', nonePluginWebUi()),
        manifest: {
          openai_exchange_body_access_requested: true,
          openai_exchange_status: 'not_granted'
        }
      },
      pluginSummary('other-parent', readyPluginWebUi({ parent_tab: 'advanced' }))
    ]
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: pluginOnlyConfigurationData(config),
      isError: false,
      isFetching: false,
      isPending: false,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: {
          ...liveControlConfigData(),
          schema: PLUGIN_ONLY_SCHEMA,
          snapshot: { revision: 7, config }
        },
        isError: false,
        isFetching: false,
        isPending: false
      } as never,
      applyDefaults: vi.fn()
    })

    render(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />, { dataMode: 'live' })

    for (const name of ['disabled-ui', 'invalid-ui', 'stopped-ui', 'legacy-plugin', 'other-parent']) {
      expect(screen.getByRole('heading', { name })).toBeInTheDocument()
    }
    expect(screen.getByText('web UI disabled by configuration')).toBeInTheDocument()
    expect(screen.getByText('bundle missing')).toBeInTheDocument()
    expect(screen.getByText(/This plugin requests prompt or response body access/)).toBeInTheDocument()
    expect(screen.getByText('Observation: not granted')).toBeInTheDocument()
    expect(screen.getByText('plugin process unavailable')).toBeInTheDocument()
    expect(screen.getByText('Web UI not declared')).toBeInTheDocument()
    expect(screen.queryByRole('switch', { name: 'legacy-plugin web UI projection' })).not.toBeInTheDocument()
    expect(screen.queryByText('Mounted disabled-ui settings')).not.toBeInTheDocument()
    expect(screen.queryByText('Mounted other-parent settings')).not.toBeInTheDocument()
    expect(pluginQueryMocks.importBundle).not.toHaveBeenCalled()

    useConfigQuerySpy.mockRestore()
  })

  it('unmounts plugin config sections on disable, tab change, and teardown', async () => {
    const user = userEvent.setup()
    const config = pluginOnlyMeshConfig()
    featureFlagMocks.integrationsEnabled = true
    pluginQueryMocks.summaries = [pluginSummary('blackboard', readyPluginWebUi())]
    const useConfigQuerySpy = vi.spyOn(configQueryModule, 'useConfigQuery').mockReturnValue({
      data: pluginOnlyConfigurationData(config),
      isError: false,
      isFetching: false,
      isPending: false,
      statusQuery: { refetch: vi.fn() } as never,
      modelsQuery: { refetch: vi.fn() } as never,
      controlConfigQuery: {
        data: {
          ...liveControlConfigData(),
          schema: PLUGIN_ONLY_SCHEMA,
          snapshot: { revision: 7, config }
        },
        isError: false,
        isFetching: false,
        isPending: false
      } as never,
      applyDefaults: vi.fn()
    })
    const { rerender, unmount } = render(
      <LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />,
      {
        dataMode: 'live'
      }
    )

    expect(await screen.findByText('Mounted blackboard settings')).toBeInTheDocument()

    pluginQueryMocks.summaries = [pluginSummary('blackboard', disabledPluginWebUi())]
    rerender(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />)

    await waitFor(() => expect(screen.queryByText('Mounted blackboard settings')).not.toBeInTheDocument())
    expect(pluginQueryMocks.unmountConfig).toHaveBeenCalledTimes(1)

    pluginQueryMocks.summaries = [pluginSummary('blackboard', readyPluginWebUi())]
    rerender(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />)
    expect(await screen.findByText('Mounted blackboard settings')).toBeInTheDocument()

    await user.click(screen.getByRole('tab', { name: 'Models' }))
    await waitFor(() => expect(pluginQueryMocks.unmountConfig).toHaveBeenCalledTimes(2))

    await user.click(screen.getByRole('tab', { name: 'Plugins' }))
    expect(await screen.findByText('Mounted blackboard settings')).toBeInTheDocument()
    unmount()

    expect(pluginQueryMocks.unmountConfig).toHaveBeenCalledTimes(3)
    useConfigQuerySpy.mockRestore()
  })
})

describe('ConfigurationPage draft while another owner changes the config', () => {
  const switchSetting = (canonical_path: string, label: string) => ({
    ...PLUGIN_ONLY_SCHEMA.settings[0],
    canonical_path,
    value_schema: { kind: 'boolean' as const },
    presentation: { label, category_id: 'plugin-host', category_label: 'Plugin Host', control_hint: 'toggle' }
  })
  const schema = {
    ...PLUGIN_ONLY_SCHEMA,
    settings: [
      ...PLUGIN_ONLY_SCHEMA.settings,
      switchSetting('plugin.<plugin-name>.enabled', 'Enabled'),
      switchSetting('plugin.<plugin-name>.openai_exchange_grant.request_body', 'Request Body')
    ]
  } satisfies typeof PLUGIN_ONLY_SCHEMA

  function blackboard(endpoint_url: string, enabled = true, request_body = true): RuntimeControlMeshConfig {
    return {
      version: 1,
      plugin: [{ name: 'blackboard', enabled, openai_exchange_grant: { request_body }, settings: { endpoint_url } }]
    }
  }

  // Like the real host, it refuses a save that wasn't made from its current revision.
  function startHost() {
    type ApplyBody = { expected_revision: number; config: RuntimeControlMeshConfig }
    const host = { config: blackboard('https://old.test'), revision: 7, reads: 0, mayRead: Promise.resolve() }
    const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status })
    const answers: Record<string, (body: ApplyBody) => Response | Promise<Response>> = {
      '/api/status': () => json(STATUS_PAYLOAD),
      '/api/models': () => json({ mesh_models: [] }),
      '/api/runtime/control-bootstrap': () => json({ ...liveControlConfigData().bootstrap }),
      '/api/runtime/config-schema': () => json(schema),
      '/api/runtime/config-control-state': () => json({ settings: {} }),
      '/api/runtime/control/get-config': async () => {
        await host.mayRead
        host.reads += 1
        return json({ snapshot: { revision: host.revision, config: host.config } })
      },
      '/api/runtime/control/apply-config': ({ expected_revision, config }) => {
        if (expected_revision !== host.revision) return json({ error: { message: 'revision conflict' } }, 409)
        changeOnHost(config)
        return json({ success: true, current_revision: host.revision, config_hash: '', apply_mode: 'staged' })
      }
    }
    const changeOnHost = (config: RuntimeControlMeshConfig) =>
      Object.assign(host, { config, revision: host.revision + 1 })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => answers[url](JSON.parse(String(init?.body ?? '{}'))))
    )
    return { host, changeOnHost }
  }

  async function openPluginsTab() {
    vi.useFakeTimers({ toFake: ['Date'] })
    featureFlagMocks.integrationsEnabled = true
    setOwnerControlCredential('unit-owner-token')
    defaultQueryClient.clear()
    render(<LiveConfigurationPage enableNavigationBlocker={false} initialTab="plugins" />, { dataMode: 'live' })
    await screen.findByRole('textbox', { name: 'Endpoint URL' })
    return userEvent.setup()
  }

  async function typeEndpoint(user: ReturnType<typeof userEvent.setup>, value: string) {
    await user.clear(screen.getByRole('textbox', { name: 'Endpoint URL' }))
    await user.type(screen.getByRole('textbox', { name: 'Endpoint URL' }), value)
  }

  // The console reads the config again when the browser is back online after more than 30 seconds.
  async function reconnect(host: { reads: number }) {
    const reads = host.reads
    vi.setSystemTime(Date.now() + 31_000)
    await act(async () => {
      window.dispatchEvent(new Event('offline'))
      window.dispatchEvent(new Event('online'))
    })
    await waitFor(() => expect(host.reads).toBe(reads + 1))
    await waitFor(() => expect(defaultQueryClient.isFetching()).toBe(0))
  }

  const saveButton = () => screen.getByRole('button', { name: /save config/i })

  afterEach(() => {
    setOwnerControlCredential(null)
    defaultQueryClient.clear()
    vi.unstubAllGlobals()
  })

  it.each([
    ['permission', blackboard('https://old.test', true, false)],
    ['enabled switch', blackboard('https://old.test', false, true)]
  ])('does not switch a withdrawn %s on again when another setting is saved', async (_name, withdrawn) => {
    const { host, changeOnHost } = startHost()
    const user = await openPluginsTab()
    await typeEndpoint(user, 'https://new.test')

    changeOnHost(withdrawn)
    await reconnect(host)
    await user.click(saveButton())

    expect(await screen.findByText(/Config was not saved.*revision conflict/)).toBeInTheDocument()
    expect(host.config).toEqual(withdrawn)

    // Reverting loads what the other owner saved. A new edit can then be saved.
    await user.click(screen.getByRole('button', { name: 'Revert' }))
    await typeEndpoint(user, 'https://new.test')
    await user.click(saveButton())

    await waitFor(() => expect(host.revision).toBe(9))
    expect(host.config.plugin).toEqual([{ ...withdrawn.plugin?.[0], settings: { endpoint_url: 'https://new.test' } }])
  })

  it('saves after a refresh that brought no change', async () => {
    const { host } = startHost()
    const user = await openPluginsTab()
    await typeEndpoint(user, 'https://new.test')

    await reconnect(host)
    await user.click(saveButton())

    await waitFor(() => expect(host.config).toEqual(blackboard('https://new.test')))
  })

  it.each([
    ['is saved next', false],
    ['is refused if another owner saved in between', true]
  ])('an edit made while a save is running %s', async (_name, changedInBetween) => {
    const { host, changeOnHost } = startHost()
    const user = await openPluginsTab()
    await typeEndpoint(user, 'https://first.test')
    let read = () => {}
    host.mayRead = new Promise((resolve) => (read = resolve))
    await user.click(saveButton())
    await waitFor(() => expect(host.revision).toBe(8))

    await typeEndpoint(user, 'https://second.test')
    const withdrawn = blackboard('https://first.test', true, false)
    if (changedInBetween) changeOnHost(withdrawn)
    read()
    await user.click(await screen.findByRole('button', { name: 'Save config' }))

    if (changedInBetween) expect(await screen.findByText(/revision conflict/)).toBeInTheDocument()
    await waitFor(() => expect(host.config).toEqual(changedInBetween ? withdrawn : blackboard('https://second.test')))
  })
})
