import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TopNav } from '@/features/shell/components/TopNav'
import { DataModeProvider } from '@/lib/data-mode'
import { env } from '@/lib/env'
import type { DataMode } from '@/lib/data-mode'

function installClipboard(writeText: (text: string) => Promise<void>) {
  Object.defineProperty(navigator, 'clipboard', {
    configurable: true,
    value: { writeText }
  })
}

function installPointerCaptureShim() {
  Object.defineProperty(HTMLElement.prototype, 'hasPointerCapture', {
    configurable: true,
    value: () => false
  })
  Object.defineProperty(HTMLElement.prototype, 'setPointerCapture', {
    configurable: true,
    value: () => undefined
  })
  Object.defineProperty(HTMLElement.prototype, 'releasePointerCapture', {
    configurable: true,
    value: () => undefined
  })
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', {
    configurable: true,
    value: () => undefined
  })
}

function renderTopNav(overrides: Partial<React.ComponentProps<typeof TopNav>> = {}, dataMode: DataMode = 'harness') {
  const topNav = (
    <TopNav
      apiUrl="http://127.0.0.1:9337/v1"
      onTabChange={vi.fn()}
      onThemeChange={vi.fn()}
      onTogglePreferences={vi.fn()}
      tab="network"
      theme="auto"
      version="0.64.0"
      {...overrides}
    />
  )

  return render(
    <DataModeProvider initialMode={dataMode} persist={false}>
      {topNav}
    </DataModeProvider>
  )
}

function getApiTargetDot() {
  const apiButton = screen.getByRole('button', { name: 'API target instructions' })
  const dot = apiButton.querySelector('span[aria-hidden="true"]')
  if (!(dot instanceof HTMLElement)) throw new Error('API target liveness dot was not rendered')
  return dot
}

async function waitForHoverDelay() {
  await new Promise((resolve) => window.setTimeout(resolve, 220))
}

describe('TopNav', () => {
  beforeEach(() => {
    env.isDevelopment = true
    installPointerCaptureShim()
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllEnvs()
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined })
  })

  it('includes Logs in primary navigation and marks its route selected', () => {
    renderTopNav({ tab: 'logs', tabHrefs: { logs: '/logs?provider=reserve-a' } })

    const logsLink = screen
      .getAllByRole('link', { name: 'Logs' })
      .find((link) => link.getAttribute('href') === '/logs?provider=reserve-a')
    if (!logsLink) throw new Error('Logs link was not rendered')
    expect(logsLink).toHaveAttribute('href', '/logs?provider=reserve-a')
    expect(logsLink).toHaveAttribute('aria-current', 'page')
  })

  it('opens API instructions and keeps copy state scoped to the clicked row', async () => {
    const user = userEvent.setup()
    const writeText = vi.fn<(text: string) => Promise<void>>().mockResolvedValue(undefined)
    installClipboard(writeText)

    renderTopNav()

    const apiButton = screen.getByRole('button', { name: 'API target instructions' })

    await user.hover(apiButton)
    await waitForHoverDelay()
    expect(screen.queryByRole('heading', { name: 'API access' })).not.toBeInTheDocument()

    await user.click(apiButton)

    expect(await screen.findByRole('heading', { name: 'API access' })).toBeInTheDocument()
    const apiDescription = screen.getByText(
      'The app is not using live backend data right now. The configured endpoint is still available below.'
    )
    expect(apiDescription).toHaveClass('max-w-none')
    expect(apiDescription).not.toHaveClass('max-w-[44ch]')

    const endpointCopyButton = screen.getByLabelText('Copy API endpoint')
    const commandCopyButton = screen.getByLabelText('Copy List models command')

    const activeDataSourceValue = screen
      .getAllByText('test harness')
      .find((element) => element.classList.contains('break-words'))
    expect(activeDataSourceValue).toHaveClass('break-words')
    expect(activeDataSourceValue).not.toHaveClass('break-all')
    expect(screen.getByText('http://127.0.0.1:9337/v1')).toHaveClass('break-words')
    expect(screen.getByText('curl http://127.0.0.1:9337/v1/models')).toHaveClass('break-words')

    await user.click(endpointCopyButton)

    expect(writeText).toHaveBeenCalledWith('http://127.0.0.1:9337/v1')
    expect(endpointCopyButton).toHaveTextContent('Copied')
    expect(commandCopyButton).toHaveTextContent('Copy')
  })

  it('colours the API target dot when the live API is reachable', () => {
    renderTopNav({ apiTargetLiveness: 'live' }, 'live')
    expect(getApiTargetDot()).toHaveClass('bg-good')
  })

  it('colours the API target dot when the live API is unavailable', () => {
    renderTopNav({ apiTargetLiveness: 'unavailable' }, 'live')
    expect(getApiTargetDot()).toHaveClass('bg-bad')
  })

  it('opens join instructions and copies the selected join command', async () => {
    const user = userEvent.setup()
    const writeText = vi.fn<(text: string) => Promise<void>>().mockResolvedValue(undefined)
    installClipboard(writeText)

    renderTopNav()

    const joinButton = screen.getByRole('button', { name: 'Mesh join and invite instructions' })

    await user.hover(joinButton)
    await waitForHoverDelay()
    expect(screen.queryByRole('heading', { name: 'Join or invite' })).not.toBeInTheDocument()

    await user.click(joinButton)

    expect(await screen.findByRole('heading', { name: 'Join or invite' })).toBeInTheDocument()
    const joinDescription = screen.getByText(
      'Keep the common join flows close when you need to add a node, client, or agent quickly.'
    )
    expect(joinDescription).toHaveClass('max-w-none')
    expect(joinDescription).not.toHaveClass('max-w-[44ch]')

    expect(screen.getByText('<mesh-invite-token>')).toHaveClass('whitespace-nowrap')

    expect(screen.getByText('mesh-llm --auto --join <mesh-invite-token>')).toHaveClass('break-words')
    expect(screen.getByText('mesh-llm client --join <mesh-invite-token>')).toHaveClass('break-words')

    const clientCopyButton = screen.getByLabelText('Copy Client-only join command')
    await user.click(clientCopyButton)

    expect(writeText).toHaveBeenCalledWith('mesh-llm client --join <mesh-invite-token>')
    expect(clientCopyButton).toHaveTextContent('Copied')
  })

  it('closes click-triggered API and join instructions when their buttons are clicked again', async () => {
    const user = userEvent.setup()

    renderTopNav()

    const apiButton = screen.getByRole('button', { name: 'API target instructions' })
    await user.click(apiButton)
    expect(await screen.findByRole('heading', { name: 'API access' })).toBeInTheDocument()

    await user.click(apiButton)
    expect(screen.queryByRole('heading', { name: 'API access' })).not.toBeInTheDocument()

    const joinButton = screen.getByRole('button', { name: 'Mesh join and invite instructions' })
    await user.click(joinButton)
    expect(await screen.findByRole('heading', { name: 'Join or invite' })).toBeInTheDocument()

    await user.click(joinButton)
    expect(screen.queryByRole('heading', { name: 'Join or invite' })).not.toBeInTheDocument()
  })

  it('renders live status-backed API and invite rows without placeholder tokens', async () => {
    const user = userEvent.setup()
    const writeText = vi.fn<(text: string) => Promise<void>>().mockResolvedValue(undefined)
    installClipboard(writeText)

    renderTopNav({
      apiUrl: 'http://mesh.local:9337/v1',
      apiAccessLinks: [
        { href: 'https://meshllm.cloud/docs/', label: 'Docs' },
        { href: 'https://meshllm.cloud/#install', label: 'Install' }
      ],
      joinCommands: [
        {
          label: 'Invite token',
          value: 'invite-token-123',
          hint: 'Use the issued live token from /api/status.',
          noWrapValue: true
        },
        {
          label: 'Auto join and serve command',
          value: 'mesh-llm --auto --join invite-token-123',
          prefix: '$'
        },
        {
          label: 'Client-only join command',
          value: 'mesh-llm client --join invite-token-123',
          prefix: '$'
        }
      ],
      joinLinks: [
        { href: 'https://meshllm.cloud/', label: 'Setup' },
        { href: 'https://meshllm.cloud/#install', label: 'Install' },
        { href: 'https://meshllm.cloud/#blackboard', label: 'Blackboard' }
      ]
    })

    await user.click(screen.getByRole('button', { name: 'API target instructions' }))
    expect(screen.getByText('http://mesh.local:9337/v1')).toBeInTheDocument()
    expect(screen.getByText('curl http://mesh.local:9337/v1/models')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Mesh join and invite instructions' }))
    expect(screen.getByText('invite-token-123')).toHaveClass('whitespace-nowrap')
    expect(screen.queryByText('<mesh-invite-token>')).not.toBeInTheDocument()
    expect(screen.getByText('mesh-llm --auto --join invite-token-123')).toHaveClass('break-words')
    expect(screen.getByText('mesh-llm client --join invite-token-123')).toHaveClass('break-words')
  })

  it('shows unavailable invite rows and disables copying when live status has no token', async () => {
    const user = userEvent.setup()

    renderTopNav({
      apiUrl: 'http://mesh.local:9337/v1',
      joinCommands: [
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
    })

    await user.click(screen.getByRole('button', { name: 'Mesh join and invite instructions' }))

    expect(screen.getByText('Invite token unavailable')).toHaveClass('text-fg-faint')
    expect(screen.getByText('Auto join command unavailable')).toHaveClass('text-fg-faint')
    expect(screen.getByText('Client-only join command unavailable')).toHaveClass('text-fg-faint')
    expect(screen.queryByText('<mesh-invite-token>')).not.toBeInTheDocument()

    expect(screen.getByRole('button', { name: 'Copy Invite token' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Copy Auto join and serve command' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Copy Client-only join command' })).toBeDisabled()
    expect(screen.queryByRole('button', { name: 'Copy Blackboard skill command' })).not.toBeInTheDocument()
  })

  it('shows the playground trigger only when the dev flag is enabled', async () => {
    const user = userEvent.setup()
    const onOpenDeveloperPlayground = vi.fn()

    const { rerender } = renderTopNav({
      showDeveloperPlayground: false,
      onOpenDeveloperPlayground: undefined
    })

    expect(screen.queryByRole('button', { name: 'Open developer playground' })).not.toBeInTheDocument()

    rerender(
      <TopNav
        apiUrl="http://127.0.0.1:9337/v1"
        onOpenDeveloperPlayground={onOpenDeveloperPlayground}
        onTabChange={vi.fn()}
        onThemeChange={vi.fn()}
        onTogglePreferences={vi.fn()}
        showDeveloperPlayground
        tab={null}
        theme="auto"
        version="0.64.0"
      />
    )

    await user.click(screen.getByRole('button', { name: 'Open developer playground' }))
    expect(onOpenDeveloperPlayground).toHaveBeenCalledTimes(1)
  })

  it('hides development-only navigation controls outside dev mode', async () => {
    env.isDevelopment = false
    const user = userEvent.setup()

    renderTopNav({ onOpenDeveloperPlayground: vi.fn(), showDeveloperPlayground: true })

    expect(screen.queryByRole('button', { name: 'Open developer playground' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Open interface preferences' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Open navigation actions' }))

    expect(screen.queryByRole('button', { name: /Playground/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Preferences/ })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /API access/ }))
    expect(screen.queryByText(/Tweaks/)).not.toBeInTheDocument()
  })

  it('uses route-provided hrefs for primary tabs without changing click handling', async () => {
    const user = userEvent.setup()
    const onTabChange = vi.fn()

    renderTopNav({ onTabChange, tabHrefs: { reserves: '/reserves', configuration: '/configuration/toml-review' } })

    const reservesTab = screen.getByRole('link', { name: 'Reserves' })
    expect(reservesTab).toHaveAttribute('href', '/reserves')

    const configurationTab = screen.getByRole('link', { name: 'Configuration' })
    expect(configurationTab).toHaveAttribute('href', '/configuration/toml-review')

    await user.click(configurationTab)

    expect(onTabChange).toHaveBeenCalledWith('configuration')
  })

  it('renders a single auxiliary plugin page as a direct navigation item', async () => {
    const user = userEvent.setup()
    const onPluginPageChange = vi.fn()

    renderTopNav({
      onPluginPageChange,
      pluginNavItems: [
        {
          pluginName: 'blackboard',
          pageId: 'dashboard',
          label: 'Blackboard dashboard',
          href: '/plugins/blackboard/dashboard',
          active: true
        }
      ]
    })

    expect(screen.getByRole('link', { name: 'Network' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Chat' })).toBeInTheDocument()

    const pluginLink = screen.getByRole('link', { name: 'Blackboard dashboard' })
    expect(pluginLink).toHaveAttribute('href', '/plugins/blackboard/dashboard')
    expect(pluginLink).toHaveAttribute('aria-current', 'page')

    await user.click(pluginLink)

    expect(onPluginPageChange).toHaveBeenCalledWith({
      pluginName: 'blackboard',
      pageId: 'dashboard',
      label: 'Blackboard dashboard',
      href: '/plugins/blackboard/dashboard',
      active: true
    })
  })

  it('renders a promoted plugin page as a primary tab alongside Network and Chat', async () => {
    const user = userEvent.setup()
    const onPluginPageChange = vi.fn()

    renderTopNav({
      onPluginPageChange,
      primaryPluginTabs: [
        {
          pluginName: 'blackboard',
          pageId: 'dashboard',
          label: 'Blackboard dashboard',
          href: '/plugins/blackboard/dashboard',
          active: true
        }
      ]
    })

    expect(screen.getByRole('link', { name: 'Network' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Chat' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Plugin pages' })).not.toBeInTheDocument()

    const primaryPluginLink = screen.getByRole('link', { name: 'Blackboard dashboard' })
    expect(primaryPluginLink).toHaveAttribute('href', '/plugins/blackboard/dashboard')
    expect(primaryPluginLink).toHaveAttribute('aria-current', 'page')

    await user.click(primaryPluginLink)

    expect(onPluginPageChange).toHaveBeenCalledWith({
      pluginName: 'blackboard',
      pageId: 'dashboard',
      label: 'Blackboard dashboard',
      href: '/plugins/blackboard/dashboard',
      active: true
    })
  })

  it('keeps a promoted primary plugin tab separate from the auxiliary plugin menu', async () => {
    const user = userEvent.setup()

    renderTopNav({
      primaryPluginTabs: [
        {
          pluginName: 'blackboard',
          pageId: 'dashboard',
          label: 'Blackboard dashboard',
          href: '/plugins/blackboard/dashboard'
        }
      ],
      pluginNavItems: [
        { pluginName: 'notes', pageId: 'notes', label: 'Notes', href: '/plugins/notes/notes' },
        { pluginName: 'docs', pageId: 'docs', label: 'Docs', href: '/plugins/docs/docs' }
      ]
    })

    expect(screen.getByRole('link', { name: 'Blackboard dashboard' })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Plugin pages' }))

    const pluginMenu = within(await screen.findByRole('navigation', { name: 'Plugin pages' }))

    expect(await pluginMenu.findByRole('link', { name: /Notes/ })).toBeInTheDocument()
    expect(pluginMenu.getByRole('link', { name: /Docs/ })).toBeInTheDocument()
    expect(pluginMenu.queryByRole('link', { name: /Blackboard dashboard/ })).not.toBeInTheDocument()
  })

  it('groups multiple plugin pages in the auxiliary navigation menu', async () => {
    const user = userEvent.setup()

    renderTopNav({
      pluginNavItems: [
        {
          pluginName: 'blackboard',
          pageId: 'dashboard',
          label: 'Blackboard dashboard',
          href: '/plugins/blackboard/dashboard'
        },
        {
          pluginName: 'notes',
          pageId: 'notes',
          label: 'Notes',
          href: '/plugins/notes/notes'
        }
      ]
    })

    await user.click(screen.getByRole('button', { name: 'Plugin pages' }))

    expect(await screen.findByRole('link', { name: /Blackboard dashboard/ })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Notes/ })).toBeInTheDocument()
  })

  it('selects auto, dark, and light from the nav theme menu', async () => {
    const user = userEvent.setup()
    const onThemeChange = vi.fn()

    renderTopNav({ onThemeChange, theme: 'auto' })

    await user.click(screen.getByRole('combobox', { name: 'Theme: Auto' }))
    await user.click(await screen.findByRole('option', { name: 'Dark' }))

    expect(onThemeChange).toHaveBeenCalledWith('dark')
  })

  it('selects primary routes from compact icon buttons', async () => {
    const user = userEvent.setup()
    const onTabChange = vi.fn()

    renderTopNav({ onTabChange })

    const networkButton = screen.getByRole('button', { name: 'Network' })
    const reservesButton = screen.getByRole('button', { name: 'Reserves' })
    const chatButton = screen.getByRole('button', { name: 'Chat' })

    expect(networkButton).toHaveClass('ui-control-primary')
    expect(reservesButton).toHaveClass('ui-control-primary')
    expect(chatButton).toHaveClass('ui-control-primary')

    await user.click(reservesButton)

    expect(onTabChange).toHaveBeenCalledWith('reserves')
  })

  it('opens compact navigation actions without a heading and dismisses terminal actions', async () => {
    const user = userEvent.setup()
    const onOpenDeveloperPlayground = vi.fn()
    const onThemeChange = vi.fn()
    const onTogglePreferences = vi.fn()

    renderTopNav({ onOpenDeveloperPlayground, onThemeChange, onTogglePreferences, showDeveloperPlayground: true })

    await user.click(screen.getByRole('button', { name: 'Open navigation actions' }))

    expect(await screen.findByRole('dialog', { name: 'Navigation actions' })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Quick actions' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /API access/ }))
    expect(screen.getByLabelText('Copy API endpoint')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Theme: Dark' }))
    expect(onThemeChange).toHaveBeenCalledWith('dark')

    await user.click(screen.getByRole('button', { name: /Playground/ }))
    expect(onOpenDeveloperPlayground).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('dialog', { name: 'Navigation actions' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Open navigation actions' }))
    await user.click(screen.getByRole('button', { name: /Preferences/ }))
    expect(onTogglePreferences).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('dialog', { name: 'Navigation actions' })).not.toBeInTheDocument()
  })

  it('replaces API access with a public mesh connect bar for a hosted public Console', async () => {
    const user = userEvent.setup()
    const writeText = vi.fn<(text: string) => Promise<void>>().mockResolvedValue(undefined)
    installClipboard(writeText)

    renderTopNav({ apiAccess: 'connect-public-mesh' }, 'live')

    expect(screen.queryByRole('button', { name: 'API target instructions' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Open API instructions' })).not.toBeInTheDocument()

    const bar = screen.getByRole('region', { name: 'Connect to the public mesh' })
    expect(within(bar).getByText('Connect your compute to the public mesh')).toBeInTheDocument()
    expect(within(bar).getByText('http://127.0.0.1:9337/v1')).toBeInTheDocument()

    const serveCopy = within(bar).getByRole('button', { name: 'Copy public mesh serve command' })
    await user.click(serveCopy)
    expect(writeText).toHaveBeenCalledWith('mesh-llm serve --auto')
    expect(serveCopy).toHaveTextContent('Copied')

    const clientCopy = within(bar).getByRole('button', { name: 'Copy public mesh client command' })
    await user.click(clientCopy)
    expect(writeText).toHaveBeenCalledWith('mesh-llm client --auto')
    expect(within(bar).getByText('Copied mesh-llm client --auto')).toHaveAttribute('role', 'status')

    await user.click(screen.getByRole('button', { name: 'Open navigation actions' }))
    const menu = await screen.findByRole('dialog', { name: 'Navigation actions' })
    expect(within(menu).queryByRole('button', { name: /API access/ })).not.toBeInTheDocument()
    expect(within(menu).getByRole('button', { name: /Join mesh/ })).toBeInTheDocument()
  })

  it('shows neither API access nor the connect bar when access is none', async () => {
    const user = userEvent.setup()
    renderTopNav({ apiAccess: 'none' }, 'live')

    expect(screen.queryByRole('button', { name: 'API target instructions' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Open API instructions' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Connect to the public mesh' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Open navigation actions' }))
    const menu = await screen.findByRole('dialog', { name: 'Navigation actions' })
    expect(within(menu).queryByRole('button', { name: /API access/ })).not.toBeInTheDocument()
  })

  it('keeps API access and omits the connect bar when the endpoint is reachable', () => {
    renderTopNav({}, 'live')

    expect(screen.getByRole('button', { name: 'API target instructions' })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Connect to the public mesh' })).not.toBeInTheDocument()
  })

  it('hides disabled primary tabs while keeping enabled tabs available', () => {
    renderTopNav({ enabledTabs: { reserves: false, configuration: false, logs: false } })

    expect(screen.getByRole('link', { name: 'Network' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Chat' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Reserves' })).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Logs' })).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Configuration' })).not.toBeInTheDocument()
  })

  it('preserves basepath-aware hrefs for native link behavior', () => {
    const onTabChange = vi.fn()

    renderTopNav({
      onTabChange,
      tabHrefs: {
        network: '/mesh/llm/ui-preview/',
        reserves: '/mesh/llm/ui-preview/reserves',
        chat: '/mesh/llm/ui-preview/chat',
        configuration: '/mesh/llm/ui-preview/configuration/toml-review'
      }
    })

    expect(screen.getByRole('link', { name: 'Network' })).toHaveAttribute('href', '/mesh/llm/ui-preview/')
    expect(screen.getByRole('link', { name: 'Reserves' })).toHaveAttribute('href', '/mesh/llm/ui-preview/reserves')
    expect(screen.getByRole('link', { name: 'Chat' })).toHaveAttribute('href', '/mesh/llm/ui-preview/chat')
    expect(screen.getByRole('link', { name: 'Configuration' })).toHaveAttribute(
      'href',
      '/mesh/llm/ui-preview/configuration/toml-review'
    )

    window.addEventListener('click', (event) => event.preventDefault(), { once: true })
    fireEvent.click(screen.getByRole('link', { name: 'Chat' }), { button: 0, metaKey: true })

    expect(onTabChange).not.toHaveBeenCalled()
  })
})
