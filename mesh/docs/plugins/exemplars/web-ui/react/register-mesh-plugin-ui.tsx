import { useState, type CSSProperties, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import type { MeshPluginUiBundleModule, MeshPluginUiHost, MeshPluginUiMountHandle } from '../bundle/host-contract'

function mount(element: HTMLElement, content: ReactNode): MeshPluginUiMountHandle {
  const root = createRoot(element)
  root.render(content)
  return { unmount: () => root.unmount() }
}

function configuredRetentionDays(host: MeshPluginUiHost): number {
  const setting = host.config.visible.settings.retention_days
  return typeof setting === 'number' ? setting : 14
}

function buttonStyle(host: MeshPluginUiHost): CSSProperties {
  const { tokens } = host.appearance
  return {
    background: tokens.panelStrong,
    border: `1px solid ${tokens.border}`,
    borderRadius: tokens.radius,
    color: tokens.foreground,
    padding: '6px 12px'
  }
}

function Notes({ host, title }: { host: MeshPluginUiHost; title: string }) {
  const retentionDays = configuredRetentionDays(host)
  const [noteCount, setNoteCount] = useState(0)
  const { tokens } = host.appearance
  const button = buttonStyle(host)

  return (
    <div style={{ display: 'grid', gap: '12px', maxWidth: '42rem', color: tokens.foreground }}>
      <h2>{title}</h2>
      <p>The exemplar.notes.v1 capability remains available when the UI is disabled.</p>
      <section
        aria-label="Retention window"
        style={{ background: tokens.panelStrong, borderRadius: tokens.radius, padding: '12px' }}
      >
        <p>{retentionDays} days</p>
        <meter
          aria-label="Configured retention days"
          aria-valuenow={retentionDays}
          min={1}
          max={365}
          value={retentionDays}
        />
      </section>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
        <button type="button" style={button} onClick={() => setNoteCount((count) => count + 1)}>
          Add sample note
        </button>
        <button type="button" style={button} onClick={() => host.navigation.navigateTo('/configuration/plugins')}>
          Open plugin settings
        </button>
      </div>
      <p role="status">
        {noteCount === 0
          ? 'No sample notes yet.'
          : `Sample note ${noteCount} will be retained for ${retentionDays} days.`}
      </p>
    </div>
  )
}

function PageActions({ host }: { host: MeshPluginUiHost }) {
  const retentionDays = configuredRetentionDays(host)

  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px' }}>
      <p>Current retention: {retentionDays} days</p>
      <button type="button" style={buttonStyle(host)} onClick={() => host.navigation.openPluginPage('overview')}>
        Open exemplar page
      </button>
    </div>
  )
}

export const registerMeshPluginUi: MeshPluginUiBundleModule['registerMeshPluginUi'] = () => ({
  pages: {
    overview: ({ element, host, page }) => mount(element, <Notes host={host} title={page.label} />)
  },
  configSections: {
    'page-actions': ({ element, host }) => mount(element, <PageActions host={host} />)
  }
})
