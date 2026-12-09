import { Navigate, useParams } from '@tanstack/react-router'
import { PluginIntegrationsPanel } from '@/features/configuration/components/PluginIntegrationsPanel'
import { useDataMode } from '@/lib/data-mode'

export function ConfigurationRoutePage() {
  const params = useParams({ strict: false })
  const { mode } = useDataMode()
  if (!('configurationTab' in params) || params.configurationTab !== 'plugins') {
    return <Navigate replace to="/configuration/$configurationTab" params={{ configurationTab: 'plugins' }} />
  }

  return (
    <section className="mx-auto max-w-4xl space-y-4">
      <h1 className="type-display text-foreground">Plugins</h1>
      <PluginIntegrationsPanel metadataEnabled={mode === 'live'} />
    </section>
  )
}
