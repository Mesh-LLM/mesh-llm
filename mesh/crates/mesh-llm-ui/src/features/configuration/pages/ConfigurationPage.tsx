import type { ConfigurationTabId } from '@/features/configuration/components/configuration-tab-ids'
import { CONFIGURATION_HARNESS } from '@/features/app-tabs/data'
import type { ConfigurationHarnessData } from '@/features/app-tabs/types'
import { ConfigurationEditorPage } from '@/features/configuration/pages/ConfigurationEditorPage'

type ConfigurationPageProps = {
  activeTab?: ConfigurationTabId
  enableNavigationBlocker?: boolean
  initialTab?: ConfigurationTabId
  onTabChange?: (tab: ConfigurationTabId) => void
}

type ConfigurationFixturePageProps = ConfigurationPageProps & {
  data?: ConfigurationHarnessData
}

export function ConfigurationFixturePage({
  data = CONFIGURATION_HARNESS,
  initialTab = 'models',
  ...props
}: ConfigurationFixturePageProps = {}) {
  return (
    <ConfigurationEditorPage
      {...props}
      applyDefaults={async () => null}
      data={data}
      initialTab={initialTab}
      liveMode={false}
    />
  )
}
