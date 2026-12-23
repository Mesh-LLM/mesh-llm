import { useBooleanFeatureFlag } from '@/lib/feature-flags'

export function useConfigurationTabAvailability() {
  return {
    pluginsEnabled: useBooleanFeatureFlag('configuration/integrations'),
    signingAttestationEnabled: useBooleanFeatureFlag('configuration/signingAttestation'),
    wakePolicyEnabled: useBooleanFeatureFlag('configuration/wakePolicyConfiguration'),
    logsSettingsEnabled: useBooleanFeatureFlag('configuration/logsSettings')
  }
}
