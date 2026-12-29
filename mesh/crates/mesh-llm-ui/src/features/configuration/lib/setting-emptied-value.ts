import type { ConfigurationDefaultsSetting } from '@/features/app-tabs/types'
import { parsePluginCanonicalPath } from '@/features/configuration/lib/plugin-setting-path'

export function keepsStoredValue(setting: ConfigurationDefaultsSetting) {
  return setting.keepsStoredValue === true && setting.storedValue !== undefined
}

// True when the value is the one the config already holds for a setting that keeps its stored value, so
// saving writes it back as is, even when it is blank.
export function isKeptStoredValue(setting: ConfigurationDefaultsSetting, value: string | undefined) {
  return keepsStoredValue(setting) && value === setting.storedValue
}

// Only a string can be empty. Written as a number, an emptied plugin setting would become 0.
export function isEmptiedPluginNumber(setting: ConfigurationDefaultsSetting, value: string | undefined) {
  const kind = setting.valueSchema?.kind
  return (
    value?.trim() === '' && (kind === 'integer' || kind === 'float') && parsePluginCanonicalPath(setting) !== undefined
  )
}

// True when the control is empty and saving leaves the key out of the config, instead of writing an empty string.
export function isEmptiedAndLeftOut(setting: ConfigurationDefaultsSetting, value: string | undefined) {
  return (
    isEmptiedPluginNumber(setting, value) ||
    (setting.control.kind === 'text' && value?.trim() === '' && !isKeptStoredValue(setting, value))
  )
}
