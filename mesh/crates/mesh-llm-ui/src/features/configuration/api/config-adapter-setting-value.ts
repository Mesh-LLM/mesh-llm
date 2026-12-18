import type { ConfigurationDefaultsSetting, ConfigurationSettingValueSchema } from '@/features/app-tabs/types'
import { objectArrayItemSchema } from '@/features/configuration/lib/schema-object-array'
import {
  isPluginModelAllowlist,
  serializePluginModelAllowlist
} from '@/features/configuration/lib/plugin-model-allowlist'

function hasSchemaKind(
  schema: ConfigurationSettingValueSchema | undefined,
  kind: ConfigurationSettingValueSchema['kind']
): boolean {
  if (!schema) return false
  if (schema.kind === kind) return true
  if (schema.kind === 'one_of') return schema.variants.some((variant) => hasSchemaKind(variant, kind))
  return false
}

// "true"/"false" become on/off only when the schema accepts booleans. A plain string enum such as
// ["true", "false"] keeps its literal value, or saving it back would write "off" and the backend rejects it.
function normalizedChoiceValue(setting: ConfigurationDefaultsSetting, value: string) {
  if (hasSchemaKind(setting.valueSchema, 'enum') && !hasSchemaKind(setting.valueSchema, 'boolean')) return value
  if (value === 'true') return 'on'
  if (value === 'false') return 'off'
  return value
}

// Turns a raw config value (stored, or declared as a default by the schema) into the control's string form.
export function serializeDefaultSettingValue(
  setting: ConfigurationDefaultsSetting,
  value: unknown
): string | undefined {
  if (value == null) return undefined
  if (typeof value === 'boolean' && setting.control.kind === 'choice') {
    const optionValues = new Set(setting.control.options.map((option) => option.value))
    if (optionValues.has('on') && optionValues.has('off')) return value ? 'on' : 'off'
  }
  if (typeof value === 'string' && setting.control.kind === 'choice') return normalizedChoiceValue(setting, value)
  if (Array.isArray(value) && setting.control.kind === 'text') {
    if (objectArrayItemSchema(setting.valueSchema)) return JSON.stringify(value)
    if (isPluginModelAllowlist(setting)) return serializePluginModelAllowlist(value)
    return value.join(',')
  }
  if (value && typeof value === 'object' && setting.control.kind === 'text') {
    if (
      setting.canonicalPath === 'telemetry.headers' &&
      !Array.isArray(value) &&
      Object.keys(value as Record<string, unknown>).length === 0
    )
      return ''
    return JSON.stringify(value)
  }
  if (typeof value === 'string') return value
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  if (setting.control.kind === 'choice') return String(value)
  return undefined
}
