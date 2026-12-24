import type {
  ConfigurationControlAvailabilitySource,
  ConfigurationControlCondition,
  ConfigurationDefaultsSetting,
  ConfigurationDefaultsValues,
  ConfigurationDisabledWritePolicy,
  ConfigurationRuntimeControlOption,
  ConfigurationRuntimeControlStateEntry
} from '@/features/app-tabs/types'
import {
  conditionPathKey,
  conditionSetting,
  controlConditionReason,
  evaluateControlCondition
} from '@/features/configuration/lib/setting-control-condition'
import {
  isEmptiedAndLeftOut,
  isEmptiedPluginNumber,
  keepsStoredValue
} from '@/features/configuration/lib/setting-emptied-value'
import { parsePluginCanonicalPath } from '@/features/configuration/lib/plugin-setting-path'

export type SettingDependencyStatus = {
  disabled: boolean
  reason?: string
}

type SettingWriteDisposition = 'write' | 'preserve' | 'omit'

const DEFAULT_WRITE_POLICY: ConfigurationDisabledWritePolicy = 'preserve_existing'
const DEPENDENCY_WRITE_POLICY: ConfigurationDisabledWritePolicy = 'omit_when_disabled'

export function getSettingValue(setting: ConfigurationDefaultsSetting, values: ConfigurationDefaultsValues) {
  return values[setting.id] ?? setting.control.value
}

// The value for the previews: a save keeps the stored value of a disabled setting, unless its policy removes the key.
export function getPreviewedSettingValue(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues
) {
  const value = getSettingValue(setting, values)
  if (setting.storedValue === undefined || value === setting.storedValue) return value
  const { enabled, write_policy } = evaluateSettingControlState(setting, allSettings, values)
  return enabled || write_policy === 'omit_when_disabled' ? value : setting.storedValue
}

export function getSettingBaselineValue(setting: ConfigurationDefaultsSetting) {
  return setting.baselineValue ?? setting.control.value
}

// True when saving this value leaves the key out of the config: it equals the baseline and no stored value
// has to be kept, or it is an emptied number of a plugin.
export function isUnwrittenBaselineValue(setting: ConfigurationDefaultsSetting, value: string | undefined) {
  return (
    (value === getSettingBaselineValue(setting) && !keepsStoredValue(setting)) || isEmptiedPluginNumber(setting, value)
  )
}

function currentSettingPath(setting: ConfigurationDefaultsSetting) {
  return setting.canonicalPath ?? setting.id
}

function optionsFromState(
  setting: ConfigurationDefaultsSetting
): readonly ConfigurationRuntimeControlOption[] | undefined {
  return setting.controlState?.options
}

function withOptions(
  state: Omit<ConfigurationRuntimeControlStateEntry, 'options'>,
  options: readonly ConfigurationRuntimeControlOption[] | undefined
): ConfigurationRuntimeControlStateEntry {
  return options ? { ...state, options } : state
}

function dependencyRequirementValue(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues
) {
  const dependency = setting.dependsOn
  if (!dependency) return undefined

  const parentSetting = allSettings.find((item) => item.id === dependency.settingId)
  if (!parentSetting) return undefined

  const currentValue = getSettingValue(parentSetting, values)
  if (dependency.condition(currentValue)) return currentValue

  if (parentSetting.control.kind === 'choice') {
    const matchingOptions = parentSetting.control.options.filter((option) => dependency.condition(option.value))
    if (matchingOptions.length > 0) return matchingOptions.map((option) => option.value)
  }

  return undefined
}

function formatLegacyRequirementValue(value: string | readonly string[]) {
  return Array.isArray(value) ? value.join(' or ') : value
}

function enabledFallbackState(setting: ConfigurationDefaultsSetting): ConfigurationRuntimeControlStateEntry {
  const options = optionsFromState(setting)
  const baseState = setting.controlState
  return withOptions(
    {
      enabled: true,
      reason: baseState?.reason,
      note: baseState?.note,
      source: baseState?.source ?? setting.controlBehavior?.availability?.source ?? 'static',
      write_policy: baseState?.write_policy ?? setting.controlBehavior?.write_policy ?? DEFAULT_WRITE_POLICY
    },
    options
  )
}

function dependencyDisabledState(
  setting: ConfigurationDefaultsSetting,
  source: ConfigurationControlAvailabilitySource,
  reason: string,
  note?: string,
  writePolicy: ConfigurationDisabledWritePolicy = DEPENDENCY_WRITE_POLICY
) {
  return withOptions(
    {
      enabled: false,
      reason,
      note,
      source,
      write_policy: writePolicy
    },
    optionsFromState(setting)
  )
}

// True when saving leaves the stored key of an emptied plugin setting in the config, because the setting is disabled
// and its policy doesn't remove the key. If its own rules look back at a setting whose state is being evaluated
// (dependents), there's no answer without a loop: the key then counts as removed. Other answers go into kept, so
// that several rules on the same setting don't evaluate it, and all it depends on, again.
function keepsStoredKeyWhenEmptied(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues,
  dependents: readonly string[],
  kept: Map<string, boolean>
) {
  if (setting.storedValue === undefined || !parsePluginCanonicalPath(setting)) return false

  const { enable_when = [], disable_when = [], conflicts = [] } = setting.controlBehavior ?? {}
  const conditions = [...enable_when, ...[...disable_when, ...conflicts].map((rule) => rule.condition)]
  const looksBack = conditions.some((condition) => {
    const source = conditionSetting(condition, allSettings, setting)
    return source && (source.id === setting.id || dependents.includes(source.id))
  })
  if (looksBack) return false

  const known = kept.get(setting.id)
  if (known !== undefined) return known
  const evaluation = evaluateSettingControlState(setting, allSettings, values, dependents, kept)
  const keeps = !evaluation.enabled && evaluation.write_policy !== 'omit_when_disabled'
  kept.set(setting.id, keeps)
  return keeps
}

// dependents are the settings whose rules led to this one, and kept holds the answers found on the way; callers
// outside this file leave both out.
export function evaluateSettingControlState(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues,
  dependents: readonly string[] = [],
  kept = new Map<string, boolean>()
): ConfigurationRuntimeControlStateEntry {
  const holds = (condition: ConfigurationControlCondition) =>
    evaluateControlCondition(condition, allSettings, values, setting, (source) =>
      keepsStoredKeyWhenEmptied(source, allSettings, values, [...dependents, setting.id], kept)
    )

  const staticAvailability = setting.controlBehavior?.availability
  if (staticAvailability && !staticAvailability.enabled) {
    return dependencyDisabledState(
      setting,
      staticAvailability.source,
      staticAvailability.reason ?? 'This setting is not available.',
      staticAvailability.note,
      setting.controlBehavior?.write_policy ?? DEFAULT_WRITE_POLICY
    )
  }

  if (setting.controlState && !setting.controlState.enabled) {
    return withOptions(setting.controlState, optionsFromState(setting))
  }

  for (const condition of setting.controlBehavior?.enable_when ?? []) {
    if (holds(condition)) continue
    return dependencyDisabledState(
      setting,
      'dependency',
      controlConditionReason(condition.operator, conditionPathKey(condition, setting), condition.values ?? []),
      undefined,
      setting.controlBehavior?.write_policy ?? DEPENDENCY_WRITE_POLICY
    )
  }

  for (const disableRule of setting.controlBehavior?.disable_when ?? []) {
    if (!holds(disableRule.condition)) continue
    return dependencyDisabledState(
      setting,
      'dependency',
      disableRule.reason,
      disableRule.note,
      disableRule.write_policy
    )
  }

  for (const conflictRule of setting.controlBehavior?.conflicts ?? []) {
    if (!holds(conflictRule.condition)) continue
    const preferredPath = conflictRule.preferred_path
      ? conditionPathKey(
          {
            path: conflictRule.preferred_path,
            operator: 'present'
          },
          setting
        )
      : undefined
    if (preferredPath != null && preferredPath === currentSettingPath(setting)) continue
    return dependencyDisabledState(
      setting,
      'conflict',
      conflictRule.reason,
      preferredPath ? `Prefer ${preferredPath}` : undefined,
      setting.controlBehavior?.write_policy ?? DEFAULT_WRITE_POLICY
    )
  }

  if (setting.dependsOn) {
    const parentSetting = allSettings.find((item) => item.id === setting.dependsOn?.settingId)
    if (!parentSetting) {
      return dependencyDisabledState(setting, 'dependency', `Requires ${setting.dependsOn.settingId}`)
    }

    const parentValue = getSettingValue(parentSetting, values)
    if (!setting.dependsOn.condition(parentValue)) {
      const requiredValue = dependencyRequirementValue(setting, allSettings, values)
      if (requiredValue !== undefined) {
        return dependencyDisabledState(
          setting,
          'dependency',
          `Requires ${parentSetting.id} = ${formatLegacyRequirementValue(requiredValue)}`
        )
      }
      return dependencyDisabledState(setting, 'dependency', `Requires ${parentSetting.id} to satisfy its dependency`)
    }
  }

  return enabledFallbackState(setting)
}

export function getSettingDependencyStatus(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues
): SettingDependencyStatus {
  const evaluation = evaluateSettingControlState(setting, allSettings, values)
  return evaluation.enabled ? { disabled: false } : { disabled: true, reason: evaluation.reason }
}

export function getSettingWriteDisposition(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues
): SettingWriteDisposition {
  const nextValue = values[setting.id]
  if (nextValue == null) return 'omit'

  const evaluation = evaluateSettingControlState(setting, allSettings, values)
  if (!evaluation.enabled) {
    return evaluation.write_policy === 'preserve_existing' ? 'preserve' : 'omit'
  }

  if (isUnwrittenBaselineValue(setting, nextValue) || isEmptiedAndLeftOut(setting, nextValue)) return 'omit'
  return 'write'
}

// The unset numbers that are written as shown. The host reads a number missing from a nested plugin table as 0,
// not as the minimum on the page, and refuses an exchange grant for it. A table nothing else writes stays out.
export function shownNumbersToWrite(
  settings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues
): ReadonlySet<string> {
  const nested = settings.flatMap((setting) => {
    const parsed = parsePluginCanonicalPath(setting)
    if (!parsed || parsed.path.length < 2 || parsed.path[0] === 'settings') return []
    return [{ setting, table: JSON.stringify([parsed.pluginName, ...parsed.path.slice(0, -1)]) }]
  })
  const writtenTables = new Set(
    nested
      .filter(({ setting }) => getSettingWriteDisposition(setting, settings, values) === 'write')
      .map(({ table }) => table)
  )
  return new Set(
    nested
      .filter(
        ({ setting, table }) =>
          writtenTables.has(table) &&
          setting.control.kind === 'range' &&
          setting.declaredDefault === undefined &&
          Number(getSettingBaselineValue(setting)) !== 0 &&
          isUnwrittenBaselineValue(setting, getSettingValue(setting, values)) &&
          !isEmptiedPluginNumber(setting, getSettingValue(setting, values)) &&
          !isSettingDisabled(setting, settings, values)
      )
      .map(({ setting }) => setting.id)
  )
}

export function isSettingDisabled(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues
) {
  return !evaluateSettingControlState(setting, allSettings, values).enabled
}

export function getSettingDisabledReason(
  setting: ConfigurationDefaultsSetting,
  allSettings: readonly ConfigurationDefaultsSetting[],
  values: ConfigurationDefaultsValues
) {
  return evaluateSettingControlState(setting, allSettings, values).reason
}
