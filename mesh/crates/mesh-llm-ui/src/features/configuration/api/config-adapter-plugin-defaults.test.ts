import { parse } from 'smol-toml'
import { describe, expect, it } from 'vitest'
import type {
  ConfigurationControlCondition,
  ConfigurationDefaultsSetting,
  ConfigurationDefaultsValues,
  ConfigurationDisabledWritePolicy
} from '@/features/app-tabs/types'
import {
  createConfigurationDefaultsValuesFromMeshConfig,
  createConfigurationIntegrationsFromSchema,
  mergeConfigurationDefaultsIntoMeshConfig
} from '@/features/configuration/api/config-adapter'
import { overlayDefaultsValues } from '@/features/configuration/api/config-adapter-schema-values'
import { buildTOML } from '@/features/configuration/lib/build-toml'
import { isSettingDisabled } from '@/features/configuration/lib/setting-control-evaluator'
import type {
  RuntimeConfigControlStatePayload,
  RuntimeConfigSchemaEntry,
  RuntimeConfigSchemaReference,
  RuntimeControlMeshConfig
} from './config-adapter-types'

function pluginEntry(key: string, extra: Partial<RuntimeConfigSchemaEntry>): RuntimeConfigSchemaEntry {
  return {
    canonical_path: `plugin.notes.settings.${key}`,
    owner: 'plugin',
    source: { kind: 'plugin', plugin_name: 'notes', allow_unvalidated_config: false },
    value_schema: { kind: 'string' },
    support: 'supported',
    control_surfaces: ['config_file', 'owner_control', 'plugin_manifest'],
    apply_mode: 'dynamic_apply',
    restart_scope: 'process_restart',
    visibility: 'user',
    presentation: { label: key, control_hint: 'text' },
    ...extra
  }
}

// retention_days declares default 14 (the host rejects a config without it when it is required).
// endpoint declares a default, and token may only be written once endpoint is set in the config.
const SCHEMA: RuntimeConfigSchemaReference = {
  plugin_instances: [
    {
      name: 'notes',
      enabled: true,
      source_repository: 'mesh-llm/notes',
      installed_version: '0.1.0',
      has_config_schema: true,
      allow_unvalidated_config: false
    }
  ],
  settings: [
    pluginEntry('retention_days', {
      value_schema: { kind: 'integer' },
      constraints: [{ kind: 'range', min: '1', max: '365' }],
      presentation: { label: 'Retention days', control_hint: 'range' },
      default: 14
    }),
    pluginEntry('title', { default: 'Notes' }),
    pluginEntry('endpoint', { default: 'http://localhost:9000' }),
    pluginEntry('token', {
      control_behavior: {
        enable_when: [{ path: { segments: ['endpoint'] }, operator: 'present' }],
        write_policy: 'reject_when_disabled'
      }
    })
  ]
}

// The editor sends every control value: the stored one when the key is in the config, the shown default otherwise.
function editorValues(config: RuntimeControlMeshConfig): ConfigurationDefaultsValues {
  const integrations = createConfigurationIntegrationsFromSchema(SCHEMA)
  const stored = createConfigurationDefaultsValuesFromMeshConfig(config, SCHEMA)
  return Object.fromEntries(
    (integrations?.settings ?? []).map((setting) => [setting.id, stored[setting.id] ?? setting.control.value])
  )
}

function notesSettings(config: RuntimeControlMeshConfig) {
  return config.plugin?.find((entry) => entry.name === 'notes')?.settings
}

describe('plugin settings with a declared default', () => {
  it('keeps a stored value equal to the declared default when another setting is saved', () => {
    const config: RuntimeControlMeshConfig = {
      version: 1,
      plugin: [{ name: 'notes', settings: { retention_days: 14, title: 'Notes' } }]
    }
    const merged = mergeConfigurationDefaultsIntoMeshConfig(
      config,
      { ...editorValues(config), 'plugin.notes.settings.endpoint': 'http://example.test' },
      SCHEMA
    )

    expect(notesSettings(merged)).toEqual({ retention_days: 14, title: 'Notes', endpoint: 'http://example.test' })
  })

  it('writes an explicit change back to the declared default instead of deleting the key', () => {
    const config: RuntimeControlMeshConfig = {
      version: 1,
      plugin: [{ name: 'notes', settings: { retention_days: 30 } }]
    }
    const merged = mergeConfigurationDefaultsIntoMeshConfig(
      config,
      { ...editorValues(config), 'plugin.notes.settings.retention_days': '14' },
      SCHEMA
    )

    expect(notesSettings(merged)).toEqual({ retention_days: 14 })
  })

  it('does not write a default that is only shown', () => {
    const config: RuntimeControlMeshConfig = { version: 1, plugin: [{ name: 'notes', settings: { title: 'Mine' } }] }
    const merged = mergeConfigurationDefaultsIntoMeshConfig(config, editorValues(config), SCHEMA)

    expect(notesSettings(merged)).toEqual({ title: 'Mine' })
  })

  it('does not let a shown default satisfy a dependent setting', () => {
    const config: RuntimeControlMeshConfig = { version: 1, plugin: [{ name: 'notes', settings: {} }] }
    const values = { ...editorValues(config), 'plugin.notes.settings.token': 'secret' }

    // The editor and the save see the same thing: endpoint is not in the config, so token stays disabled.
    const stored = createConfigurationDefaultsValuesFromMeshConfig(config, SCHEMA)
    const shown = overlayDefaultsValues(createConfigurationIntegrationsFromSchema(SCHEMA)!, stored).settings
    const token = shown.find((setting) => setting.id === 'plugin.notes.settings.token')!
    expect(isSettingDisabled(token, shown, values)).toBe(true)
    expect(() => mergeConfigurationDefaultsIntoMeshConfig(config, values, SCHEMA)).toThrow(
      /plugin\.notes\.settings\.token/
    )
  })

  it('lets a stored value equal to the default satisfy a dependent setting', () => {
    const config: RuntimeControlMeshConfig = {
      version: 1,
      plugin: [{ name: 'notes', settings: { endpoint: 'http://localhost:9000' } }]
    }
    const values = { ...editorValues(config), 'plugin.notes.settings.token': 'secret' }

    const stored = createConfigurationDefaultsValuesFromMeshConfig(config, SCHEMA)
    const shown = overlayDefaultsValues(createConfigurationIntegrationsFromSchema(SCHEMA)!, stored).settings
    const token = shown.find((setting) => setting.id === 'plugin.notes.settings.token')!
    expect(isSettingDisabled(token, shown, values)).toBe(false)
    expect(notesSettings(mergeConfigurationDefaultsIntoMeshConfig(config, values, SCHEMA))).toEqual({
      endpoint: 'http://localhost:9000',
      token: 'secret'
    })
  })

  it('shows a kept stored default in the generated TOML, and not a default that is only shown', () => {
    const config: RuntimeControlMeshConfig = {
      version: 1,
      plugin: [{ name: 'notes', settings: { retention_days: 14 } }]
    }
    const stored = createConfigurationDefaultsValuesFromMeshConfig(config, SCHEMA)
    const defaults = overlayDefaultsValues(createConfigurationIntegrationsFromSchema(SCHEMA)!, stored)
    const toml = buildTOML([], [], [], { defaults, defaultsValues: editorValues(config) })

    expect(toml).toContain('retention_days = 14')
    expect(toml).not.toContain('title =')
    expect(toml).not.toContain('endpoint =')
  })
})

// history declares default "on" and is not stored. archive_path is locked while history equals "on", and
// safe_dir is only enabled while mode equals "safe" (the declared default). strict and code are plain string
// enums whose values look like a boolean and a number; label stores an empty string.
const RULES_SCHEMA: RuntimeConfigSchemaReference = {
  plugin_instances: SCHEMA.plugin_instances,
  settings: [
    pluginEntry('history', {
      value_schema: { kind: 'enum', values: ['on', 'off'] },
      presentation: { label: 'History', control_hint: 'toggle' },
      default: 'on'
    }),
    pluginEntry('archive_path', {
      control_behavior: {
        disable_when: [
          {
            condition: {
              path: { segments: ['history'] },
              operator: 'equals',
              values: [{ kind: 'string', value: 'on' }]
            },
            reason: 'History is on',
            write_policy: 'reject_when_disabled'
          }
        ]
      }
    }),
    pluginEntry('mode', {
      value_schema: { kind: 'enum', values: ['fast', 'safe'] },
      presentation: { label: 'Mode', control_hint: 'select' },
      default: 'safe'
    }),
    pluginEntry('safe_dir', {
      control_behavior: {
        enable_when: [{ path: { segments: ['mode'] }, operator: 'equals', values: [{ kind: 'string', value: 'safe' }] }]
      }
    }),
    pluginEntry('strict', {
      value_schema: { kind: 'enum', values: ['true', 'false'] },
      presentation: { label: 'Strict', control_hint: 'select' },
      default: 'false'
    }),
    pluginEntry('code', {
      value_schema: { kind: 'enum', values: ['123', '456'] },
      presentation: { label: 'Code', control_hint: 'select' },
      default: '123'
    }),
    pluginEntry('label', {})
  ]
}

function rulesEditorValues(config: RuntimeControlMeshConfig): ConfigurationDefaultsValues {
  const integrations = createConfigurationIntegrationsFromSchema(RULES_SCHEMA)
  const stored = createConfigurationDefaultsValuesFromMeshConfig(config, RULES_SCHEMA)
  return Object.fromEntries(
    (integrations?.settings ?? []).map((setting) => [setting.id, stored[setting.id] ?? setting.control.value])
  )
}

function rulesSettings(config: RuntimeControlMeshConfig) {
  const stored = createConfigurationDefaultsValuesFromMeshConfig(config, RULES_SCHEMA)
  return overlayDefaultsValues(createConfigurationIntegrationsFromSchema(RULES_SCHEMA)!, stored)
}

describe('control rules and enums for plugin settings with a declared default', () => {
  it('enforces a disable_when equals rule against a default that is only shown', () => {
    const config: RuntimeControlMeshConfig = { version: 1, plugin: [{ name: 'notes', settings: {} }] }
    const values = { ...rulesEditorValues(config), 'plugin.notes.settings.archive_path': '/tmp/archive' }

    // The plugin runs with history = "on", so archive_path is locked in the editor and the save is refused.
    const shown = rulesSettings(config).settings
    const archive = shown.find((setting) => setting.id === 'plugin.notes.settings.archive_path')!
    expect(isSettingDisabled(archive, shown, values)).toBe(true)
    expect(() => mergeConfigurationDefaultsIntoMeshConfig(config, values, RULES_SCHEMA)).toThrow(
      /plugin\.notes\.settings\.archive_path/
    )
  })

  it('keeps a stored dependent whose enable_when equals rule matches a default that is only shown', () => {
    const config: RuntimeControlMeshConfig = {
      version: 1,
      plugin: [{ name: 'notes', settings: { safe_dir: '/srv/safe' } }]
    }
    const shown = rulesSettings(config).settings
    const values = { ...rulesEditorValues(config), 'plugin.notes.settings.label': 'Mine' }
    const safeDir = shown.find((setting) => setting.id === 'plugin.notes.settings.safe_dir')!

    expect(isSettingDisabled(safeDir, shown, values)).toBe(false)
    expect(notesSettings(mergeConfigurationDefaultsIntoMeshConfig(config, values, RULES_SCHEMA))).toEqual({
      safe_dir: '/srv/safe',
      label: 'Mine'
    })
  })

  it('keeps the literal values of a string enum that looks like a boolean', () => {
    const config: RuntimeControlMeshConfig = {
      version: 1,
      plugin: [{ name: 'notes', settings: { strict: 'false' } }]
    }
    const strict = rulesSettings(config).settings.find((setting) => setting.id === 'plugin.notes.settings.strict')!
    expect(strict.control.kind === 'choice' && strict.control.options.map((option) => option.value)).toEqual([
      'true',
      'false'
    ])
    expect(rulesEditorValues(config)['plugin.notes.settings.strict']).toBe('false')

    const merged = mergeConfigurationDefaultsIntoMeshConfig(
      config,
      { ...rulesEditorValues(config), 'plugin.notes.settings.label': 'Mine' },
      RULES_SCHEMA
    )
    expect(notesSettings(merged)).toEqual({ strict: 'false', label: 'Mine' })
  })

  it('quotes a stored string enum value that looks like a number, and a stored empty text, in the TOML', () => {
    const config: RuntimeControlMeshConfig = {
      version: 1,
      plugin: [{ name: 'notes', settings: { code: '123', strict: 'false', label: '' } }]
    }
    const defaults = rulesSettings(config)
    const toml = buildTOML([], [], [], { defaults, defaultsValues: rulesEditorValues(config) })

    expect(toml).toContain('code = "123"')
    expect(toml).toContain('strict = "false"')
    expect(toml).toContain('label = ""')
    expect(toml).not.toContain('history =')
    expect(toml).not.toContain('mode =')
  })
})

type Rule = Omit<ConfigurationControlCondition, 'path'>

const SOURCE_ID = 'plugin.notes.settings.source'
const FROM_GPUS = { control_behavior: { options_source: 'runtime_gpus' } } as const
const GPU_CONTROL_STATE: RuntimeConfigControlStatePayload = {
  settings: {
    [SOURCE_ID]: {
      enabled: true,
      source: 'runtime',
      write_policy: 'preserve_existing',
      options: ['1', '2'].map((value) => ({
        value: { kind: 'string', value },
        label: `GPU ${value}`,
        disabled: false,
        source: 'runtime_gpus'
      }))
    }
  }
}

// The plugin's settings that are saved and previewed after some of the stored ones were edited.
function afterEditing(
  entries: readonly RuntimeConfigSchemaEntry[],
  stored: Record<string, unknown>,
  edits: Record<string, string>,
  controlState?: RuntimeConfigControlStatePayload
) {
  const schema: RuntimeConfigSchemaReference = { plugin_instances: SCHEMA.plugin_instances, settings: [...entries] }
  const config: RuntimeControlMeshConfig = { version: 1, plugin: [{ name: 'notes', settings: stored }] }
  const storedValues = createConfigurationDefaultsValuesFromMeshConfig(config, schema, controlState)
  const values = { ...storedValues }
  for (const [key, value] of Object.entries(edits)) values[`plugin.notes.settings.${key}`] = value
  const defaults = overlayDefaultsValues(createConfigurationIntegrationsFromSchema(schema, controlState)!, storedValues)
  const previewed = parse(buildTOML([], [], [], { defaults, defaultsValues: values }))
  return {
    saved: notesSettings(mergeConfigurationDefaultsIntoMeshConfig(config, values, schema, controlState)),
    previewed: notesSettings(previewed as RuntimeControlMeshConfig)
  }
}

function on(key: string, rule: Rule): ConfigurationControlCondition {
  return { path: { segments: [key] }, ...rule }
}

// dependent is stored and only enabled while the rule on source holds; otherwise a save deletes it.
function dependentOnSource(rule: Rule) {
  return pluginEntry('dependent', { control_behavior: { enable_when: [on('source', rule)] } })
}

function afterEmptyingSource(source: Partial<RuntimeConfigSchemaEntry>, stored: unknown, rule: Rule) {
  return afterEditing(
    [pluginEntry('source', source), dependentOnSource(rule)],
    { source: stored, dependent: 'kept' },
    { source: '' },
    source.control_behavior?.options_source ? GPU_CONTROL_STATE : undefined
  )
}

function both(settings: Record<string, unknown> | undefined) {
  return { saved: settings, previewed: settings }
}

const INTEGER = { value_schema: { kind: 'integer' } } as const
const EQUALS_14: Rule = { operator: 'equals', values: [{ kind: 'integer', value: 14 }] }
const NOT_14: Rule = { ...EQUALS_14, operator: 'not_equals' }
const EQUALS_30: Rule = { operator: 'equals', values: [{ kind: 'integer', value: 30 }] }

describe('settings that depend on an emptied plugin setting', () => {
  it.each<[string, Partial<RuntimeConfigSchemaEntry>, unknown, Rule]>([
    ['number in a text field', { ...INTEGER, default: 14 }, 30, EQUALS_14],
    [
      'number in a range',
      { ...INTEGER, constraints: [{ kind: 'range', min: '1', max: '365' }], default: 14 },
      30,
      EQUALS_14
    ],
    [
      'number in a choice',
      { ...INTEGER, ...FROM_GPUS, default: 1 },
      2,
      { operator: 'range', values: [1, 1].map((value) => ({ kind: 'integer', value })) }
    ],
    ['text', { default: 'safe' }, 'fast', { operator: 'in', values: [{ kind: 'string', value: 'safe' }] }],
    [
      'list',
      { value_schema: { kind: 'array', items: { kind: 'string' } }, default: ['a', 'b'] },
      ['c'],
      { operator: 'truthy' }
    ]
  ])('follow its declared default, which the plugin then uses: %s', (_name, source, stored, rule) => {
    expect(afterEmptyingSource(source, stored, rule)).toEqual(both({ dependent: 'kept' }))
  })

  it('are removed when the declared default does not enable them', () => {
    expect(afterEmptyingSource({ ...INTEGER, default: 14 }, 30, NOT_14)).toEqual(both(undefined))
  })

  it('see the key as absent when the rule asks for its presence', () => {
    expect(afterEmptyingSource({ ...INTEGER, default: 14 }, 30, { operator: 'present' })).toEqual(both(undefined))
    expect(afterEmptyingSource({ ...INTEGER, default: 14 }, 30, { operator: 'absent' })).toEqual(
      both({ dependent: 'kept' })
    )
  })

  it('see no value when there is no declared default', () => {
    expect(afterEmptyingSource(INTEGER, 30, EQUALS_14).saved).toBeUndefined()
    expect(afterEmptyingSource(INTEGER, 30, NOT_14)).toEqual(both({ dependent: 'kept' }))
  })

  it('see the empty string when that is what is saved', () => {
    const rule: Rule = { operator: 'equals', values: [{ kind: 'string', value: '' }] }

    expect(afterEmptyingSource({ ...FROM_GPUS, default: '1' }, '2', rule)).toEqual(
      both({ source: '', dependent: 'kept' })
    )
    expect(afterEmptyingSource({ default: 'safe' }, '', rule)).toEqual(both({ source: '', dependent: 'kept' }))
  })

  // lock is edited after source and disables it.
  function afterLockingSource(write_policy: ConfigurationDisabledWritePolicy, rule: Rule, source = '') {
    const locked: Rule = { operator: 'equals', values: [{ kind: 'string', value: 'on' }] }
    const disable_when = [{ condition: on('lock', locked), reason: 'Locked', write_policy }]
    return afterEditing(
      [
        pluginEntry('lock', {}),
        pluginEntry('source', { ...INTEGER, default: 14, control_behavior: { disable_when } }),
        dependentOnSource(rule)
      ],
      { source: 30, dependent: 'kept' },
      { source, lock: 'on' }
    )
  }

  it.each<[string, Rule]>([
    ['not_equals 14', NOT_14],
    ['equals 30', EQUALS_30],
    ['present', { operator: 'present' }]
  ])('see the stored value when a disabled setting keeps it: %s', (_name, rule) => {
    expect(afterLockingSource('preserve_existing', rule)).toEqual(both({ lock: 'on', source: 30, dependent: 'kept' }))
    expect(afterLockingSource('omit_when_disabled', rule).saved).toEqual({ lock: 'on' })
  })

  it.each<[string, Rule]>([
    ['equals 14', EQUALS_14],
    ['absent', { operator: 'absent' }]
  ])('see the declared default when a disabled setting loses its key: %s', (_name, rule) => {
    expect(afterLockingSource('omit_when_disabled', rule)).toEqual(both({ lock: 'on', dependent: 'kept' }))
    expect(afterLockingSource('preserve_existing', rule).saved).toEqual({ lock: 'on', source: 30 })
  })

  it('come with the stored value in the preview if the disabled setting was changed instead', () => {
    expect(afterLockingSource('preserve_existing', NOT_14, '20')).toEqual(
      both({ lock: 'on', source: 30, dependent: 'kept' })
    )
  })

  it('evaluate each emptied setting of a chain once', () => {
    const names = Array.from({ length: 12 }, (_, index) => `step_${index}`)
    let evaluations = 0
    const settings = names.map((name, index) => {
      const next = names[index + 1]
      const enable_when = next ? [on(next, { operator: 'truthy' }), on(next, EQUALS_14)] : []
      return {
        id: `plugin.notes.settings.${name}`,
        canonicalPath: `plugin.notes.settings.${name}`,
        pluginName: 'notes',
        categoryId: 'advanced',
        icon: 'cog',
        label: name,
        description: '',
        inheritedLabel: '',
        control: { kind: 'text', name, value: '30' },
        valueSchema: { kind: 'integer' },
        storedValue: '30',
        declaredDefault: '14',
        controlBehavior: { enable_when },
        // Read once by each evaluation of the setting that finds it enabled.
        get dependsOn() {
          evaluations += 1
          return undefined
        }
      } satisfies ConfigurationDefaultsSetting
    })
    const emptied = Object.fromEntries(settings.map((setting) => [setting.id, '']))

    expect(isSettingDisabled(settings[0], settings, emptied)).toBe(false)
    expect(evaluations).toBe(names.length)
  })

  it('see a setting as emptied when its own rules look back at them', () => {
    const conflictsWith = (key: string) => ({
      control_behavior: { conflicts: [{ group: 'pair', condition: on(key, { operator: 'present' }), reason: 'One' }] }
    })
    const pair = [pluginEntry('first', conflictsWith('second')), pluginEntry('second', conflictsWith('first'))]
    const own = pluginEntry('own', {
      ...INTEGER,
      default: 14,
      control_behavior: { enable_when: [on('own', EQUALS_14)] }
    })

    // Emptying one of the pair leaves room for the other one, even if that one then disables it.
    expect(afterEditing(pair, { first: 'old' }, { first: '', second: 'new' }).saved).toEqual({
      first: 'old',
      second: 'new'
    })
    expect(afterEditing(pair, { first: 'old' }, { first: '' })).toEqual(both(undefined))
    expect(afterEditing([own], { own: 30 }, { own: '' })).toEqual(both(undefined))
  })

  it('leave the preview only when an edit disabled them', () => {
    const entries = [pluginEntry('source', { ...INTEGER, default: 14 }), dependentOnSource(NOT_14)]

    expect(afterEditing(entries, { source: 30, dependent: 'kept' }, { source: '14' })).toEqual(both({ source: 14 }))
    // Without an edit, the preview shows the config as it is stored.
    expect(afterEditing(entries, { source: 14, dependent: 'kept' }, {}).previewed).toEqual({
      source: 14,
      dependent: 'kept'
    })
  })
})
