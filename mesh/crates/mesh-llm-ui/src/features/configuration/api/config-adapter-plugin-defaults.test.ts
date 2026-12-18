import { describe, expect, it } from 'vitest'
import type { ConfigurationDefaultsValues } from '@/features/app-tabs/types'
import {
  createConfigurationDefaultsValuesFromMeshConfig,
  createConfigurationIntegrationsFromSchema,
  mergeConfigurationDefaultsIntoMeshConfig
} from '@/features/configuration/api/config-adapter'
import { overlayDefaultsValues } from '@/features/configuration/api/config-adapter-schema-values'
import { buildTOML } from '@/features/configuration/lib/build-toml'
import { isSettingDisabled } from '@/features/configuration/lib/setting-control-evaluator'
import type {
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
