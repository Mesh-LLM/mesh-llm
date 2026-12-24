import { parse } from 'smol-toml'
import { describe, expect, it } from 'vitest'
import {
  createConfigurationDefaultsValuesFromMeshConfig,
  createConfigurationIntegrationsFromSchema,
  mergeConfigurationDefaultsIntoMeshConfig
} from '@/features/configuration/api/config-adapter'
import { overlayDefaultsValues } from '@/features/configuration/api/config-adapter-schema-values'
import { buildTOML } from '@/features/configuration/lib/build-toml'
import type {
  RuntimeConfigControlStatePayload,
  RuntimeConfigSchemaEntry,
  RuntimeConfigSchemaReference,
  RuntimeControlMeshConfig
} from './config-adapter-types'

// All valid to the host, which joins names and keys with plain dots: in `plugin.demo.settings.enabled` only the
// schema tells the plugin `demo.settings` from the plugin `demo`.
const PLUGIN_NAMES = ['demo', 'com.example.tool', 'demo.settings', 'settings']

// The fields the host sends for its own `plugin.<plugin-name>.*` settings.
function hostEntry(
  key: string,
  value_schema: RuntimeConfigSchemaEntry['value_schema'],
  control_hint: string,
  extra: Partial<RuntimeConfigSchemaEntry> = {}
): RuntimeConfigSchemaEntry {
  return {
    canonical_path: `plugin.<plugin-name>.${key}`,
    owner: 'built_in',
    source: { kind: 'built_in' },
    value_schema,
    support: 'supported',
    control_surfaces: ['config_file', 'plugin_manifest'],
    apply_mode: 'static_on_load',
    restart_scope: 'process_restart',
    visibility: 'user',
    presentation: { label: key, category_id: 'plugin-host', category_label: 'Plugin Host', control_hint },
    ...extra
  }
}

function pluginOwnedEntry(plugin_name: string, key: string): RuntimeConfigSchemaEntry {
  return {
    canonical_path: `plugin.${plugin_name}.settings.${key}`,
    owner: 'plugin',
    source: { kind: 'plugin', plugin_name, allow_unvalidated_config: false },
    value_schema: { kind: 'string' },
    support: 'supported',
    control_surfaces: ['config_file', 'owner_control', 'plugin_manifest'],
    apply_mode: 'static_on_load',
    restart_scope: 'process_restart',
    visibility: 'user',
    presentation: { label: key }
  }
}

const SCHEMA: RuntimeConfigSchemaReference = {
  plugin_instances: PLUGIN_NAMES.map((name) => ({
    name,
    enabled: true,
    source_repository: `example/${name}`,
    installed_version: '0.1.0',
    has_config_schema: true,
    allow_unvalidated_config: false
  })),
  settings: [
    hostEntry('enabled', { kind: 'boolean' }, 'toggle'),
    hostEntry('startup.connect_timeout_secs', { kind: 'integer' }, 'number', {
      control_behavior: { numeric: { min: 1, step: 1, unit: 'sec' } }
    }),
    hostEntry('startup.optional', { kind: 'boolean' }, 'toggle', { control_behavior: { options_source: 'static' } }),
    hostEntry('startup.lazy_start', { kind: 'boolean' }, 'toggle', { control_behavior: { options_source: 'static' } }),
    hostEntry('openai_exchange_grant.endpoints', { kind: 'array', items: { kind: 'string' } }, 'text'),
    hostEntry('openai_exchange_grant.max_in_flight', { kind: 'integer' }, 'number', {
      constraints: [{ kind: 'range', min: '1', max: '1024' }]
    }),
    hostEntry('openai_exchange_grant.max_delegation_ttl_secs', { kind: 'integer' }, 'number', {
      constraints: [{ kind: 'range', min: '0', max: '86400' }]
    }),
    hostEntry('models', { kind: 'array', items: { kind: 'string' } }, 'text'),
    ...PLUGIN_NAMES.flatMap((name) => [
      pluginOwnedEntry(name, 'mode'),
      pluginOwnedEntry(name, 'nested.key'),
      pluginOwnedEntry(name, 'startup.mode')
    ])
  ]
}

function changedValues(name: string) {
  return {
    [`plugin.${name}.enabled`]: 'off',
    [`plugin.${name}.startup.connect_timeout_secs`]: '30',
    [`plugin.${name}.startup.optional`]: 'on',
    [`plugin.${name}.openai_exchange_grant.endpoints`]: 'chat_completions,responses',
    [`plugin.${name}.openai_exchange_grant.max_in_flight`]: '4',
    [`plugin.${name}.settings.mode`]: `mode of ${name}`,
    [`plugin.${name}.settings.nested.key`]: 'literal',
    [`plugin.${name}.settings.startup.mode`]: 'plugin-owned'
  }
}

function hostPluginEntry(name: string) {
  return {
    name,
    enabled: false,
    startup: { connect_timeout_secs: 30, optional: true },
    openai_exchange_grant: { endpoints: ['chat_completions', 'responses'], max_in_flight: 4 },
    settings: { mode: `mode of ${name}`, 'nested.key': 'literal', 'startup.mode': 'plugin-owned' }
  }
}

function byName(config: { plugin?: unknown }) {
  return Object.fromEntries((config.plugin as { name: string }[]).map((entry) => [entry.name, entry]))
}

const ALL_VALUES = Object.assign({}, ...PLUGIN_NAMES.map(changedValues))
const ALL_ENTRIES = Object.fromEntries(PLUGIN_NAMES.map((name) => [name, hostPluginEntry(name)]))

// Without stored values, all values are pending edits.
function preview(
  values: Record<string, string>,
  schema = SCHEMA,
  stored: Record<string, string> = {},
  controlState?: RuntimeConfigControlStatePayload
) {
  const integrations = createConfigurationIntegrationsFromSchema(schema, controlState)
  if (!integrations) throw new Error('Expected plugin settings')
  return buildTOML([], [], [], { defaults: overlayDefaultsValues(integrations, stored), defaultsValues: values })
}

const GPU_STATE = {
  enabled: true,
  source: 'runtime',
  write_policy: 'preserve_existing',
  options: [{ value: { kind: 'string', value: '2' }, label: 'GPU 2', disabled: false, source: 'runtime_gpus' }]
} as const
const GPU_CONTROL_STATE: RuntimeConfigControlStatePayload = {
  settings: { 'plugin.demo.settings.gpu': GPU_STATE, 'plugin.demo.settings.device': GPU_STATE }
}
const CLEARABLE_SCHEMA: RuntimeConfigSchemaReference = {
  ...SCHEMA,
  settings: [
    ...SCHEMA.settings,
    {
      ...pluginOwnedEntry('demo', 'gpu'),
      value_schema: { kind: 'integer' },
      control_behavior: { options_source: 'runtime_gpus' }
    },
    { ...pluginOwnedEntry('demo', 'device'), control_behavior: { options_source: 'runtime_gpus' } },
    {
      ...pluginOwnedEntry('demo', 'limit'),
      value_schema: { kind: 'integer' },
      constraints: [{ kind: 'range', min: '1', max: '100' }]
    },
    {
      ...pluginOwnedEntry('demo', 'ratio'),
      value_schema: { kind: 'float' },
      constraints: [{ kind: 'range', min: '0', max: '1' }]
    },
    { ...pluginOwnedEntry('demo', 'count'), value_schema: { kind: 'integer' } }
  ]
}

// The entry that is saved and the one that is previewed after a setting of a stored entry was emptied.
function afterEmptying(id: string, entry: { name: string } & Record<string, unknown>) {
  const config = { version: 1, plugin: [entry] } as RuntimeControlMeshConfig
  const stored = createConfigurationDefaultsValuesFromMeshConfig(config, CLEARABLE_SCHEMA, GPU_CONTROL_STATE)
  const values = { ...stored, [id]: '' }
  return {
    saved: mergeConfigurationDefaultsIntoMeshConfig(config, values, CLEARABLE_SCHEMA, GPU_CONTROL_STATE).plugin,
    previewed: parse(preview(values, CLEARABLE_SCHEMA, stored, GPU_CONTROL_STATE)).plugin
  }
}

describe('plugin settings at every depth of a plugin entry', () => {
  it('saves each setting where the host reads it', () => {
    const merged = mergeConfigurationDefaultsIntoMeshConfig({ version: 1 }, ALL_VALUES, SCHEMA)

    expect(byName(merged)).toEqual(ALL_ENTRIES)
  })

  it('previews the TOML the host accepts', () => {
    expect(byName(parse(preview(ALL_VALUES)))).toEqual(ALL_ENTRIES)
    expect(preview({ 'plugin.demo.startup.optional': 'on' })).toContain(
      '[[plugin]]\nname = "demo"\n\n[plugin.startup]\noptional = true'
    )
  })

  it('names the nested table of a setting in the tab preview', () => {
    const settings = createConfigurationIntegrationsFromSchema(SCHEMA)?.settings ?? []

    expect(settings.find((setting) => setting.id === 'plugin.com.example.tool.startup.optional')).toMatchObject({
      tomlSection: 'plugin.com.example.tool.startup',
      tomlKey: 'optional'
    })
  })

  it('shows every stored value again', () => {
    const config = { version: 1, plugin: PLUGIN_NAMES.map(hostPluginEntry) } as RuntimeControlMeshConfig

    expect(createConfigurationDefaultsValuesFromMeshConfig(config, SCHEMA)).toEqual(ALL_VALUES)
  })

  it('keeps stored nested values that equal the shown default when another setting is saved', () => {
    const startup = { optional: true, lazy_start: false }
    // The host rejects a grant without max_in_flight, and the console shows an unset one as 1.
    const openai_exchange_grant = { endpoints: ['responses'], max_in_flight: 1 }
    const config = {
      version: 1,
      plugin: [{ name: 'demo', startup, openai_exchange_grant }]
    } as RuntimeControlMeshConfig
    const values = createConfigurationDefaultsValuesFromMeshConfig(config, SCHEMA)

    const merged = mergeConfigurationDefaultsIntoMeshConfig(
      config,
      { ...values, 'plugin.demo.settings.mode': 'fast' },
      SCHEMA
    )

    expect(merged.plugin).toEqual([{ name: 'demo', startup, openai_exchange_grant, settings: { mode: 'fast' } }])
  })

  it('removes a cleared nested value together with its empty table', () => {
    const config = {
      version: 1,
      plugin: [{ name: 'demo', enabled: false, startup: { connect_timeout_secs: 30 } }]
    } as RuntimeControlMeshConfig

    const merged = mergeConfigurationDefaultsIntoMeshConfig(
      config,
      { 'plugin.demo.enabled': 'off', 'plugin.demo.startup.connect_timeout_secs': '' },
      SCHEMA
    )

    expect(merged.plugin).toEqual([{ name: 'demo', enabled: false }])
  })

  it('writes the numbers shown for a new grant, which the host would otherwise read as 0', () => {
    const endpoints = { 'plugin.demo.openai_exchange_grant.endpoints': 'responses' }
    const grant = { name: 'demo', openai_exchange_grant: { endpoints: ['responses'], max_in_flight: 1 } }

    // The page sends the shown value of an untouched setting; other callers leave it out.
    for (const values of [endpoints, { ...endpoints, 'plugin.demo.openai_exchange_grant.max_in_flight': '1' }]) {
      expect(mergeConfigurationDefaultsIntoMeshConfig({ version: 1 }, values, SCHEMA).plugin).toEqual([grant])
      expect(parse(preview(values)).plugin).toEqual([grant])
    }
  })

  it('leaves the grant numbers out while no grant is written', () => {
    const values = {
      'plugin.demo.startup.optional': 'on',
      'plugin.demo.openai_exchange_grant.max_in_flight': '1',
      'plugin.settings.openai_exchange_grant.endpoints': ''
    }
    const entry = { name: 'demo', startup: { optional: true } }

    expect(mergeConfigurationDefaultsIntoMeshConfig({ version: 1 }, values, SCHEMA).plugin).toEqual([entry])
    expect(parse(preview(values)).plugin).toEqual([entry])
  })

  it('keeps settings of two plugins apart when the host gives them the same path', () => {
    const schema = {
      ...SCHEMA,
      settings: [
        ...SCHEMA.settings,
        pluginOwnedEntry('demo', 'startup.optional'),
        pluginOwnedEntry('demo', 'settings.mode')
      ]
    }
    const settings = createConfigurationIntegrationsFromSchema(schema)?.settings ?? []
    const idOf = (plugin: string, key: string) =>
      settings.find((setting) => setting.pluginName === plugin && setting.tomlKey === key)?.id ?? ''
    const entries = [
      { name: 'demo', settings: { 'startup.optional': 'own', 'settings.mode': 'own' } },
      { name: 'demo.settings', startup: { optional: true }, settings: { mode: 'fast' } }
    ]
    const values = {
      [idOf('demo', 'startup.optional')]: 'own',
      [idOf('demo', 'settings.mode')]: 'own',
      [idOf('demo.settings', 'optional')]: 'on',
      [idOf('demo.settings', 'mode')]: 'fast'
    }

    expect(new Set(settings.map((setting) => setting.id)).size).toBe(settings.length)
    const merged = mergeConfigurationDefaultsIntoMeshConfig({ version: 1 }, values, schema)
    expect(byName(merged)).toEqual(byName({ plugin: entries }))
    expect(byName(parse(preview(values, schema)))).toEqual(byName({ plugin: entries }))
    expect(createConfigurationDefaultsValuesFromMeshConfig(merged, schema)).toEqual(values)
  })

  it('previews exactly the model IDs that are saved', () => {
    for (const [value, models] of [
      ['["a,b","c"]', ['a,b', 'c']],
      ['[]', []],
      ['sold,also-sold', ['sold', 'also-sold']]
    ] as const) {
      const values = { 'plugin.demo.models': value }

      expect(mergeConfigurationDefaultsIntoMeshConfig({ version: 1 }, values, SCHEMA).plugin).toEqual([
        { name: 'demo', models }
      ])
      expect(parse(preview(values)).plugin).toEqual([{ name: 'demo', models }])
    }
  })

  it.each([
    ['gpu', 'choice', 2],
    ['limit', 'range', 50],
    ['ratio', 'range', 0.5],
    ['count', 'text', 7]
  ])('leaves out an emptied number, stored before or not: %s (%s)', (key, control, stored) => {
    const id = `plugin.demo.settings.${key}`
    const settings = createConfigurationIntegrationsFromSchema(CLEARABLE_SCHEMA, GPU_CONTROL_STATE)?.settings ?? []
    const without = [{ name: 'demo', settings: { mode: 'fast' } }]

    expect(settings.find((setting) => setting.id === id)?.control.kind).toBe(control)
    for (const before of [{}, { [key]: stored }]) {
      expect(afterEmptying(id, { name: 'demo', settings: { mode: 'fast', ...before } })).toEqual({
        saved: without,
        previewed: without
      })
    }
  })

  it('leaves out an emptied number of an exchange grant, and the grant if nothing else is in it', () => {
    const id = 'plugin.demo.openai_exchange_grant.max_in_flight'
    const entry = { name: 'demo', enabled: false }
    const grant = { endpoints: ['responses'] }

    expect(afterEmptying(id, { ...entry, openai_exchange_grant: { max_in_flight: 4 } })).toEqual({
      saved: [entry],
      previewed: [entry]
    })
    expect(afterEmptying(id, { ...entry, openai_exchange_grant: { ...grant, max_in_flight: 4 } })).toEqual({
      saved: [{ ...entry, openai_exchange_grant: grant }],
      previewed: [{ ...entry, openai_exchange_grant: grant }]
    })
  })

  it('still writes an emptied choice of a string setting, where an empty string can be a value', () => {
    const emptied = [{ name: 'demo', settings: { device: '' } }]

    expect(afterEmptying('plugin.demo.settings.device', { name: 'demo', settings: { device: 'MTL0' } })).toEqual({
      saved: emptied,
      previewed: emptied
    })
  })
})
