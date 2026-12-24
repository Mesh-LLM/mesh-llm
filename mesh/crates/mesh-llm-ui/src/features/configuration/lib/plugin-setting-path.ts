import type { ConfigurationDefaultsSetting } from '@/features/app-tabs/types'

/** The plugin and the path inside its `[[plugin]]` entry that a plugin setting
 * writes, or `undefined` for a setting outside plugin entries. The path alone
 * can't tell a dot in a plugin name from a nested table, so without the name
 * from the schema there is no answer. */
export function parsePluginCanonicalPath({
  canonicalPath,
  pluginName
}: Pick<ConfigurationDefaultsSetting, 'canonicalPath' | 'pluginName'>):
  { pluginName: string; path: string[] } | undefined {
  const prefix = `plugin.${pluginName}.`
  if (!pluginName || !canonicalPath?.startsWith(prefix)) return undefined

  const path = canonicalPath.slice(prefix.length)
  // The host keeps a plugin-owned key whole, dots included: `settings."nested.key"`.
  if (path.startsWith('settings.')) return { pluginName, path: ['settings', path.slice('settings.'.length)] }
  return { pluginName, path: path.split('.') }
}
