import type { AnyRouter } from '@tanstack/react-router'
import {
  isConfigurationTabId,
  resolveConfigurationTabAlias,
  type ConfigurationTabAvailability
} from '@/features/configuration/components/configuration-tab-ids'
import { hrefWithBasePath } from '@/lib/env'

/** Whether `path` names a page of the console, as opposed to a file or API it
 *  serves, or another origin. */
function isConsoleRoute(router: AnyRouter, path: string): boolean {
  if (!path.startsWith('/') || path.startsWith('//')) return false
  const [, params, route] = router.getMatchedRoutes(path.split(/[?#]/, 1)[0])
  return route !== undefined && !params['**']
}

/** The configuration page redirects a path that names no enabled tab, which remounts
 *  it and drops an unsaved draft, so such a path is given a real tab up front. The
 *  router decides what is a configuration path: it ignores case and decodes the tab. */
function withConfigurationTab(
  router: AnyRouter,
  path: string,
  availability: ConfigurationTabAvailability | undefined
): string {
  const pathname = path.split(/[?#]/, 1)[0]
  const [, params, route] = router.getMatchedRoutes(pathname)
  if (route?.fullPath !== '/configuration' && route?.fullPath !== '/configuration/$configurationTab') return path
  const enabled = isConfigurationTabId(resolveConfigurationTabAlias(params.configurationTab), availability)
  // Spelled canonically: the unsaved-changes blocker compares the path's case.
  return `/configuration/${enabled ? params.configurationTab : 'general'}${path.slice(pathname.length)}`
}

/** Opens a path a plugin asked for. Console pages open in place, so the shell
 *  and its status stay loaded; anything else is a normal browser load. */
export function navigateInConsole(
  router: AnyRouter | null | undefined,
  path: string,
  configurationTabs?: ConfigurationTabAvailability
): void {
  if (router && isConsoleRoute(router, path)) {
    void router.navigate({ href: hrefWithBasePath(withConfigurationTab(router, path, configurationTabs)) })
    return
  }
  window.location.assign(path)
}

export function pluginPagePath(pluginName: string, pageId: string): string {
  return `/plugins/${encodeURIComponent(pluginName)}/${encodeURIComponent(pageId)}`
}
