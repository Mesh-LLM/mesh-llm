import type { AnyRouter } from '@tanstack/react-router'
import { hrefWithBasePath } from '@/lib/env'

/** Whether `path` names a page of the console, as opposed to a file or API it
 *  serves, or another origin. */
function isConsoleRoute(router: AnyRouter, path: string): boolean {
  if (!path.startsWith('/') || path.startsWith('//')) return false
  const [, params, route] = router.getMatchedRoutes(path.split(/[?#]/, 1)[0])
  return route !== undefined && !params['**']
}

/** Opens a path a plugin asked for. Console pages open in place, so the shell
 *  and its status stay loaded; anything else is a normal browser load. */
export function navigateInConsole(router: AnyRouter | null | undefined, path: string): void {
  const href = hrefWithBasePath(path)
  if (router && isConsoleRoute(router, path)) {
    void router.navigate({ href })
    return
  }
  window.location.assign(path)
}

export function pluginPagePath(pluginName: string, pageId: string): string {
  return `/plugins/${encodeURIComponent(pluginName)}/${encodeURIComponent(pageId)}`
}
