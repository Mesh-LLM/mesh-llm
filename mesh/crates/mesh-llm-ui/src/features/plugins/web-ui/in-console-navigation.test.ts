import { createMemoryHistory, createRootRoute, createRoute, createRouter } from '@tanstack/react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { navigateInConsole, pluginPagePath } from '@/features/plugins/web-ui/in-console-navigation'
import { env } from '@/lib/env'

function testRouter(basepath = '/') {
  const root = createRootRoute()
  const routeTree = root.addChildren(
    ['/', '/chat', '/plugins/$pluginName/$pageId'].map((path) => createRoute({ getParentRoute: () => root, path }))
  )
  return createRouter({ routeTree, basepath, history: createMemoryHistory({ initialEntries: [basepath] }) })
}

describe('navigateInConsole', () => {
  const assign = vi.fn()

  beforeEach(() => {
    vi.stubGlobal('location', { ...window.location, assign })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    assign.mockReset()
  })

  it('opens a console page in place, keeping the query and hash', async () => {
    const router = testRouter()
    await router.load()

    navigateInConsole(router, '/plugins/capsules/evidence?focusExchangeKey=a%3Ab#top')

    await vi.waitFor(() => expect(router.history.location.pathname).toBe('/plugins/capsules/evidence'))
    expect(router.history.location.search).toBe('?focusExchangeKey=a%3Ab')
    expect(router.history.location.hash).toBe('#top')
    expect(assign).not.toHaveBeenCalled()
  })

  it.each(['/api/status', '/assets/app.js', '/nowhere', 'https://example.invalid/x', '//example.invalid/x'])(
    'loads %s in the browser',
    async (path) => {
      const router = testRouter()
      await router.load()

      navigateInConsole(router, path)

      expect(assign).toHaveBeenCalledWith(path)
      expect(router.history.location.pathname).toBe('/')
    }
  )

  it('keeps a non-root base path once', async () => {
    const original = env.routerBasePath
    env.routerBasePath = '/console'
    try {
      const router = testRouter('/console')
      await router.load()

      navigateInConsole(router, '/chat')

      await vi.waitFor(() => expect(router.history.location.pathname).toBe('/console/chat'))
      expect(assign).not.toHaveBeenCalled()
    } finally {
      env.routerBasePath = original
    }
  })

  it('falls back to a browser load without a router', () => {
    navigateInConsole(null, '/chat')

    expect(assign).toHaveBeenCalledWith('/chat')
  })

  it('encodes plugin page names', () => {
    expect(pluginPagePath('a b', 'c/d')).toBe('/plugins/a%20b/c%2Fd')
  })
})
