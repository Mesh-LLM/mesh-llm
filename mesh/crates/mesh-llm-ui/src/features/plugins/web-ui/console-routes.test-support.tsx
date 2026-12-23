import { createMemoryHistory, createRootRoute, createRoute, createRouter, RouterProvider } from '@tanstack/react-router'
import { render } from '@testing-library/react'
import type { ReactNode } from 'react'

/** Renders a subject inside a router with console routes; it stays mounted across navigation. */
export function renderInConsoleRouter(subject: ReactNode) {
  const root = createRootRoute({ component: () => subject })
  const routeTree = root.addChildren(
    ['/', '/logs', '/configuration/$configurationTab', '/plugins/$pluginName/$pageId'].map((path) =>
      createRoute({ getParentRoute: () => root, path, component: () => null })
    )
  )
  const router = createRouter({ routeTree, history: createMemoryHistory({ initialEntries: ['/'] }) })
  render(<RouterProvider router={router} />)
  return router
}
