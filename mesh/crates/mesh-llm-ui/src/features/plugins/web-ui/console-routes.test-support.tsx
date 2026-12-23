import { createMemoryHistory, createRouter, RouterContextProvider } from '@tanstack/react-router'
import { render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { routeTree } from '@/app/router/router'

/** Renders a subject beside the console's own route tree; it stays mounted across navigation. */
export function renderInConsoleRouter(subject: ReactNode) {
  const router = createRouter({ routeTree, history: createMemoryHistory({ initialEntries: ['/'] }) })
  render(<RouterContextProvider router={router}>{subject}</RouterContextProvider>)
  return router
}
