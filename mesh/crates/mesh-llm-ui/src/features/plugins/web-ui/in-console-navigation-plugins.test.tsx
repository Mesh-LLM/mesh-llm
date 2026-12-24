import '@testing-library/jest-dom/vitest'

import { QueryClient } from '@tanstack/react-query'
import { createMemoryHistory, createRouter, RouterProvider } from '@tanstack/react-router'
import { act, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { AppProviders } from '@/app/providers/AppProviders'
import { routeTree } from '@/app/router/router'
import { navigateInConsole } from '@/features/plugins/web-ui/in-console-navigation'

describe('plugin navigation to the console plugin settings', () => {
  it.each(['/configuration', '/Configuration/unknown', '/configuration/%64efaults'])(
    'redirects the legacy configuration path %s to plugins',
    async (path) => {
      const router = createRouter({
        routeTree,
        history: createMemoryHistory({ initialEntries: ['/chat'] })
      })
      render(
        <AppProviders initialDataMode="harness" persistDataMode={false} queryClient={new QueryClient()}>
          <RouterProvider router={router} />
        </AppProviders>
      )
      await router.load()
      act(() => navigateInConsole(router, path))
      await waitFor(() => expect(router.state.location.pathname).toBe('/configuration/plugins'))
      expect(screen.queryByRole('button', { name: /collapse carrack/i })).not.toBeInTheDocument()
    }
  )
})
