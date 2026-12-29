import '@testing-library/jest-dom/vitest'

import { QueryClient } from '@tanstack/react-query'
import { createMemoryHistory, createRouter, RouterProvider } from '@tanstack/react-router'
import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { AppProviders } from '@/app/providers/AppProviders'
import { routeTree } from '@/app/router/router'
import { navigateInConsole } from '@/features/plugins/web-ui/in-console-navigation'

// The route's page reads live data; hand it the fixture configuration.
vi.mock('@/features/configuration/api/use-config-query', async () => {
  const { CONFIGURATION_HARNESS } = await import('@/features/app-tabs/data')
  const query = { data: undefined, isFetching: false, refetch: async () => undefined }
  const result = {
    data: CONFIGURATION_HARNESS,
    isFetching: false,
    isError: false,
    isPending: false,
    modelsQuery: query,
    statusQuery: query,
    controlConfigQuery: query,
    applyDefaults: async () => null
  }
  return { useConfigQuery: () => result }
})

function carrackSection() {
  const section = screen.getByRole('button', { name: /collapse carrack/i }).closest('section')
  if (!section) throw new Error('Expected carrack section')
  return section
}

/** The configuration page on the console's own routes, with fixture data. */
async function renderConfigurationDraft() {
  const router = createRouter({
    routeTree,
    history: createMemoryHistory({ initialEntries: ['/configuration/local-deployment'] })
  })
  render(
    <AppProviders initialDataMode="harness" persistDataMode={false} queryClient={new QueryClient()}>
      <RouterProvider router={router} />
    </AppProviders>
  )
  const user = userEvent.setup()
  await screen.findByRole('button', { name: /collapse carrack/i }, { timeout: 20_000 })
  const carrack = carrackSection()
  await user.click(within(carrack).getByRole('radio', { name: 'pooled' }))
  return router
}

describe('plugin navigation with an unsaved configuration draft', () => {
  it.each(['/configuration', '/Configuration/unknown', '/configuration/%64efaults'])(
    'keeps the draft when a plugin opens %s',
    async (path) => {
      const router = await renderConfigurationDraft()

      act(() => navigateInConsole(router, path))
      expect(await screen.findByRole('heading', { name: /general settings/i }, { timeout: 10_000 })).toBeInTheDocument()

      act(() => navigateInConsole(router, '/configuration/local-deployment'))
      await screen.findByRole('button', { name: /collapse carrack/i }, { timeout: 10_000 })
      expect(within(carrackSection()).getByRole('radio', { name: 'pooled' })).toBeChecked()
    },
    30_000
  )
})
