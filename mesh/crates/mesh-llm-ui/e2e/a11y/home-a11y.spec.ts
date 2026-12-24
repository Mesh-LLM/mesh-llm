import AxeBuilder from '@axe-core/playwright'
import { expect, test } from '../fixtures/base'

const routes = [
  { path: '/chat', name: 'chat workspace' },
  { path: '/configuration', name: 'plugin management' }
] as const

for (const route of routes) {
  test(`${route.name} has no detectable a11y violations`, async ({ page }) => {
    await page.goto(route.path)
    const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
    expect(results.violations).toEqual([])
  })
}
