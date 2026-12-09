import { expect, test } from '../fixtures/base'

test('the console opens Chat and links to plugin management', async ({ page }) => {
  await page.goto('/')
  await expect(page).toHaveURL(/\/chat$/)
  await expect(page.getByRole('textbox', { name: 'Prompt' })).toBeVisible()

  const navigation = page.getByRole('navigation', { name: 'Primary' })
  await expect(navigation.getByRole('link', { name: 'Chat', exact: true })).toHaveAttribute('aria-current', 'page')
  await navigation.getByRole('link', { name: 'Configuration' }).click()
  await expect(page).toHaveURL(/\/configuration\/plugins$/)
  await expect(page.getByRole('heading', { name: 'Plugins', level: 1 })).toBeVisible()
})
