import { expect, test } from '../fixtures/base'
import { DATA_MODE_STORAGE_KEY } from '@e2e/support/data-mode'

for (const viewport of [
  { width: 1440, height: 1000 },
  { width: 390, height: 844 }
]) {
  for (const theme of ['light', 'dark']) {
    test(`chat details stay folded at ${viewport.width}px in ${theme}`, async ({ page }, testInfo) => {
      await page.setViewportSize(viewport)
      await page.addInitScript(
        ({ key, theme }) => {
          localStorage.setItem(key, 'test')
          localStorage.setItem(
            'mesh-llm-ui-preview:feature-flags:v1',
            JSON.stringify({ chat: { transparencyTab: true } })
          )
          localStorage.setItem('mesh-llm-ui-preview:preferences:v1', JSON.stringify({ theme }))
        },
        { key: DATA_MODE_STORAGE_KEY, theme }
      )
      await page.goto('/chat')
      const transcript = page.getByTestId('chat-message-list')
      await expect(page.getByRole('textbox', { name: 'Prompt' })).toBeVisible()
      const details = transcript.getByRole('button', { name: 'Details' })
      await expect(details.first()).toBeVisible()
      for (const trigger of await details.all()) await expect(trigger).toHaveAttribute('aria-expanded', 'false')
      await expect(transcript.getByRole('button', { name: 'Inspect transparency' })).toHaveCount(0)
      await page.screenshot({ path: testInfo.outputPath('chat-quiet.png'), fullPage: true })
      const response = transcript
        .locator('article')
        .filter({ has: page.getByText('Assistant', { exact: true }) })
        .first()
      const trigger = response.getByRole('button', { name: 'Details' })
      await trigger.focus()
      await page.keyboard.press('Enter')
      await expect(trigger).toHaveAttribute('aria-expanded', 'true')
      await expect(response.getByRole('button', { name: /Inspect/ })).toBeVisible()
      await page.screenshot({ path: testInfo.outputPath('chat-details.png'), fullPage: true })
      await page.keyboard.press('Space')
      await expect(trigger).toHaveAttribute('aria-expanded', 'false')
      await expect(response.getByRole('button', { name: /Inspect/ })).toHaveCount(0)
    })
  }
}
