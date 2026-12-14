import { expect, test, type Page, type TestInfo } from '../fixtures/base'
import { DATA_MODE_STORAGE_KEY } from '@e2e/support/data-mode'

const API_ORIGIN = 'http://127.0.0.1:3131'
const CLIP_FIXTURE_PATH = decodeURIComponent(new URL('../fixtures/clip.mp3', import.meta.url).pathname)

const LIVE_STATUS = {
  node_id: '26d1bcf099',
  node_state: 'serving',
  model_name: 'unsloth/Qwen3.5-2B-GGUF:Q4_K_M',
  peers: [],
  models: [],
  my_vram_gb: 24,
  gpus: [],
  serving_models: [],
  hostname: '127.0.0.1',
  api_port: 9337,
  token:
    'eyJpZCI6IjI2ZDFiY2YwOTk4NTJiOGMzOWQ5NDZlNjQ3OTU0MGRhN2Y1OTI1YmM5YzExNmRjZmVmNmQ2NmNkZTU2MmRlNGEiLCJhZGRycyI6W3siUmVsYXkiOiJodHRwczovL3VzdzEtMi5yZWxheS5taWNoYWVsbmVhbGUubWVzaC1sbG0uaXJvaC5saW5rLi8ifSx7IklwIjoiMTAuNC4wLjE1NDo2Mzc3OCJ9LHsiSXAiOiIxMC40LjAuMTk4OjYzNzc4In0seyJJcCI6IjY0LjEzNy4xNTcuMTM5OjAifV19',
  llama_ready: true
}

const LIVE_MODELS = {
  mesh_models: [
    {
      name: 'Qwen3.5-2B-GGUF',
      status: 'ready',
      size_gb: 1.3,
      node_count: 1,
      capabilities: { vision: false, moe: false },
      quantization: 'Q4_K_M',
      context_length: 32768,
      family: 'qwen',
      tags: ['chat'],
      params_b: 2,
      disk_gb: 1.3
    }
  ]
}

type StreamScenario = {
  deltas?: string[]
  delayMs?: number
  pauseAfterChunkCount?: number
  failAfterChunkCount?: number
  errorMessage?: string
  status?: number
}

type BackendScenario = {
  statusPayload?: Record<string, unknown>
  modelsPayload?: Record<string, unknown>
  objectResponse?: {
    status: number
    body?: Record<string, unknown>
    errorMessage?: string
  }
  responseScenarios?: StreamScenario[]
}

type BackendState = {
  requestOrder: string[]
  objectRequests: Array<Record<string, unknown>>
  responseRequests: Array<Record<string, unknown>>
  responseAbortCount: number
}

function resolveAppUrl(pathname: string, testInfo: TestInfo) {
  const configuredBaseUrl = typeof testInfo.project.use.baseURL === 'string' ? testInfo.project.use.baseURL : undefined
  const env = typeof process !== 'undefined' && process.env ? process.env : {}
  const host = env.PLAYWRIGHT_HOST ?? '127.0.0.1'
  const port = env.PLAYWRIGHT_PORT ?? '5173'
  const baseUrl = configuredBaseUrl ?? `http://${host}:${port}`

  return new URL(pathname, baseUrl).toString()
}

async function installLiveBackend(page: Page, scenario: BackendScenario = {}) {
  await page.addInitScript(
    ({ storageKey, apiOrigin, statusPayload, modelsPayload, objectResponse, responseScenarios }) => {
      window.localStorage.setItem(storageKey, 'live')

      class MockEventSource {
        static readonly CONNECTING = 0
        static readonly OPEN = 1
        static readonly CLOSED = 2

        readonly CONNECTING = MockEventSource.CONNECTING
        readonly OPEN = MockEventSource.OPEN
        readonly CLOSED = MockEventSource.CLOSED
        readonly url: string
        readonly withCredentials = false
        readyState = MockEventSource.OPEN
        onopen: ((event: Event) => unknown) | null = null
        onmessage: ((event: MessageEvent<string>) => unknown) | null = null
        onerror: ((event: Event) => unknown) | null = null

        constructor(url: string | URL) {
          this.url = String(url)

          queueMicrotask(() => {
            const openHandler = this.onopen
            if (typeof openHandler === 'function') {
              openHandler(new Event('open'))
            }

            const messageHandler = this.onmessage
            if (typeof messageHandler === 'function') {
              messageHandler(new MessageEvent('message', { data: JSON.stringify(statusPayload) }))
            }
          })
        }

        addEventListener() {}
        removeEventListener() {}
        dispatchEvent() {
          return true
        }
        close() {
          this.readyState = MockEventSource.CLOSED
        }
      }

      Object.defineProperty(window, 'EventSource', {
        configurable: true,
        writable: true,
        value: MockEventSource
      })

      const backendState: {
        requestOrder: string[]
        objectRequests: Array<Record<string, unknown>>
        responseRequests: Array<Record<string, unknown>>
        responseAbortCount: number
      } = {
        requestOrder: [],
        objectRequests: [],
        responseRequests: [],
        responseAbortCount: 0
      }

      Object.defineProperty(window, '__liveParityBackendState', {
        configurable: true,
        writable: true,
        value: backendState
      })

      let resumeResponseStream: (() => void) | undefined
      Object.defineProperty(window, '__liveParityResumeResponseStream', {
        configurable: true,
        value: () => {
          if (!resumeResponseStream) throw new Error('No response stream is paused')
          const resume = resumeResponseStream
          resumeResponseStream = undefined
          resume()
        }
      })

      const originalFetch = window.fetch.bind(window)

      function jsonResponse(payload: unknown, status = 200) {
        return new Response(JSON.stringify(payload), {
          status,
          headers: { 'Content-Type': 'application/json' }
        })
      }

      window.fetch = async (input, init) => {
        const request = input instanceof Request ? input : new Request(input, init)
        const url = new URL(request.url, window.location.href)

        if (url.origin !== apiOrigin && url.origin !== window.location.origin) {
          return originalFetch(input, init)
        }

        if (url.pathname === '/api/status') {
          return jsonResponse(statusPayload)
        }

        if (url.pathname === '/api/models') {
          return jsonResponse(modelsPayload)
        }

        if (url.pathname === '/api/objects') {
          backendState.requestOrder.push('objects')
          backendState.objectRequests.push((await request.clone().json()) as Record<string, unknown>)

          const uploadStatus = objectResponse?.status ?? 200

          if (uploadStatus >= 400) {
            return jsonResponse(
              { error: { message: objectResponse?.errorMessage ?? `Upload failed: ${uploadStatus}` } },
              uploadStatus
            )
          }

          return jsonResponse(objectResponse?.body ?? { token: 'blob-token-123' }, uploadStatus)
        }

        if (url.pathname === '/api/responses') {
          backendState.requestOrder.push('responses')
          backendState.responseRequests.push((await request.clone().json()) as Record<string, unknown>)

          const scenarioIndex = backendState.responseRequests.length - 1
          const responseScenario = responseScenarios[scenarioIndex] ??
            responseScenarios[responseScenarios.length - 1] ?? { deltas: [] }
          const responseStatus = responseScenario.status ?? 200

          if (responseStatus >= 400) {
            return jsonResponse(
              { error: { message: responseScenario.errorMessage ?? `Chat request failed: ${responseStatus}` } },
              responseStatus
            )
          }

          const deltas = responseScenario.deltas ?? ['Streaming reply from mock backend']
          const delayMs = responseScenario.delayMs ?? 0

          return new Response(
            new ReadableStream({
              start(controller) {
                const encoder = new TextEncoder()
                let closed = false
                let chunkIndex = 0
                let timer: number | undefined

                const cleanup = () => {
                  resumeResponseStream = undefined
                  if (request.signal) {
                    request.signal.removeEventListener('abort', abortStream)
                  }
                  if (timer !== undefined) {
                    window.clearTimeout(timer)
                  }
                }

                const closeStream = () => {
                  if (closed) return
                  closed = true
                  cleanup()
                  controller.close()
                }

                const failStream = () => {
                  if (closed) return
                  closed = true
                  cleanup()
                  controller.error(new Error(responseScenario.errorMessage ?? 'Streaming request failed'))
                }

                const abortStream = () => {
                  backendState.responseAbortCount += 1
                  closeStream()
                }

                const pump = () => {
                  if (closed) return

                  if (request.signal?.aborted) {
                    abortStream()
                    return
                  }

                  if (
                    responseScenario.failAfterChunkCount !== undefined &&
                    chunkIndex === responseScenario.failAfterChunkCount
                  ) {
                    failStream()
                    return
                  }

                  if (chunkIndex < deltas.length) {
                    controller.enqueue(
                      encoder.encode(
                        `data: ${JSON.stringify({ type: 'response.output_text.delta', delta: deltas[chunkIndex] })}\n\n`
                      )
                    )
                    chunkIndex += 1
                    if (chunkIndex === responseScenario.pauseAfterChunkCount) {
                      resumeResponseStream = pump
                      return
                    }
                    timer = window.setTimeout(pump, delayMs)
                    return
                  }

                  controller.enqueue(encoder.encode('data: [DONE]\n\n'))
                  closeStream()
                }

                request.signal?.addEventListener('abort', abortStream, { once: true })
                pump()
              }
            }),
            {
              status: responseStatus,
              headers: { 'Content-Type': 'text/event-stream' }
            }
          )
        }

        return originalFetch(input, init)
      }
    },
    {
      storageKey: DATA_MODE_STORAGE_KEY,
      apiOrigin: API_ORIGIN,
      statusPayload: scenario.statusPayload ?? LIVE_STATUS,
      modelsPayload: scenario.modelsPayload ?? LIVE_MODELS,
      objectResponse: scenario.objectResponse ?? { status: 200, body: { token: 'blob-token-123' } },
      responseScenarios: scenario.responseScenarios ?? [{ deltas: ['Streaming reply from mock backend'] }]
    }
  )
}

async function readBackendState(page: Page): Promise<BackendState> {
  return page.evaluate(() => (window as unknown as { __liveParityBackendState: BackendState }).__liveParityBackendState)
}

test('live shell metadata shows status-backed API and operator-ready private invitation guidance', async ({
  page
}, testInfo) => {
  await installLiveBackend(page)

  await page.goto(resolveAppUrl('/chat', testInfo))
  await expect(page.getByRole('heading', { name: 'Chat', exact: true })).toBeVisible()

  await page.getByRole('button', { name: 'API target instructions' }).click()
  const apiCard = page.getByLabel('API access')
  await expect(page.getByRole('heading', { name: 'API access' })).toBeVisible()
  await expect(
    apiCard.getByText(`http://${LIVE_STATUS.hostname}:${LIVE_STATUS.api_port}/v1`, { exact: true })
  ).toBeVisible()
  await expect(
    apiCard.getByText(`curl http://${LIVE_STATUS.hostname}:${LIVE_STATUS.api_port}/v1/models`, { exact: true })
  ).toBeVisible()
  await expect(
    apiCard.getByText(`OPENAI_BASE_URL=http://${LIVE_STATUS.hostname}:${LIVE_STATUS.api_port}/v1`, { exact: true })
  ).toBeVisible()
  await expect(page.getByText('test harness')).toHaveCount(0)

  await page.getByRole('button', { name: 'Mesh join and invite instructions' }).click()
  const joinCard = page.getByLabel('Join or invite')
  await expect(page.getByRole('heading', { name: 'Join or invite' })).toBeVisible()
  await expect(joinCard.getByText(LIVE_STATUS.token, { exact: true })).toBeVisible()
  await expect(joinCard.getByText(`mesh-llm --auto --join ${LIVE_STATUS.token}`, { exact: true })).toBeVisible()
  await expect(joinCard.getByText(`mesh-llm client --join ${LIVE_STATUS.token}`, { exact: true })).toBeVisible()
  await expect(page.getByText('<mesh-invite-token>')).toHaveCount(0)
  await expect(joinCard.getByText('Invite token', { exact: true })).toBeVisible()
  await expect(joinCard.getByRole('button', { name: 'Copy Invite token' })).toBeEnabled()
  await expect(joinCard.getByRole('button', { name: 'Copy Auto join and serve command' })).toBeEnabled()
  await expect(joinCard.getByRole('button', { name: 'Copy Client-only join command' })).toBeEnabled()
})

for (const width of [1440, 390]) {
  test(`remote Console keeps native API guidance separate at ${width}px`, async ({ page }, testInfo) => {
    const localUrl = new URL(resolveAppUrl('/', testInfo))
    const remoteOrigin = `http://console.example.test:${localUrl.port}`
    await page.route(`${remoteOrigin}/**`, async (route) => {
      const upstream = new URL(route.request().url())
      upstream.hostname = localUrl.hostname
      await route.fulfill({ response: await route.fetch({ url: upstream.toString() }) })
    })
    await installLiveBackend(page, {
      statusPayload: { ...LIVE_STATUS, api_port: 9447, publication_state: 'public', mesh_name: 'lab-a' }
    })
    await page.setViewportSize({ width, height: 960 })
    await page.goto(`${remoteOrigin}/`)

    const connect = page.locator('section').filter({ has: page.getByRole('heading', { name: 'Connect', exact: true }) })
    await expect(connect.getByRole('paragraph').getByText('http://127.0.0.1:9337/v1', { exact: true })).toBeVisible()
    await expect(connect.getByText('configured target', { exact: true })).toBeVisible()
    await expect(page.getByText(/The Console URL serves browser Chat, not the inference API/)).toBeVisible()
    await expect(connect.getByText('mesh-llm serve --auto --discover=lab-a', { exact: true })).toBeVisible()
    const desktop = width >= 1024
    if (desktop) {
      await expect(page.getByRole('button', { name: 'API target instructions' })).toHaveCount(0)
      await page.getByRole('button', { name: 'Mesh join and invite instructions' }).click()
    } else {
      await page.getByRole('button', { name: 'Open navigation actions' }).click()
      await expect(page.getByRole('button', { name: /^API access/ })).toHaveCount(0)
      await page.getByRole('button', { name: /^Join mesh/ }).click()
    }
    const joinMenu = page.getByRole('dialog', { name: desktop ? 'Join or invite' : 'Navigation actions' })
    await expect(joinMenu.getByText('mesh-llm serve --auto --discover=lab-a', { exact: true })).toBeVisible()
    await expect(joinMenu.getByRole('button', { name: 'Copy Public mesh command' })).toBeEnabled()
    await expect(joinMenu.getByRole('button', { name: 'Copy Client-only join command' })).toHaveCount(0)
    await expect(page.getByText(`${remoteOrigin}/v1`, { exact: true })).toHaveCount(0)
    await expect(page.getByText('http://127.0.0.1:9447/v1', { exact: true })).toHaveCount(0)
    await page.screenshot({ path: testInfo.outputPath(`console-api-${width}.png`), fullPage: true })
  })
}

test('missing private invite token shows unavailable live shell guidance', async ({ page }, testInfo) => {
  const statusWithoutToken = { ...LIVE_STATUS, token: '' }
  await installLiveBackend(page, { statusPayload: statusWithoutToken })

  await page.goto(resolveAppUrl('/', testInfo))
  await page.getByRole('button', { name: 'Mesh join and invite instructions' }).click()

  const joinCard = page.getByLabel('Join or invite')
  await expect(joinCard.getByText('Invite token', { exact: true })).toBeVisible()
  await expect(joinCard.getByText('Invite token unavailable', { exact: true })).toBeVisible()
  await expect(joinCard.getByText('<mesh-invite-token>')).toHaveCount(0)
  await expect(joinCard.getByRole('button', { name: 'Copy Invite token' })).toBeDisabled()
  await expect(joinCard.getByRole('button', { name: 'Copy Auto join and serve command' })).toBeDisabled()
  await expect(joinCard.getByRole('button', { name: 'Copy Client-only join command' })).toBeDisabled()

  await page.getByRole('button', { name: 'API target instructions' }).click()
  await expect(page.getByRole('heading', { name: 'API access' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Mesh join and invite instructions' })).toBeEnabled()
})

test('live chat send, stream, stop, and retry work end to end', async ({ page }, testInfo) => {
  await installLiveBackend(page, {
    responseScenarios: [
      {
        deltas: ['Partial assistant reply', ' that should not finish'],
        delayMs: 250
      },
      {
        deltas: ['Retried assistant reply'],
        delayMs: 20
      }
    ]
  })

  await page.goto(resolveAppUrl('/chat', testInfo))
  await expect(page.getByRole('heading', { name: 'Chat', exact: true })).toBeVisible()

  await page.locator('#prompt-composer').fill('hello mesh')
  await page.getByTestId('chat-send').click()

  await expect(page.getByRole('button', { name: 'Stop', exact: true })).toBeVisible()
  await expect(page.getByText('Generating response…')).toBeVisible()
  await expect(page.getByText('Partial assistant reply')).toBeVisible()

  await page.getByRole('button', { name: 'Stop', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Send' })).toBeVisible()
  await expect(page.getByText('Partial assistant reply')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Retry last' })).toBeEnabled()

  await page.getByRole('button', { name: 'Retry last' }).click()

  await expect(page.getByText('Retried assistant reply')).toBeVisible()
  await expect(page.getByText('Partial assistant reply')).toHaveCount(0)

  const backendState = await readBackendState(page)
  expect(backendState.responseRequests).toHaveLength(2)
  expect(backendState.responseAbortCount).toBeGreaterThanOrEqual(1)
})

test('streaming failure leaves partial text and recoverable chat state', async ({ page }, testInfo) => {
  await installLiveBackend(page, {
    responseScenarios: [
      {
        deltas: ['Partial stream text'],
        delayMs: 50,
        failAfterChunkCount: 1,
        errorMessage: 'Streaming request failed after partial text'
      }
    ]
  })

  await page.goto(resolveAppUrl('/chat', testInfo))
  await expect(page.getByRole('heading', { name: 'Chat', exact: true })).toBeVisible()

  await page.locator('#prompt-composer').fill('hello mesh')
  await page.getByTestId('chat-send').click()

  await expect(page.getByText('Partial stream text')).toBeVisible()
  await expect(page.getByTestId('chat-send')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Retry last' })).toBeEnabled()
  await expect(page.getByText('Generating response…')).toHaveCount(0)
})

test('generated images decode after streaming, conversation switching and reload without entering follow-up input', async ({
  page
}, testInfo) => {
  // A real opaque 2x2 RGB PNG, rather than the non-image bytes used by DOM unit tests.
  const imageUrl =
    'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAD0lEQVR4nGNgaPgPQhAKACX2Bf2gcp/LAAAAAElFTkSuQmCC'
  const prompt = 'Generate a blue square'
  const caption = 'Here is your blue square.'
  const partialBody = `${caption}\n\n![Generated square](${imageUrl}`
  const completeBody = `${partialBody})`
  await page.route(
    (url) => url.pathname.startsWith('/api/'),
    (route) => route.fulfill({ json: [] })
  )
  await installLiveBackend(page, {
    responseScenarios: [{ deltas: [partialBody, ')'], pauseAfterChunkCount: 1 }, { deltas: ['The square is blue.'] }]
  })

  await page.goto(resolveAppUrl('/chat', testInfo))
  await page.locator('#prompt-composer').fill(prompt)
  await page.getByTestId('chat-send').click()

  await expect(page.getByText(caption, { exact: true })).toBeVisible()
  await expect(page.getByText('[Generated square]', { exact: true })).toBeVisible()
  await expect(page.getByRole('img', { name: 'Generated square' })).toHaveCount(0)
  await expect(page.getByTestId('chat-layout')).not.toContainText('base64')
  await page.evaluate(() =>
    (window as unknown as { __liveParityResumeResponseStream: () => void }).__liveParityResumeResponseStream()
  )

  const image = page.getByRole('img', { name: 'Generated square' })
  await expect(image).toHaveAttribute('src', imageUrl)
  await expect
    .poll(() =>
      image.evaluate((node: HTMLImageElement) => node.complete && node.naturalWidth === 2 && node.naturalHeight === 2)
    )
    .toBe(true)
  await expect(page.getByRole('button', { name: 'Stop', exact: true })).toHaveCount(0)

  await page.getByRole('button', { name: 'New', exact: true }).click()
  await expect(image).toHaveCount(0)
  await page.getByRole('navigation', { name: 'Conversations' }).getByRole('button').filter({ hasText: prompt }).click()
  await expect(image).toHaveAttribute('src', imageUrl)
  await expect
    .poll(() => image.evaluate((node: HTMLImageElement) => node.complete && node.naturalWidth === 2))
    .toBe(true)

  await page.locator('#prompt-composer').fill('What color is the square?')
  await page.getByTestId('chat-send').click()
  await expect(page.getByText('The square is blue.', { exact: true })).toBeVisible()
  const { responseRequests } = await readBackendState(page)
  expect(responseRequests).toHaveLength(2)
  expect(responseRequests[1]?.input).toEqual([
    { role: 'user', content: prompt },
    { role: 'assistant', content: `${caption}\n\n[Generated square]` },
    { role: 'user', content: 'What color is the square?' }
  ])
  expect(JSON.stringify(responseRequests[1])).not.toContain('data:image/')
  expect(JSON.stringify(responseRequests[1])).not.toContain('base64')

  await expect
    .poll(() =>
      page.evaluate((body) => {
        const stored = JSON.parse(window.localStorage.getItem('mesh-llm.chat-state.live') ?? 'null') as {
          state?: { threads?: Record<string, Array<{ body: string }>> }
        } | null
        return Object.values(stored?.state?.threads ?? {}).some((messages) =>
          messages.some((message) => message.body === body)
        )
      }, completeBody)
    )
    .toBe(true)
  await page.reload()
  await expect(image).toHaveAttribute('src', imageUrl)
  await expect
    .poll(() =>
      image.evaluate((node: HTMLImageElement) => node.complete && node.naturalWidth === 2 && node.naturalHeight === 2)
    )
    .toBe(true)
  await expect(page.getByText(caption, { exact: true })).toBeVisible()
})

test('live chat uploads an attachment before sending the parity request', async ({ page }, testInfo) => {
  await installLiveBackend(page)

  await page.goto(resolveAppUrl('/chat', testInfo))
  await expect(page.getByRole('heading', { name: 'Chat', exact: true })).toBeVisible()
  await expect(page.getByTestId('chat-send')).toBeVisible()

  await page.locator('input[type="file"]').setInputFiles(CLIP_FIXTURE_PATH)
  await expect(page.getByTestId('composer-attachments')).toContainText('clip.mp3')

  await page.locator('#prompt-composer').fill('Keep this prompt')
  await page.getByTestId('chat-send').click()

  await expect(page.getByText('Streaming reply from mock backend')).toBeVisible()

  const backendState = await readBackendState(page)
  expect(backendState.requestOrder).toEqual(['objects', 'responses'])
  expect(backendState.objectRequests).toHaveLength(1)
  expect(backendState.objectRequests[0]).toMatchObject({
    file_name: 'clip.mp3',
    mime_type: 'audio/mpeg'
  })

  expect(backendState.responseRequests).toHaveLength(1)
  expect(backendState.responseRequests[0]).toMatchObject({
    model: 'mesh',
    stream: true
  })

  const responseInput = backendState.responseRequests[0]?.input
  expect(Array.isArray(responseInput)).toBe(true)
  const userMessage = (responseInput as Array<Record<string, unknown>>).find((message) => message.role === 'user')
  expect(userMessage).toBeDefined()
  const content = userMessage?.content as Array<Record<string, unknown>>
  expect(content[0]).toEqual({ type: 'input_text', text: 'Keep this prompt' })
  expect(content[1]).toMatchObject({ type: 'input_audio' })
  expect(String(content[1]?.audio_url ?? '')).toMatch(/^mesh:\/\/blob\/[^/]+\/blob-token-123$/)
})

test('attachment upload failure keeps the prompt and skips the chat request', async ({ page }, testInfo) => {
  await installLiveBackend(page, {
    objectResponse: {
      status: 503,
      errorMessage: 'Upload backend unavailable'
    }
  })

  await page.goto(resolveAppUrl('/chat', testInfo))
  await expect(page.getByRole('heading', { name: 'Chat', exact: true })).toBeVisible()

  await page.locator('input[type="file"]').setInputFiles(CLIP_FIXTURE_PATH)
  await expect(page.getByTestId('composer-attachments')).toContainText('clip.mp3')

  await page.locator('#prompt-composer').fill('Keep this prompt')
  await page.getByTestId('chat-send').click()

  await expect(page.getByRole('alert')).toContainText('Upload failed: 503')
  await expect(page.locator('#prompt-composer')).toHaveValue('Keep this prompt')

  const backendState = await readBackendState(page)
  expect(backendState.requestOrder).toEqual(['objects'])
  expect(backendState.responseRequests).toHaveLength(0)
})
