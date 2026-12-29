import { expect, test, type Page } from '../fixtures/base'

test.skip(Boolean(process.env.MESH_LOGS_E2E_BASE_URL), 'Storage tests import the source module through Vite')

const storageModule = '/src/features/chat/api/chat-storage.ts'
const state = {
  conversations: [{ id: 'a', title: 'Saved chat', updatedAt: '1000' }],
  conversationGroups: [{ title: 'Today', conversationIds: ['a'] }],
  threads: { a: [{ id: 'message', messageRole: 'user', timestamp: 'Now', body: 'Keep this message' }] },
  activeConversationId: 'a'
}
const legacy = { id: 'chat-state', updatedAt: '1970-01-01T00:00:01Z', state }
const migrated = { schemaVersion: 1, savedAt: 1000, state }

async function readDatabase(page: Page, seed?: typeof legacy) {
  return page.evaluate(
    (seed) =>
      new Promise((resolve, reject) => {
        const open = indexedDB.open('mesh-llm-chat-db')
        open.onupgradeneeded = () => {
          if (seed) open.result.createObjectStore('state', { keyPath: 'id' }).put(seed)
        }
        open.onerror = () => reject(open.error)
        open.onsuccess = () => {
          const db = open.result
          const store = db.transaction('state').objectStore('state')
          const keys = store.getAllKeys()
          const records = store.getAll()
          store.transaction.oncomplete = () =>
            resolve({ version: db.version, keyPath: store.keyPath, keys: keys.result, records: records.result })
          store.transaction.onabort = () => reject(store.transaction.error)
          db.close()
        }
      }),
    seed
  )
}

const v1 = { version: 1, keyPath: 'id', keys: ['chat-state'], records: [legacy] }
const v2 = { version: 2, keyPath: null, keys: ['chat-state:live'], records: [migrated] }

test.beforeEach(async ({ page }) => {
  // Load the storage module through Vite without starting the console or its autosaves.
  await page.route('/storage-test', (route) => route.fulfill({ contentType: 'text/html', body: '<title>Chat</title>' }))
  await page.goto('/storage-test')
})

async function loadLive(page: Page) {
  return page.evaluate(async (path) => (await import(path)).loadChatState('live'), storageModule)
}

async function saveWithoutBackup(page: Page, chat: typeof state) {
  await page.evaluate(
    async ({ path, state }) => {
      await (await import(path)).saveChatState('live', state)
      localStorage.removeItem('mesh-llm.chat-state.live')
    },
    { path: storageModule, state: chat }
  )
}

test('upgrades v1 chats into live history even when harness opens first', async ({ page }) => {
  expect(await readDatabase(page, legacy)).toEqual(v1)
  expect(
    await page.evaluate(async (path) => (await import(path)).loadChatState('harness'), storageModule)
  ).toBeUndefined()
  expect(await readDatabase(page)).toEqual(v2)
  await page.reload()
  expect(await loadLive(page)).toEqual(state)
})

for (const [operation, key, expected] of [
  ['get', 'chat-state', v1],
  ['put', 'chat-state:live', v1],
  ['get', 'chat-state:live', v2]
] as const) {
  test(`aborting ${operation} of ${key} preserves history for retry`, async ({ page }) => {
    const errors: Error[] = []
    page.on('pageerror', (error) => errors.push(error))
    expect(await readDatabase(page, legacy)).toEqual(v1)
    const result = await page.evaluate(
      async ({ path, operation, key }) => {
        const { loadChatState, saveChatState } = await import(path)
        const original = IDBObjectStore.prototype[operation]
        let injected = 0
        IDBObjectStore.prototype[operation] = new Proxy(original, {
          apply(target, store, args) {
            const request = Reflect.apply(target, store, args)
            const matches = args[operation === 'get' ? 0 : 1] === key
            if (matches && store.name === 'state') {
              injected++
              store.transaction.abort()
            }
            return request
          }
        })
        const fallback = { conversations: [], conversationGroups: [], threads: {}, activeConversationId: '' }
        const loading = loadChatState('live')
        const saving = saveChatState('live', fallback)
        const loaded = await loading
        IDBObjectStore.prototype[operation] = original
        await saving
        await saveChatState('live', fallback)
        return { injected, loaded, local: localStorage.getItem('mesh-llm.chat-state.live') }
      },
      { path: storageModule, operation, key }
    )

    expect(result.injected).toBe(1)
    expect(await readDatabase(page)).toEqual(expected)
    expect(result.loaded).toBeUndefined()
    expect(result.local).toBeNull()
    expect(await loadLive(page)).toEqual(state)
    expect(await readDatabase(page)).toEqual(v2)
    const edited = { ...state, conversations: [{ ...state.conversations[0], title: 'Edited after retry' }] }
    await saveWithoutBackup(page, edited)
    await page.reload()
    expect(await loadLive(page)).toEqual(edited)
    expect(errors).toEqual([])
  })
}

test('saves and reopens a new live chat without a localStorage backup', async ({ page }) => {
  await page.evaluate(
    async ({ path, state }) => {
      const { loadChatState, saveChatState } = await import(path)
      await Promise.all([loadChatState('live'), saveChatState('live', state)])
      localStorage.removeItem('mesh-llm.chat-state.live')
    },
    { path: storageModule, state }
  )
  await page.reload()
  expect(await loadLive(page)).toEqual(state)
})

test('an open failure before upgrade protects unread chats until a successful retry', async ({ page }) => {
  expect(await readDatabase(page, legacy)).toEqual(v1)
  const result = await page.evaluate(async (path) => {
    const { loadChatState, saveChatState } = await import(path)
    const original = IDBFactory.prototype.open
    IDBFactory.prototype.open = () => {
      IDBFactory.prototype.open = original
      throw new DOMException('Transient open failure', 'UnknownError')
    }
    const loaded = await loadChatState('live')
    await saveChatState('live', { conversations: [], conversationGroups: [], threads: {}, activeConversationId: '' })
    return { loaded, local: localStorage.getItem('mesh-llm.chat-state.live') }
  }, storageModule)
  expect(result.loaded).toBeUndefined()
  expect(result.local).toBeNull()
  expect(await readDatabase(page)).toEqual(v1)
  expect(await loadLive(page)).toEqual(state)
  const edited = { ...state, conversations: [{ ...state.conversations[0], title: 'Edited after open retry' }] }
  await saveWithoutBackup(page, edited)
  await page.reload()
  expect(await loadLive(page)).toEqual(edited)
})

test('a clear wins over a save waiting for the initial read', async ({ page }) => {
  const backup = await page.evaluate(
    async ({ path, state }) => {
      const { loadChatState, saveChatState, clearChatState } = await import(path)
      const loading = loadChatState('live')
      const saving = saveChatState('live', state)
      await Promise.all([loading, saving, clearChatState('live')])
      return localStorage.getItem('mesh-llm.chat-state.live')
    },
    { path: storageModule, state }
  )
  expect(backup).toBeNull()
  await page.reload()
  expect(await loadLive(page)).toBeUndefined()
})

const offline = {
  conversations: [{ ...state.conversations[0], id: 'b', title: 'Offline' }],
  conversationGroups: [{ title: 'Today', conversationIds: ['b'] }],
  threads: { b: state.threads.a },
  activeConversationId: 'b'
}

async function blockDatabase(page: Page) {
  await page.addInitScript(() => {
    if (!localStorage.getItem('blocked')) return
    IDBFactory.prototype.open = () => {
      throw new DOMException('Internal error opening backing store', 'UnknownError')
    }
  })
  await page.evaluate(() => localStorage.setItem('blocked', 'true'))
  await page.reload()
}

async function saveLive(page: Page, chat: unknown) {
  await page.evaluate(async ({ path, chat }) => (await import(path)).saveChatState('live', chat), {
    path: storageModule,
    chat
  })
}

test('a new chat survives a transient open failure without replacing unread history', async ({ page }) => {
  expect(await readDatabase(page, legacy)).toEqual(v1)
  await page.evaluate(() => {
    const original = IDBFactory.prototype.open
    IDBFactory.prototype.open = () => {
      IDBFactory.prototype.open = original
      throw new DOMException('Transient open failure', 'UnknownError')
    }
  })
  expect(await loadLive(page)).toBeUndefined()
  await saveLive(page, offline)
  await page.reload()
  expect(await loadLive(page)).toMatchObject({
    conversations: [...offline.conversations, ...state.conversations],
    threads: { ...offline.threads, ...state.threads }
  })
})

const both = {
  ...state,
  conversations: [...state.conversations, ...offline.conversations],
  conversationGroups: [{ title: 'Today', conversationIds: ['a', 'b'] }],
  threads: { ...state.threads, ...offline.threads }
}

const empty = { conversations: [], conversationGroups: [], threads: {}, activeConversationId: '' }

test('a newer save in another tab supersedes an offline deletion during recovery', async ({ page }) => {
  await saveLive(page, state)
  await blockDatabase(page)
  expect(await loadLive(page)).toEqual(state)
  await saveLive(page, empty)
  await page.evaluate(() => localStorage.removeItem('blocked'))
  await page.reload()

  const newer = { ...state, threads: { a: [{ ...state.threads.a[0], body: 'Newer message' }] } }
  const recovered = await page.evaluate(
    async ({ path, newer }) => {
      // Independent module instances share the browser stores but have separate pending reads.
      const reader = await import(path)
      const writer = await import(path + '?other-tab')
      await writer.loadChatState('live')
      const loading = reader.loadChatState('live')
      await writer.saveChatState('live', newer)
      return loading
    },
    { path: storageModule, newer }
  )
  expect(recovered).toEqual(newer)
  await saveWithoutBackup(page, recovered)
  await page.reload()
  expect(await loadLive(page)).toEqual(newer)
})

test('deleting the only visible backup keeps chats that were only in IndexedDB', async ({ page }) => {
  await saveLive(page, both)
  await page.evaluate((backup) => localStorage.setItem('mesh-llm.chat-state.live', JSON.stringify(backup)), {
    ...migrated,
    recovery: true
  })
  await blockDatabase(page)
  expect(await loadLive(page)).toEqual(state)
  await saveLive(page, empty)
  await page.evaluate(() => localStorage.removeItem('blocked'))
  await page.reload()
  expect(await loadLive(page)).toEqual(offline)
})

for (const last of [false, true]) {
  test(`deleting the ${last ? 'last' : 'first'} backed-up chat while offline survives recovery`, async ({ page }) => {
    const before = last ? state : both
    const after = last ? empty : offline
    await saveLive(page, before)
    await blockDatabase(page)
    expect(await loadLive(page)).toEqual(before)
    await saveLive(page, after)
    await page.reload()
    expect(await loadLive(page)).toEqual(after)
    await saveLive(page, after)
    await page.evaluate(() => localStorage.removeItem('blocked'))
    await page.reload()
    expect(await loadLive(page)).toEqual(after)
  })
}

test('a blocked database still saves chats and preserves older history on recovery', async ({ page }) => {
  expect(await readDatabase(page, legacy)).toEqual(v1)
  await blockDatabase(page)
  expect(await loadLive(page)).toBeUndefined()
  await saveLive(page, offline)
  await page.reload()
  expect(await loadLive(page)).toEqual(offline)
  await page.evaluate(() => localStorage.removeItem('blocked'))
  await page.reload()
  expect(await loadLive(page)).toMatchObject({
    conversations: [...offline.conversations, ...state.conversations],
    threads: { ...offline.threads, ...state.threads }
  })
})
