import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ThreadMessage } from '@/features/app-tabs/types'
import {
  MAX_CHAT_CONVERSATIONS,
  MAX_CHAT_MESSAGE_BODY_CHARS,
  MAX_CHAT_THREAD_MESSAGES,
  clearChatState,
  loadChatState,
  saveChatState,
  trimThreadMessages,
  type ChatState
} from '@/features/chat/api/chat-storage'

type StoredChatStateEnvelope = {
  schemaVersion: 1
  savedAt: number
  recovery?: true
  state: ChatState
}

const mockStore = new Map<string, unknown>()
const putDelays: Promise<void>[] = []
/** What the store held after each finished write. */
const commits: string[] = []
let filePutAttempts = 0
let storeLimit = Infinity
let fileReadsFail = false
const LIVE_STATE_KEY = 'chat-state:live'
const LIVE_LOCAL_STORAGE_KEY = 'mesh-llm.chat-state.live'

/** Like IndexedDB, applies every change of a transaction or, when the store is full, none. */
function mockTransaction() {
  const changed = new Map(mockStore)
  const delays: Promise<void>[] = []
  return {
    store: {
      get: async (key: string) => changed.get(key),
      getAllKeys: async () => [...changed.keys()],
      put: async (value: unknown, key: string) => {
        if (!key.startsWith('chat-state')) filePutAttempts += 1
        delays.push(...putDelays.splice(0, 1))
        changed.set(key, value)
      },
      delete: async (key: string) => void changed.delete(key)
    },
    get done() {
      return Promise.all(delays).then(() => {
        const content = JSON.stringify([...changed.values()])
        if (content.length > storeLimit) throw new DOMException('Quota exceeded', 'QuotaExceededError')
        mockStore.clear()
        for (const [key, value] of changed) mockStore.set(key, value)
        commits.push(content)
      })
    }
  }
}

vi.mock('idb', () => ({
  openDB: vi.fn(async () => ({
    transaction: mockTransaction,
    get: vi.fn(async (_storeName: string, key: string) => {
      if (fileReadsFail && !key.startsWith('chat-state')) throw new DOMException('Read failed', 'UnknownError')
      return mockStore.get(key)
    }),
    getAllKeys: vi.fn(async () => [...mockStore.keys()]),
    put: vi.fn(async (_storeName: string, value: unknown, key: string) => {
      const tx = mockTransaction()
      await Promise.all([tx.store.put(value, key), tx.done])
    }),
    delete: vi.fn(async (_storeName: string, key: string) => {
      const tx = mockTransaction()
      await Promise.all([tx.store.delete(key), tx.done])
    })
  }))
}))

function buildState(id: string, title: string): ChatState {
  return {
    conversations: [{ id, title, subtitle: '', createdAt: Date.now(), updatedAt: String(Date.now()), messages: [] }],
    conversationGroups: [
      { title: 'Today', conversationIds: [id] },
      { title: 'Earlier', conversationIds: [] }
    ],
    threads: { [id]: [] },
    activeConversationId: id
  }
}

function buildDocumentState(id: string, value: string): ChatState {
  const state = buildState(id, 'Chat with a file')
  state.threads[id] = [
    {
      id: `${id}-message`,
      messageRole: 'user',
      timestamp: 'Now',
      body: 'Summarize this',
      documents: [{ value, mimeType: 'application/msword', fileName: 'report.doc' }]
    }
  ]
  return state
}

function buildStoredEnvelope(state: ChatState, savedAt: number, recovery = false): StoredChatStateEnvelope {
  return {
    schemaVersion: 1,
    savedAt,
    ...(recovery ? { recovery: true as const } : {}),
    state
  }
}

describe('chat-storage', () => {
  beforeEach(() => {
    mockStore.clear()
    putDelays.length = 0
    commits.length = 0
    filePutAttempts = 0
    storeLimit = Infinity
    fileReadsFail = false
    localStorage.clear()
  })

  it('stores live and harness chat state in separate scopes', async () => {
    const harnessState = buildState('harness-1', 'Harness conversation')
    const liveState = buildState('live-1', 'Live conversation')

    await saveChatState('harness', harnessState)
    await saveChatState('live', liveState)

    await expect(loadChatState('harness')).resolves.toEqual(harnessState)
    await expect(loadChatState('live')).resolves.toEqual(liveState)
  })

  it('restores the latest local conversation when reload happens before IndexedDB finishes saving', async () => {
    let releaseFirstWrite = () => {}
    putDelays.push(
      new Promise<void>((resolve) => {
        releaseFirstWrite = resolve
      })
    )
    const liveState = buildState('live-reload', 'Refresh-safe conversation')
    liveState.threads['live-reload'] = [
      { id: 'message-1', messageRole: 'user', timestamp: 'Now', body: 'This should survive Cmd-R' }
    ]

    const pendingSave = saveChatState('live', liveState)
    await Promise.resolve()

    await expect(loadChatState('live')).resolves.toMatchObject({
      conversations: [{ id: 'live-reload', title: 'Refresh-safe conversation' }],
      threads: { 'live-reload': [{ id: 'message-1', body: 'This should survive Cmd-R' }] },
      activeConversationId: 'live-reload'
    })

    releaseFirstWrite()
    await pendingSave
  })

  it('prefers a newer local conversation over stale IndexedDB during refresh recovery', async () => {
    const oldState = buildState('live-old', 'Old IndexedDB conversation')
    await saveChatState('live', oldState)

    let releaseNewWrite = () => {}
    putDelays.push(
      new Promise<void>((resolve) => {
        releaseNewWrite = resolve
      })
    )
    const newerState = buildState('live-new', 'New local conversation')
    newerState.threads['live-new'] = [
      { id: 'message-new', messageRole: 'assistant', timestamp: 'Later', body: 'Newest local reply' }
    ]

    const pendingSave = saveChatState('live', newerState)
    await Promise.resolve()

    await expect(loadChatState('live')).resolves.toMatchObject({
      conversations: [{ id: 'live-new', title: 'New local conversation' }],
      threads: { 'live-new': [{ id: 'message-new', body: 'Newest local reply' }] },
      activeConversationId: 'live-new'
    })

    releaseNewWrite()
    await pendingSave
  })

  it('queues refresh backfill so it cannot overwrite a newer save', async () => {
    const staleIndexedState = buildState('live-old', 'Old IndexedDB conversation')
    const localState = buildState('live-local', 'Local state to backfill')
    const newerState = buildState('live-newer', 'Newer saved state')
    newerState.threads['live-newer'] = [
      { id: 'newer-message', messageRole: 'user', timestamp: 'After reload', body: 'Newest user message' }
    ]
    mockStore.set(LIVE_STATE_KEY, buildStoredEnvelope(staleIndexedState, 1))
    localStorage.setItem(LIVE_LOCAL_STORAGE_KEY, JSON.stringify(buildStoredEnvelope(localState, 2)))

    let releaseBackfill = () => {}
    putDelays.push(
      new Promise<void>((resolve) => {
        releaseBackfill = resolve
      })
    )

    await expect(loadChatState('live')).resolves.toMatchObject({
      conversations: [{ id: 'live-local', title: 'Local state to backfill' }],
      activeConversationId: 'live-local'
    })

    const newerSave = saveChatState('live', newerState)
    await Promise.resolve()
    releaseBackfill()
    await newerSave

    const storedState = mockStore.get(LIVE_STATE_KEY) as StoredChatStateEnvelope | undefined
    expect(storedState?.state).toMatchObject({
      conversations: [{ id: 'live-newer', title: 'Newer saved state' }],
      threads: { 'live-newer': [{ id: 'newer-message', body: 'Newest user message' }] },
      activeConversationId: 'live-newer'
    })
  })

  it('does not promote quota recovery snapshots over full IndexedDB snapshots', async () => {
    const fullState = buildState('live-active', 'Full active conversation')
    fullState.conversations.push({
      id: 'live-secondary',
      title: 'Full secondary conversation',
      subtitle: '',
      createdAt: Date.now(),
      updatedAt: String(Date.now()),
      messages: []
    })
    fullState.conversationGroups[0]!.conversationIds.push('live-secondary')
    fullState.threads['live-active'] = [
      { id: 'active-message', messageRole: 'assistant', timestamp: 'Now', body: 'Active thread survives recovery' }
    ]
    fullState.threads['live-secondary'] = [
      { id: 'secondary-message', messageRole: 'user', timestamp: 'Earlier', body: 'Secondary thread must stay in IDB' }
    ]

    const originalSetItem = Storage.prototype.setItem
    const setItem = vi.spyOn(Storage.prototype, 'setItem')
    setItem.mockImplementation(function setItemWithQuotaFallback(this: Storage, key: string, value: string) {
      const parsedValue = JSON.parse(value) as Partial<StoredChatStateEnvelope>
      if (key === LIVE_LOCAL_STORAGE_KEY && parsedValue.recovery !== true) {
        throw new DOMException('Quota exceeded', 'QuotaExceededError')
      }
      return Reflect.apply(originalSetItem, this, [key, value])
    })

    try {
      await saveChatState('live', fullState)
    } finally {
      setItem.mockRestore()
    }

    await expect(loadChatState('live')).resolves.toMatchObject({
      conversations: [
        { id: 'live-active', title: 'Full active conversation' },
        { id: 'live-secondary', title: 'Full secondary conversation' }
      ],
      threads: {
        'live-active': [{ id: 'active-message', body: 'Active thread survives recovery' }],
        'live-secondary': [{ id: 'secondary-message', body: 'Secondary thread must stay in IDB' }]
      },
      activeConversationId: 'live-active'
    })
  })

  it('ignores malformed envelopes with non-finite timestamps', async () => {
    const indexedState = buildState('live-indexed', 'Valid IndexedDB state')
    const malformedLocalState = buildState('live-malformed', 'Malformed local state')
    mockStore.set(LIVE_STATE_KEY, buildStoredEnvelope(indexedState, 1))
    localStorage.setItem(
      LIVE_LOCAL_STORAGE_KEY,
      `{"schemaVersion":1,"savedAt":1e309,"state":${JSON.stringify(malformedLocalState)}}`
    )

    await expect(loadChatState('live')).resolves.toMatchObject({
      conversations: [{ id: 'live-indexed', title: 'Valid IndexedDB state' }],
      activeConversationId: 'live-indexed'
    })
    expect(localStorage.getItem(LIVE_LOCAL_STORAGE_KEY)).toBeNull()
  })

  it('prefers legacy local state over legacy IndexedDB state on timestamp ties', async () => {
    const legacyIndexedState = buildState('live-indexed-legacy', 'Legacy IndexedDB state')
    const legacyLocalState = buildState('live-local-legacy', 'Legacy local state')
    mockStore.set(LIVE_STATE_KEY, legacyIndexedState)
    localStorage.setItem(LIVE_LOCAL_STORAGE_KEY, JSON.stringify(legacyLocalState))

    await expect(loadChatState('live')).resolves.toMatchObject({
      conversations: [{ id: 'live-local-legacy', title: 'Legacy local state' }],
      activeConversationId: 'live-local-legacy'
    })
  })

  it('prunes threads for conversations beyond MAX_CHAT_CONVERSATIONS and normalizes active id', async () => {
    const conversations = Array.from({ length: MAX_CHAT_CONVERSATIONS + 5 }, (_, index) => ({
      id: `conv-${index}`,
      title: `Conversation ${index}`,
      subtitle: '',
      createdAt: Date.now(),
      updatedAt: String(Date.now()),
      messages: []
    }))
    const threads: Record<string, []> = {}
    for (const conversation of conversations) {
      threads[conversation.id] = []
    }
    const state: ChatState = {
      conversations,
      conversationGroups: [
        { title: 'Today', conversationIds: conversations.slice(0, 2).map((c) => c.id) },
        { title: 'Earlier', conversationIds: conversations.slice(2).map((c) => c.id) }
      ],
      threads,
      activeConversationId: conversations.at(-1)!.id
    }

    await saveChatState('live', state)

    const saved = await loadChatState('live')
    expect(saved?.conversations).toHaveLength(MAX_CHAT_CONVERSATIONS)
    expect(Object.keys(saved?.threads ?? {})).toHaveLength(MAX_CHAT_CONVERSATIONS)
    expect(saved?.activeConversationId).toBe(conversations[0]?.id)

    const retainedIds = new Set(saved?.conversations.map((c) => c.id))
    for (const groupedId of (saved?.conversationGroups ?? []).flatMap((g) => g.conversationIds)) {
      expect(retainedIds.has(groupedId)).toBe(true)
    }

    for (const orphanId of conversations.slice(MAX_CHAT_CONVERSATIONS).map((c) => c.id)) {
      expect(saved?.threads[orphanId]).toBeUndefined()
    }
  })

  it('bounds retained thread messages and oversized message text', async () => {
    const messages: ThreadMessage[] = Array.from({ length: MAX_CHAT_THREAD_MESSAGES + 5 }, (_, index) => ({
      id: `message-${index}`,
      messageRole: index % 2 === 0 ? 'user' : 'assistant',
      timestamp: `T${index}`,
      body: index === MAX_CHAT_THREAD_MESSAGES + 4 ? 'x'.repeat(MAX_CHAT_MESSAGE_BODY_CHARS + 1000) : `Body ${index}`,
      inspectMessage:
        index === MAX_CHAT_THREAD_MESSAGES + 4
          ? {
              kind: 'assistant',
              id: 'inspect-large',
              text: 'y'.repeat(MAX_CHAT_MESSAGE_BODY_CHARS + 1000),
              at: 'T-final',
              servedBy: 'local',
              route: [],
              model: 'model-a',
              receipt: 'receipt',
              metrics: { rttMs: 1, ttftMs: 1, throughput: '1 tok/s', tokens: 1 },
              decisions: [],
              trace: []
            }
          : undefined
    }))

    const trimmedMessages = trimThreadMessages(messages)
    expect(trimmedMessages).toHaveLength(MAX_CHAT_THREAD_MESSAGES)
    expect(trimmedMessages[0]?.id).toBe('message-5')
    expect(trimmedMessages.at(-1)?.body.length).toBeLessThanOrEqual(MAX_CHAT_MESSAGE_BODY_CHARS)
    expect(trimmedMessages.at(-1)?.body).toContain('Message truncated in local history')
    expect(trimmedMessages.at(-1)?.inspectMessage?.text.length).toBeLessThanOrEqual(MAX_CHAT_MESSAGE_BODY_CHARS)

    const state = buildState('live-1', 'Large thread')
    state.threads['live-1'] = messages
    await saveChatState('live', state)

    const saved = await loadChatState('live')
    expect(saved?.threads['live-1']).toHaveLength(MAX_CHAT_THREAD_MESSAGES)
    expect(saved?.threads['live-1']?.at(-1)?.body.length).toBeLessThanOrEqual(MAX_CHAT_MESSAGE_BODY_CHARS)
  })

  it('clears only the requested scope record', async () => {
    const harnessState = buildState('harness-1', 'Harness conversation')
    const liveState = buildState('live-1', 'Live conversation')

    await saveChatState('harness', harnessState)
    await saveChatState('live', liveState)
    await clearChatState('harness')

    await expect(loadChatState('harness')).resolves.toBeUndefined()
    await expect(loadChatState('live')).resolves.toEqual(liveState)
  })

  it('restores attached documents and writes each of them only once', async () => {
    const state = buildDocumentState('round-trip', 'FILECONTENT')

    await saveChatState('live', state)
    await saveChatState('live', state)

    await expect(loadChatState('live')).resolves.toEqual(state)
    expect(filePutAttempts).toBe(1)
    expect(JSON.stringify(mockStore.get(LIVE_STATE_KEY))).not.toContain('FILECONTENT')
    expect(localStorage.getItem(LIVE_LOCAL_STORAGE_KEY)).not.toContain('FILECONTENT')
  })

  it('saves and deletes a chat together with its file, never one without the other', async () => {
    await saveChatState('live', buildDocumentState('with-file', 'FILECONTENT'))
    await saveChatState('live', buildState('other', 'Without a file'))

    expect(commits.map((content) => [content.includes('with-file'), content.includes('FILECONTENT')])).toEqual([
      [true, true],
      [false, false]
    ])

    await saveChatState('live', buildDocumentState('with-file', 'FILECONTENT'))
    await clearChatState('live')
    expect(mockStore.size).toBe(0)
  })

  it('writes a file with the next save when the browser had no room for it at first', async () => {
    const state = buildDocumentState('retried', 'A'.repeat(2_000))
    storeLimit = 1_000
    await saveChatState('live', state)

    expect(mockStore.has(LIVE_STATE_KEY)).toBe(true)
    const [message] = (await loadChatState('live'))?.threads['retried'] ?? []
    expect(message).toMatchObject({ body: 'Summarize this', documents: [{ value: '', fileName: 'report.doc' }] })

    storeLimit = Infinity
    await saveChatState('live', state)
    await expect(loadChatState('live')).resolves.toEqual(state)
  })

  describe('while the store is full', () => {
    beforeEach(() => {
      vi.useFakeTimers({ toFake: ['performance', 'setTimeout', 'clearTimeout'] })
      storeLimit = 1_000
    })
    afterEach(async () => {
      storeLimit = Infinity
      await vi.advanceTimersByTimeAsync(60_000)
      await saveChatState('live', buildState('stored', 'Stored'))
      vi.useRealTimers()
    })

    it.each([1, 2])('stores the file of an idle chat once there is room, after %i failed saves', async (saves) => {
      const state = buildDocumentState('idle', 'A'.repeat(2_000))
      for (let count = 0; count < saves; count += 1) await saveChatState('live', state)

      storeLimit = Infinity
      await vi.advanceTimersByTimeAsync(60_000)
      await expect(loadChatState('live')).resolves.toEqual(state)
    })

    it('tries files that do not fit twice, then once a minute', async () => {
      const state = buildDocumentState('full', 'A'.repeat(2_000))
      for (let count = 0; count < 5; count += 1) await saveChatState('live', state)
      expect(filePutAttempts).toBe(2)

      await vi.advanceTimersByTimeAsync(5 * 60_000)
      for (let count = 0; count < 5; count += 1) await saveChatState('live', state)
      expect(filePutAttempts).toBe(7)
    })

    it('does not delete stored files when an idle chat tries again', async () => {
      const older = buildDocumentState('older', 'OLDERFILE')
      await saveChatState('live', older)
      const newer = buildDocumentState('newer', 'A'.repeat(2_000))
      storeLimit = 1_500
      await saveChatState('live', {
        ...newer,
        conversations: [...newer.conversations, ...older.conversations],
        threads: { ...newer.threads, ...older.threads }
      })

      // Just too little for what is stored now, but enough for the chats alone.
      storeLimit = JSON.stringify([...mockStore.values()]).length - 1
      await vi.advanceTimersByTimeAsync(60_000)
      const threads = (await loadChatState('live'))?.threads
      expect(threads?.['older']?.[0]?.documents?.[0]?.value).toBe('OLDERFILE')
    })

    it('does not put its chats over those another tab saved later', async () => {
      await saveChatState('live', buildDocumentState('idle-tab', 'A'.repeat(2_000)))
      vi.resetModules()
      const otherTab = await import('@/features/chat/api/chat-storage')
      const newer = buildState('other-tab', 'Newer')
      const { savedAt } = mockStore.get(LIVE_STATE_KEY) as StoredChatStateEnvelope
      vi.spyOn(Date, 'now').mockReturnValueOnce(savedAt + 1_000)
      await otherTab.saveChatState('live', newer)

      storeLimit = Infinity
      await vi.advanceTimersByTimeAsync(60_000)
      expect(mockStore.get(LIVE_STATE_KEY)).toMatchObject({ state: { activeConversationId: 'other-tab' } })
    })

    it('does not bring back chats that were cleared', async () => {
      await saveChatState('live', buildDocumentState('cleared', 'A'.repeat(2_000)))
      await clearChatState('live')

      storeLimit = Infinity
      await vi.advanceTimersByTimeAsync(60_000)
      expect([...mockStore.keys()]).toEqual([])
    })

    it('does not bring back chats that were cleared while they were being saved', async () => {
      const save = saveChatState('live', buildDocumentState('cleared', 'A'.repeat(2_000)))
      await Promise.all([save, clearChatState('live')])

      storeLimit = Infinity
      await vi.advanceTimersByTimeAsync(60_000)
      expect([...mockStore.keys()]).toEqual([])
    })

    it('does not bring back chats that another tab cleared', async () => {
      await saveChatState('live', buildDocumentState('cleared', 'A'.repeat(2_000)))
      vi.resetModules()
      const otherTab = await import('@/features/chat/api/chat-storage')
      await otherTab.clearChatState('live')

      storeLimit = Infinity
      await vi.advanceTimersByTimeAsync(60_000)
      expect([...mockStore.keys()]).toEqual([])
    })

    it('stores an idle chat over its older record when nothing of the last save fitted', async () => {
      await saveChatState('live', buildState('idle', 'Older'))
      const state = buildDocumentState('idle', 'A'.repeat(2_000))
      storeLimit = 0
      await saveChatState('live', state)

      storeLimit = Infinity
      await vi.advanceTimersByTimeAsync(60_000)
      await expect(loadChatState('live')).resolves.toEqual(state)
    })
  })

  it('keeps the files of other chats when a new file does not fit', async () => {
    const older = buildDocumentState('older', 'OLDERFILE')
    const newer = buildDocumentState('newer', 'A'.repeat(2_000))
    await saveChatState('live', older)
    storeLimit = 1_500
    const both = {
      ...newer,
      conversations: [...newer.conversations, ...older.conversations],
      threads: { ...newer.threads, ...older.threads }
    }
    await saveChatState('live', both)

    const threads = (await loadChatState('live'))?.threads
    expect(threads?.['newer']?.[0]?.documents?.[0]?.value).toBe('')
    expect(threads?.['older']?.[0]?.documents?.[0]?.value).toBe('OLDERFILE')

    storeLimit = Infinity
    await saveChatState('live', both)
    await expect(loadChatState('live')).resolves.toEqual(both)
  })

  it('gives up stored files when a growing chat needs their room', async () => {
    const state = buildDocumentState('growing', 'A'.repeat(2_000))
    await saveChatState('live', state)
    storeLimit = 3_000

    state.threads['growing']!.push({
      id: 'answer',
      messageRole: 'assistant',
      timestamp: 'Now',
      body: 'B'.repeat(1_500)
    })
    await saveChatState('live', state)

    expect(JSON.stringify(mockStore.get(LIVE_STATE_KEY))).toContain('B'.repeat(1_500))
    expect(JSON.stringify([...mockStore.values()])).not.toContain('AAAA')

    storeLimit = Infinity
    await saveChatState('live', state)
    await expect(loadChatState('live')).resolves.toEqual(state)
  })

  it('writes a file again after another tab has saved without it', async () => {
    const state = buildDocumentState('first-tab', 'FILECONTENT')
    await saveChatState('live', state)

    vi.resetModules()
    const otherTab = await import('@/features/chat/api/chat-storage')
    await otherTab.saveChatState('live', buildState('second-tab', 'Another tab'))
    expect(JSON.stringify([...mockStore.values()])).not.toContain('FILECONTENT')

    await saveChatState('live', state)
    await expect(loadChatState('live')).resolves.toEqual(state)
  })

  it('does not lose a file that could not be read once', async () => {
    const state = buildDocumentState('unreadable', 'FILECONTENT')
    await saveChatState('live', state)

    fileReadsFail = true
    const loaded = await loadChatState('live')
    expect(loaded?.threads['unreadable']?.[0]).toMatchObject({ body: 'Summarize this', documents: [{ value: '' }] })
    await saveChatState('live', loaded!)

    fileReadsFail = false
    await expect(loadChatState('live')).resolves.toEqual(state)
  })

  it('keeps files when a newer local copy replaces the stored chats', async () => {
    const state = buildDocumentState('backfilled', 'FILECONTENT')
    await saveChatState('live', state)
    const local = JSON.parse(localStorage.getItem(LIVE_LOCAL_STORAGE_KEY)!) as StoredChatStateEnvelope
    localStorage.setItem(LIVE_LOCAL_STORAGE_KEY, JSON.stringify({ ...local, savedAt: local.savedAt + 1 }))

    await expect(loadChatState('live')).resolves.toEqual(state)
    await vi.waitFor(() => expect(mockStore.get(LIVE_STATE_KEY)).toMatchObject({ savedAt: local.savedAt + 1 }))
    await expect(loadChatState('live')).resolves.toEqual(state)
  })

  it('keeps the files of the newest chats when all of them together are too large', async () => {
    const file = 'A'.repeat(20 * 1024 * 1024)
    const newest = buildDocumentState('newest', file)
    const older = buildDocumentState('older', file)
    await saveChatState('live', {
      ...newest,
      conversations: [...newest.conversations, ...older.conversations],
      threads: { ...newest.threads, ...older.threads }
    })

    const threads = (await loadChatState('live'))?.threads
    expect(threads?.['newest']?.[0]?.documents?.[0]?.value === file).toBe(true)
    expect(threads?.['older']?.[0]?.documents?.[0]?.value).toBe('')
  })

  it('counts files that could not be read when it makes room for a new one', async () => {
    const megabytes = (count: number) => 'A'.repeat(count * 1024 * 1024)
    const chats = (states: ChatState[]): ChatState => ({
      ...states[0]!,
      conversations: states.flatMap((state) => state.conversations),
      threads: Object.assign({}, ...states.map((state) => state.threads))
    })
    const stored = ['1', '2', '3'].map((id) => buildDocumentState(id, megabytes(10)))
    await saveChatState('live', chats(stored))

    fileReadsFail = true
    const unread = (await loadChatState('live'))!
    await saveChatState('live', chats([buildDocumentState('new', megabytes(10)), unread]))
    fileReadsFail = false

    const threads = (await loadChatState('live'))!.threads
    const sizes = ['new', '1', '2', '3'].map((id) => threads[id]?.[0]?.documents?.[0]?.value.length)
    expect(sizes).toEqual([10, 10, 10, 0].map((count) => count * 1024 * 1024))
  })

  it('serializes saves within a scope so older slow writes cannot overwrite newer state', async () => {
    let releaseFirstWrite = () => {}
    putDelays.push(
      new Promise<void>((resolve) => {
        releaseFirstWrite = resolve
      })
    )

    const partialState = buildState('live-1', 'Partial response')
    partialState.threads['live-1'] = [
      { id: 'partial', messageRole: 'assistant', timestamp: 'During stream', body: 'Partial' }
    ]
    const finalState = buildState('live-1', 'Final response')
    finalState.threads['live-1'] = [
      { id: 'final', messageRole: 'assistant', timestamp: 'Done', body: 'Final response' }
    ]

    const partialSave = saveChatState('live', partialState)
    const finalSave = saveChatState('live', finalState)

    await Promise.resolve()
    releaseFirstWrite()
    await Promise.all([partialSave, finalSave])

    await expect(loadChatState('live')).resolves.toMatchObject({
      conversations: [{ id: 'live-1', title: 'Final response' }],
      threads: { 'live-1': [{ id: 'final', body: 'Final response' }] }
    })
  })
})
