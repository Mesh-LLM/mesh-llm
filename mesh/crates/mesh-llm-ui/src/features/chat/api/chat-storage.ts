import { openDB, type DBSchema, type IDBPDatabase } from 'idb'
import type { ConversationGroup, ThreadMessage } from '@/features/app-tabs/types'
import type { ChatConversation } from '@/features/chat/lib/chat-types'

export type ChatStorageScope = 'harness' | 'live'

export type ChatState = {
  conversations: ChatConversation[]
  conversationGroups: ConversationGroup[]
  threads: Record<string, ThreadMessage[]>
  activeConversationId: string
}

type StoredChatStateEnvelope = {
  schemaVersion: 1
  savedAt: number
  recovery?: true
  state: ChatState
}

type StoredChatStateRecord = ChatState | StoredChatStateEnvelope

/** Contents of the documents attached to one message, in the order of its `documents`. */
type StoredFiles = string[]

type ResolvedStoredChatState = {
  savedAt: number
  isRecovery: boolean
  state: ChatState
}

interface ChatDB extends DBSchema {
  state: {
    key: string
    value: StoredChatStateRecord | StoredFiles
  }
}

const CHAT_STATE_SCHEMA_VERSION = 1
const DB_NAME = 'mesh-llm-chat-db'
const DB_VERSION = 2
const STORE_NAME = 'state'
const STATE_KEYS: Record<ChatStorageScope, string> = {
  harness: 'chat-state:harness',
  live: 'chat-state:live'
}
/** Then the size and message id. Files don't fit in localStorage, and every save rewrites the chats' record. */
const FILE_KEY_PREFIXES: Record<ChatStorageScope, string> = {
  harness: 'chat-files:harness:',
  live: 'chat-files:live:'
}
const LOCAL_STORAGE_KEYS: Record<ChatStorageScope, string> = {
  harness: 'mesh-llm.chat-state.harness',
  live: 'mesh-llm.chat-state.live'
}
/**
 * Key used by the v1 schema (old UI) to store chat state.
 * The v1 store used `keyPath: "id"` and stored a wrapper object
 * `{ id: "chat-state", state: <ChatState>, updatedAt: ... }`.
 */
const V1_STATE_KEY = 'chat-state'
export const MAX_CHAT_CONVERSATIONS = 80
export const MAX_CHAT_THREAD_MESSAGES = 120
export const MAX_CHAT_MESSAGE_BODY_CHARS = 20_000
/** About four requests of the largest size the node accepts. */
const MAX_STORED_DOCUMENT_CHARS = 32 * 1024 * 1024
const TRUNCATED_MESSAGE_SUFFIX = '\n\n[Message truncated in local history to keep the browser responsive.]'
const LOCAL_STORAGE_RECOVERY_CONVERSATION_LIMIT = 80
const LOCAL_STORAGE_RECOVERY_THREAD_MESSAGES = 40
const LOCAL_STORAGE_RECOVERY_MESSAGE_BODY_CHARS = 4_000

const saveQueues: Record<ChatStorageScope, Promise<void>> = {
  harness: Promise.resolve(),
  live: Promise.resolve()
}
let lastSavedAt = 0
/** A streaming reply saves every two seconds, too often to offer a full store the same files each time. */
const FILE_RETRY_MS = 60_000
let failedFileWrites = 0
let nextFileWriteAt = 0
const fileRetryTimers: Partial<Record<ChatStorageScope, ReturnType<typeof setTimeout>>> = {}

function trimConversations(conversations: ChatConversation[]): ChatConversation[] {
  return conversations.length > MAX_CHAT_CONVERSATIONS ? conversations.slice(0, MAX_CHAT_CONVERSATIONS) : conversations
}

function trimTextValue(value: string): string {
  if (value.length <= MAX_CHAT_MESSAGE_BODY_CHARS) return value

  const preservedLength = Math.max(0, MAX_CHAT_MESSAGE_BODY_CHARS - TRUNCATED_MESSAGE_SUFFIX.length)
  return `${value.slice(0, preservedLength).trimEnd()}${TRUNCATED_MESSAGE_SUFFIX}`
}

function trimThreadMessage(message: ThreadMessage): ThreadMessage {
  const trimmedMessage: ThreadMessage = {
    ...message,
    body: trimTextValue(message.body)
  }

  if (message.inspectMessage) {
    trimmedMessage.inspectMessage = { ...message.inspectMessage, text: trimTextValue(message.inspectMessage.text) }
  }

  return trimmedMessage
}

export function trimThreadMessages(messages: ThreadMessage[]): ThreadMessage[] {
  const retainedMessages =
    messages.length > MAX_CHAT_THREAD_MESSAGES ? messages.slice(-MAX_CHAT_THREAD_MESSAGES) : messages
  return retainedMessages.map(trimThreadMessage)
}

function pruneConversationGroups(
  conversationGroups: ConversationGroup[],
  retainedConversationIds: Set<string>
): ConversationGroup[] {
  return conversationGroups.map((group) => ({
    ...group,
    conversationIds: group.conversationIds.filter((conversationId) => retainedConversationIds.has(conversationId))
  }))
}

function pruneThreads(
  threads: Record<string, ThreadMessage[]>,
  retainedConversationIds: Set<string>
): Record<string, ThreadMessage[]> {
  const prunedThreads: Record<string, ThreadMessage[]> = {}

  for (const conversationId of retainedConversationIds) {
    const messages = threads[conversationId]
    if (messages) {
      prunedThreads[conversationId] = trimThreadMessages(messages)
    }
  }

  return prunedThreads
}

function normalizeActiveConversationId(activeConversationId: string, conversations: ChatConversation[]): string {
  if (conversations.some((conversation) => conversation.id === activeConversationId)) {
    return activeConversationId
  }
  return conversations[0]?.id ?? ''
}

function prepareChatStateForStorage(state: ChatState): ChatState {
  const conversations = trimConversations(state.conversations)
  const retainedConversationIds = new Set(conversations.map((conversation) => conversation.id))
  return {
    ...state,
    conversations,
    conversationGroups: pruneConversationGroups(state.conversationGroups, retainedConversationIds),
    threads: pruneThreads(state.threads, retainedConversationIds),
    activeConversationId: normalizeActiveConversationId(state.activeConversationId, conversations)
  }
}

function mapThreadMessages(state: ChatState, map: (message: ThreadMessage) => ThreadMessage): ChatState {
  return {
    ...state,
    threads: Object.fromEntries(Object.entries(state.threads).map(([id, messages]) => [id, messages.map(map)]))
  }
}

/** Files by message id, those of the newest chats first. */
function collectFiles(state: ChatState): Map<string, StoredFiles> {
  const messages = state.conversations.flatMap(({ id }) => state.threads[id] ?? [])
  return new Map(
    messages.flatMap(({ id, documents }) => (documents ? [[id, documents.map(({ value }) => value)] as const] : []))
  )
}

/** Stored files by message id. The size is in the key, so a file that can't be read still counts towards the limit. */
function findStoredFiles(scope: ChatStorageScope, keys: string[]): Map<string, { key: string; size: number }> {
  const prefix = FILE_KEY_PREFIXES[scope]
  return new Map(
    keys
      .filter((key) => key.startsWith(prefix))
      .map((key) => {
        const [size = ''] = key.slice(prefix.length).split(':', 1)
        return [key.slice(prefix.length + size.length + 1), { key, size: Number(size) }]
      })
  )
}

function withDocumentContents(message: ThreadMessage, contents: StoredFiles = []): ThreadMessage {
  if (!message.documents) return message
  return {
    ...message,
    documents: message.documents.map((document, index) => ({ ...document, value: contents[index] ?? '' }))
  }
}

function nextSavedAt(): number {
  const now = Date.now()
  lastSavedAt = Math.max(now, lastSavedAt + 1)
  return lastSavedAt
}

function createStoredChatStateEnvelope(
  state: ChatState,
  savedAt = nextSavedAt(),
  options: { recovery?: boolean } = {}
): StoredChatStateEnvelope {
  return {
    schemaVersion: CHAT_STATE_SCHEMA_VERSION,
    savedAt,
    ...(options.recovery ? { recovery: true } : {}),
    state
  }
}

function localChatStorage(): Storage | undefined {
  if (typeof window === 'undefined') return undefined

  try {
    return window.localStorage
  } catch (error) {
    void error
    return undefined
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isThreadRecord(value: unknown): value is Record<string, ThreadMessage[]> {
  if (!isRecord(value)) return false

  return Object.values(value).every(
    (messages) => Array.isArray(messages) && messages.every((message) => isThreadMessage(message))
  )
}

function isChatConversation(value: unknown): value is ChatConversation {
  if (!isRecord(value)) return false

  return (
    typeof value.id === 'string' &&
    typeof value.title === 'string' &&
    (value.subtitle === undefined || typeof value.subtitle === 'string') &&
    (value.createdAt === undefined || typeof value.createdAt === 'number') &&
    typeof value.updatedAt === 'string' &&
    (value.messages === undefined || Array.isArray(value.messages))
  )
}

function isConversationGroup(value: unknown): value is ConversationGroup {
  if (!isRecord(value)) return false

  return (
    typeof value.title === 'string' &&
    Array.isArray(value.conversationIds) &&
    value.conversationIds.every((conversationId) => typeof conversationId === 'string')
  )
}

function isThreadMessage(value: unknown): value is ThreadMessage {
  if (!isRecord(value)) return false

  return (
    typeof value.id === 'string' &&
    (value.messageRole === 'user' || value.messageRole === 'assistant') &&
    typeof value.timestamp === 'string' &&
    typeof value.body === 'string'
  )
}

function isChatState(value: unknown): value is ChatState {
  if (!isRecord(value)) return false

  return (
    Array.isArray(value.conversations) &&
    value.conversations.every((conversation) => isChatConversation(conversation)) &&
    Array.isArray(value.conversationGroups) &&
    value.conversationGroups.every((group) => isConversationGroup(group)) &&
    isThreadRecord(value.threads) &&
    typeof value.activeConversationId === 'string'
  )
}

function isStoredChatStateEnvelope(value: unknown): value is StoredChatStateEnvelope {
  if (!isRecord(value)) return false

  return (
    value.schemaVersion === CHAT_STATE_SCHEMA_VERSION &&
    typeof value.savedAt === 'number' &&
    Number.isFinite(value.savedAt) &&
    (value.recovery === undefined || value.recovery === true) &&
    isChatState(value.state)
  )
}

function resolveStoredChatState(record: unknown): ResolvedStoredChatState | undefined {
  if (isStoredChatStateEnvelope(record)) {
    return {
      savedAt: record.savedAt,
      isRecovery: record.recovery === true,
      state: prepareChatStateForStorage(record.state)
    }
  }

  if (isChatState(record)) {
    return {
      savedAt: 0,
      isRecovery: false,
      state: prepareChatStateForStorage(record)
    }
  }

  return undefined
}

function newestStoredChatState(
  indexedState: ResolvedStoredChatState | undefined,
  localState: ResolvedStoredChatState | undefined
): ResolvedStoredChatState | undefined {
  if (!indexedState) return localState
  if (!localState) return indexedState
  if (localState.savedAt !== indexedState.savedAt) {
    return localState.savedAt > indexedState.savedAt ? localState : indexedState
  }
  if (localState.isRecovery !== indexedState.isRecovery) {
    return localState.isRecovery ? indexedState : localState
  }
  return localState
}

function trimTextForLocalRecovery(value: string): string {
  if (value.length <= LOCAL_STORAGE_RECOVERY_MESSAGE_BODY_CHARS) return value

  return `${value.slice(0, LOCAL_STORAGE_RECOVERY_MESSAGE_BODY_CHARS).trimEnd()}${TRUNCATED_MESSAGE_SUFFIX}`
}

function trimThreadMessageForLocalRecovery(message: ThreadMessage): ThreadMessage {
  const trimmedMessage: ThreadMessage = {
    ...message,
    body: trimTextForLocalRecovery(message.body)
  }

  if (message.inspectMessage) {
    trimmedMessage.inspectMessage = {
      ...message.inspectMessage,
      text: trimTextForLocalRecovery(message.inspectMessage.text)
    }
  }

  return trimmedMessage
}

function createLocalRecoveryState(state: ChatState): ChatState {
  const conversations = trimConversations(state.conversations).slice(0, LOCAL_STORAGE_RECOVERY_CONVERSATION_LIMIT)
  const retainedConversationIds = new Set(conversations.map((conversation) => conversation.id))
  const activeConversationId = normalizeActiveConversationId(state.activeConversationId, conversations)
  const threads: Record<string, ThreadMessage[]> = {}
  const activeThread = state.threads[activeConversationId]

  if (activeThread) {
    threads[activeConversationId] = activeThread
      .slice(-LOCAL_STORAGE_RECOVERY_THREAD_MESSAGES)
      .map(trimThreadMessageForLocalRecovery)
  }

  return {
    ...state,
    conversations,
    conversationGroups: pruneConversationGroups(state.conversationGroups, retainedConversationIds),
    threads,
    activeConversationId
  }
}

function loadLocalChatState(scope: ChatStorageScope): ResolvedStoredChatState | undefined {
  const storage = localChatStorage()
  if (!storage) return undefined

  try {
    const rawState = storage.getItem(LOCAL_STORAGE_KEYS[scope])
    if (!rawState) return undefined

    const parsedState: unknown = JSON.parse(rawState)
    const state = resolveStoredChatState(parsedState)
    if (state) return state

    storage.removeItem(LOCAL_STORAGE_KEYS[scope])
    return undefined
  } catch (error) {
    void error
    storage.removeItem(LOCAL_STORAGE_KEYS[scope])
    return undefined
  }
}

function saveLocalChatState(scope: ChatStorageScope, envelope: StoredChatStateEnvelope): void {
  const storage = localChatStorage()
  if (!storage) return

  try {
    storage.setItem(LOCAL_STORAGE_KEYS[scope], JSON.stringify(envelope))
  } catch (error) {
    void error

    try {
      storage.setItem(
        LOCAL_STORAGE_KEYS[scope],
        JSON.stringify(
          createStoredChatStateEnvelope(createLocalRecoveryState(envelope.state), envelope.savedAt, { recovery: true })
        )
      )
    } catch (recoveryError) {
      void recoveryError
    }
  }
}

function clearLocalChatState(scope: ChatStorageScope): void {
  const storage = localChatStorage()
  if (!storage) return
  try {
    storage.removeItem(LOCAL_STORAGE_KEYS[scope])
  } catch (error) {
    void error
  }
}

function v1SavedAt(value: unknown): number | undefined {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  if (typeof value !== 'string') return undefined

  const parsed = Date.parse(value)
  return Number.isFinite(parsed) ? parsed : undefined
}

async function readV1ChatState(): Promise<StoredChatStateEnvelope | undefined> {
  if (typeof indexedDB === 'undefined') return undefined

  return new Promise((resolve) => {
    let db: IDBDatabase | undefined
    const openRequest = indexedDB.open(DB_NAME)

    openRequest.onerror = () => resolve(undefined)
    openRequest.onupgradeneeded = () => {
      openRequest.transaction?.abort()
    }
    openRequest.onsuccess = () => {
      db = openRequest.result
      try {
        if (db.version >= DB_VERSION) {
          db.close()
          resolve(undefined)
          return
        }
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.close()
          resolve(undefined)
          return
        }

        const tx = db.transaction(STORE_NAME, 'readonly')
        const store = tx.objectStore(STORE_NAME)
        const getRequest = store.get(V1_STATE_KEY)

        getRequest.onsuccess = () => {
          db?.close()
          const record: unknown = getRequest.result
          if (!isRecord(record) || !isChatState(record.state)) {
            resolve(undefined)
            return
          }

          resolve(createStoredChatStateEnvelope(record.state, v1SavedAt(record.updatedAt)))
        }
        getRequest.onerror = () => {
          db?.close()
          resolve(undefined)
        }
      } catch {
        db?.close()
        resolve(undefined)
      }
    }
  })
}

let openPromise: Promise<IDBPDatabase<ChatDB>> | null = null

async function openChatDB(): Promise<IDBPDatabase<ChatDB>> {
  if (!openPromise) {
    openPromise = openChatDBOnce().catch((error) => {
      openPromise = null
      throw error
    })
  }
  return openPromise
}

async function openChatDBOnce(): Promise<IDBPDatabase<ChatDB>> {
  const migratedState = await readV1ChatState()

  const db = await openDB<ChatDB>(DB_NAME, DB_VERSION, {
    upgrade(database, oldVersion, _newVersion, transaction) {
      const hasExistingStore = oldVersion < 2 && database.objectStoreNames.contains(STORE_NAME)
      const shouldRecreateLegacyStore = hasExistingStore && transaction.objectStore(STORE_NAME).keyPath !== null

      if (shouldRecreateLegacyStore) {
        database.deleteObjectStore(STORE_NAME)
      }
      if (!database.objectStoreNames.contains(STORE_NAME)) {
        database.createObjectStore(STORE_NAME)
      }
    }
  })

  if (migratedState) {
    try {
      await db.put(STORE_NAME, migratedState, STATE_KEYS.live)
    } catch (error) {
      void error
    }
  }

  return db
}

export async function loadChatState(scope: ChatStorageScope): Promise<ChatState | undefined> {
  const localState = loadLocalChatState(scope)

  try {
    const db = await openChatDB()
    const indexedState = resolveStoredChatState(await db.get(STORE_NAME, STATE_KEYS[scope]))
    const selectedState = newestStoredChatState(indexedState, localState)
    if (
      selectedState &&
      selectedState === localState &&
      !selectedState.isRecovery &&
      (!indexedState || localState.savedAt > indexedState.savedAt)
    ) {
      queueChatStateWrite(scope, createStoredChatStateEnvelope(selectedState.state, selectedState.savedAt), {
        onlyIfNewer: true
      })
    }

    return selectedState && (await restoreFiles(db, scope, selectedState.state))
  } catch {
    return localState?.state
  }
}

/** A file that is gone or can't be read leaves its document empty, so a later load can still find it. */
async function restoreFiles(db: IDBPDatabase<ChatDB>, scope: ChatStorageScope, state: ChatState): Promise<ChatState> {
  const files = new Map<string, StoredFiles>()
  const storedFiles = findStoredFiles(scope, await db.getAllKeys(STORE_NAME).catch(() => []))
  await Promise.allSettled(
    [...storedFiles].map(async ([messageId, { key }]) => {
      const contents = await db.get(STORE_NAME, key)
      if (Array.isArray(contents)) files.set(messageId, contents)
    })
  )
  return mapThreadMessages(state, (message) => withDocumentContents(message, files.get(message.id)))
}

type ChatStateWrite = {
  scope: ChatStorageScope
  envelope: StoredChatStateEnvelope
  files: Map<string, StoredFiles>
  onlyIfNewer?: boolean
  isRetry?: boolean
}

/** Saves the chats and their files in one transaction, so that neither is ever stored or deleted alone. */
async function commitChatState(
  { scope, envelope, files, onlyIfNewer, isRetry }: ChatStateWrite,
  fileChanges: 'add' | 'keep' | 'drop'
): Promise<void> {
  const db = await openChatDB()
  const tx = db.transaction(STORE_NAME, 'readwrite')
  if (onlyIfNewer) {
    const currentState = resolveStoredChatState(await tx.store.get(STATE_KEYS[scope]))
    // No record means that the chats were cleared, maybe in another tab. A retry must not bring them back.
    if (currentState ? currentState.savedAt > envelope.savedAt : isRetry) return
  }

  const storedFiles = findStoredFiles(scope, await tx.store.getAllKeys())
  const staleKeys = new Set([...storedFiles.values()].map(({ key }) => key))
  const newFiles: [string, StoredFiles][] = []
  let room = MAX_STORED_DOCUMENT_CHARS
  for (const [messageId, contents] of fileChanges === 'drop' ? [] : files) {
    const stored = storedFiles.get(messageId)
    if (!stored && (fileChanges === 'keep' || !contents.every(Boolean))) continue
    const size = stored?.size ?? contents.reduce((total, content) => total + content.length, 0)
    if (size > room) continue
    room -= size
    if (stored) staleKeys.delete(stored.key)
    else newFiles.push([`${FILE_KEY_PREFIXES[scope]}${size}:${messageId}`, contents])
  }
  await Promise.all([
    ...[...staleKeys].map((key) => tx.store.delete(key)),
    ...newFiles.map(([key, contents]) => tx.store.put(contents, key)),
    tx.store.put(envelope, STATE_KEYS[scope]),
    tx.done
  ])
}

/** Saves the chats with new files. If that fails, an idle chat tries again too, not only the next save. */
async function addFiles(write: ChatStateWrite): Promise<boolean> {
  clearTimeout(fileRetryTimers[write.scope])
  if (performance.now() >= nextFileWriteAt) {
    try {
      await commitChatState(write, 'add')
      failedFileWrites = 0
      nextFileWriteAt = 0
      return true
    } catch {
      failedFileWrites += 1
      if (failedFileWrites > 1) nextFileWriteAt = performance.now() + FILE_RETRY_MS
    }
  }
  fileRetryTimers[write.scope] = setTimeout(
    () => queueWrite(write.scope, () => addFiles({ ...write, onlyIfNewer: true, isRetry: true })),
    FILE_RETRY_MS
  )
  return false
}

/** The chats matter more than their files: a store that is too full loses the new files first, then all of them. */
async function writeChatState(write: ChatStateWrite): Promise<void> {
  if (await addFiles(write)) return
  await commitChatState(write, 'keep')
    .catch(() => commitChatState(write, 'drop'))
    .catch(() => undefined)
}

function queueWrite(scope: ChatStorageScope, write: () => Promise<unknown>): Promise<void> {
  saveQueues[scope] = saveQueues[scope].then(write).then(() => undefined)
  return saveQueues[scope]
}

function queueChatStateWrite(
  scope: ChatStorageScope,
  envelope: StoredChatStateEnvelope,
  { files = collectFiles(envelope.state), onlyIfNewer }: Partial<ChatStateWrite> = {}
): Promise<void> {
  return queueWrite(scope, () => writeChatState({ scope, envelope, files, onlyIfNewer }))
}

export function saveChatState(scope: ChatStorageScope, state: ChatState): Promise<void> {
  const persistedState = prepareChatStateForStorage(state)
  const envelope = createStoredChatStateEnvelope(
    mapThreadMessages(persistedState, (message) => withDocumentContents(message))
  )
  saveLocalChatState(scope, envelope)
  return queueChatStateWrite(scope, envelope, { files: collectFiles(persistedState) })
}

export function clearChatState(scope: ChatStorageScope): Promise<void> {
  clearLocalChatState(scope)
  // Queued, because a save that is still running would write the chats again.
  return queueWrite(scope, async () => {
    try {
      const db = await openChatDB()
      const tx = db.transaction(STORE_NAME, 'readwrite')
      const fileKeys = (await tx.store.getAllKeys()).filter((key) => key.startsWith(FILE_KEY_PREFIXES[scope]))
      await Promise.all([...[STATE_KEYS[scope], ...fileKeys].map((key) => tx.store.delete(key)), tx.done])
    } catch (_) {
      void _
    }
  })
}
