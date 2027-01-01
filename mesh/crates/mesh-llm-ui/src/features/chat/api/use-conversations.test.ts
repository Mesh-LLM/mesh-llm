import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CHAT_HARNESS } from '@/features/app-tabs/data'
import { loadChatState, saveChatState, trimThreadMessages, type ChatState } from '@/features/chat/api/chat-storage'
import { useConversations } from '@/features/chat/api/use-conversations'

vi.mock('./chat-storage', () => ({
  MAX_CHAT_CONVERSATIONS: 80,
  trimThreadMessages: vi.fn((messages: Array<unknown>) => messages.map((message) => ({ ...(message as object) }))),
  loadChatState: vi.fn(),
  saveChatState: vi.fn()
}))

function cloneHarness() {
  return JSON.parse(JSON.stringify(CHAT_HARNESS)) as typeof CHAT_HARNESS
}

function deferChatLoad() {
  let finish!: (value: ChatState) => void
  vi.mocked(loadChatState).mockReturnValueOnce(new Promise((resolve) => (finish = resolve)))
  return finish
}

describe('useConversations', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.useRealTimers()
    vi.mocked(loadChatState).mockResolvedValue(undefined)
    vi.mocked(saveChatState).mockResolvedValue(undefined)
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('keeps a chat created while live history is loading', async () => {
    const fallback = { ...cloneHarness(), conversations: [], conversationGroups: [], threads: {} }
    const finish = deferChatLoad()
    const { result } = renderHook(() => useConversations(fallback, 'live'))
    act(() => result.current.createConversation('new-live'))
    await act(async () => {
      finish({ ...cloneHarness(), activeConversationId: 'c2' })
    })
    expect(result.current.activeConversationId).toBe('new-live')
    expect(result.current.conversations.map(({ id }) => id)).toEqual([
      'new-live',
      ...CHAT_HARNESS.conversations.map(({ id }) => id)
    ])
    expect(saveChatState).toHaveBeenLastCalledWith('live', expect.objectContaining({ threads: result.current.threads }))
  })

  it('keeps a pending rename without replacing the saved messages or importing other fixtures', async () => {
    const fallback = cloneHarness()
    const finish = deferChatLoad()
    const { result } = renderHook(() => useConversations(fallback, 'harness'))
    act(() => result.current.renameConversation('c1', 'My title'))
    const saved = { id: 'saved', messageRole: 'user' as const, body: 'Saved earlier', timestamp: 'Yesterday' }
    await act(async () => {
      finish({
        conversations: [{ id: 'c1', title: 'Old title', updatedAt: 'Yesterday', subtitle: 'Saved subtitle' }],
        conversationGroups: [],
        threads: { c1: [saved] },
        activeConversationId: 'c1'
      })
    })

    expect(result.current.conversations).toMatchObject([{ id: 'c1', title: 'My title', subtitle: 'Saved subtitle' }])
    expect(result.current.threads).toEqual({ c1: [saved] })
    expect(saveChatState).toHaveBeenLastCalledWith(
      'harness',
      expect.objectContaining({ conversations: result.current.conversations, threads: { c1: [saved] } })
    )
  })

  it('applies thread edits and deletions in order when matching chats finish loading', async () => {
    const fallback = cloneHarness()
    const finish = deferChatLoad()
    const { result } = renderHook(() => useConversations(fallback, 'harness'))
    const message = { id: 'm', messageRole: 'user' as const, body: 'New prompt', timestamp: 'Now' }
    act(() => {
      result.current.updateThread('c2', [message])
      result.current.renameConversation('c2', 'New name')
      result.current.deleteConversation('c1')
    })
    await act(async () => finish({ ...cloneHarness(), activeConversationId: 'c1' }))

    expect(result.current.conversations).toMatchObject([{ id: 'c2', title: 'New name' }])
    expect(result.current.activeConversationId).toBe('c2')
    expect(result.current.threads).toEqual({ c2: [message] })
    expect(saveChatState).toHaveBeenLastCalledWith(
      'harness',
      expect.objectContaining({ activeConversationId: 'c2', threads: { c2: [message] } })
    )
  })

  it('keeps a deletion during a same-scope refresh of previously saved live chats', async () => {
    const live = { ...cloneHarness(), conversations: [], conversationGroups: [], threads: {} }
    const saved = { ...cloneHarness(), activeConversationId: 'c1' }
    vi.mocked(loadChatState).mockResolvedValueOnce(saved)
    const { result, rerender } = renderHook((data) => useConversations(data, 'live'), { initialProps: live })
    await waitFor(() => expect(result.current.activeConversationId).toBe('c1'))
    const finish = deferChatLoad()
    rerender({ ...live })
    act(() => result.current.deleteConversation('c1'))
    await act(async () => finish(saved))
    expect(result.current.conversations.map(({ id }) => id)).toEqual(['c2'])
    expect(saveChatState).toHaveBeenLastCalledWith(
      'live',
      expect.objectContaining({ activeConversationId: 'c2', threads: { c2: saved.threads.c2 } })
    )
  })

  it('ignores a pending selection that no longer exists when the other scope is open', async () => {
    const harness = cloneHarness()
    const live = { ...cloneHarness(), conversations: [], conversationGroups: [], threads: {} }
    const saved = cloneHarness()
    saved.conversations[1].id = 'c3'
    const finish = deferChatLoad()
    const { result, rerender } = renderHook(
      (scope: 'live' | 'harness') => useConversations(scope === 'live' ? live : harness, scope),
      { initialProps: 'harness' as 'live' | 'harness' }
    )
    act(() => result.current.selectConversation('c2'))
    rerender('live')
    vi.mocked(saveChatState).mockClear()
    const history = { ...saved, activeConversationId: 'c3' }
    await act(async () => finish(history))
    expect(result.current.activeConversationId).toBe('')
    expect(saveChatState).not.toHaveBeenCalled()
    vi.mocked(loadChatState).mockResolvedValueOnce(history)
    await act(async () => rerender('harness'))
    expect(result.current.activeConversationId).toBe('c3')
  })

  it('saves only a newly created chat when the stored history was explicitly emptied', async () => {
    const fallback = cloneHarness()
    const finish = deferChatLoad()
    const { result } = renderHook(() => useConversations(fallback, 'harness'))
    act(() => result.current.createConversation('new'))
    await act(async () => finish({ conversations: [], conversationGroups: [], threads: {}, activeConversationId: '' }))
    expect(result.current.conversations.map(({ id }) => id)).toEqual(['new'])
    expect(saveChatState).toHaveBeenLastCalledWith(
      'harness',
      expect.objectContaining({ activeConversationId: 'new', threads: { new: [] } })
    )
  })

  it('keeps the latest streamed message and restored history when React batches edits with hydration', async () => {
    const fallback = { ...cloneHarness(), conversations: [], conversationGroups: [], threads: {} }
    const finish = deferChatLoad()
    const { result } = renderHook(() => useConversations(fallback, 'live'))
    act(() => result.current.createConversation('stream'))
    const message = { id: 'm', messageRole: 'assistant' as const, body: 'Answer', timestamp: 'Now' }
    await act(async () => {
      result.current.updateThread('stream', [{ ...message, body: 'An' }])
      result.current.updateThread('stream', [message])
      finish({ ...cloneHarness(), activeConversationId: 'c2' })
    })

    const threads = { ...CHAT_HARNESS.threads, stream: [message] }
    expect(result.current.activeConversationId).toBe('stream')
    expect(result.current.threads).toEqual(threads)
    expect(saveChatState).toHaveBeenLastCalledWith('live', expect.objectContaining({ threads }))
  })

  it('keeps edits batched with a fallback refresh when storage is empty', async () => {
    const original = cloneHarness()
    const updated = cloneHarness()
    updated.conversations[0].title = 'Changed fixture'
    const { result, rerender } = renderHook((data) => useConversations(data, 'harness'), { initialProps: original })
    await act(async () => {
      await Promise.resolve()
    })
    let finish!: () => void
    vi.mocked(loadChatState).mockReturnValueOnce(new Promise((resolve) => (finish = () => resolve(undefined))))
    rerender(updated)
    const message = { id: 'm', messageRole: 'assistant' as const, body: 'Answer', timestamp: 'Now' }
    await act(async () => {
      result.current.createConversation('stream')
      result.current.updateThread('stream', [message])
      finish()
    })
    expect(result.current.threads.stream).toEqual([message])
    expect(saveChatState).toHaveBeenLastCalledWith(
      'harness',
      expect.objectContaining({ threads: result.current.threads })
    )
  })

  it('keeps harness chats out of live history when both reads are pending during a round trip', async () => {
    const live = { ...cloneHarness(), conversations: [], conversationGroups: [], threads: {} }
    const harness = cloneHarness()
    let finish!: (value: ChatState) => void
    const history = new Promise<ChatState>((resolve) => (finish = resolve))
    vi.mocked(loadChatState).mockImplementation((scope) => (scope === 'live' ? history : new Promise(() => {})))
    const { result, rerender } = renderHook(
      (scope: 'live' | 'harness') => useConversations(scope === 'live' ? live : harness, scope),
      { initialProps: 'live' as 'live' | 'harness' }
    )
    rerender('harness')
    act(() => result.current.createConversation('harness-only'))
    rerender('live')
    await act(async () => {
      finish({ ...cloneHarness(), activeConversationId: 'c2' })
    })
    expect(result.current.threads).not.toHaveProperty('harness-only')
    expect(result.current.activeConversationId).toBe('c2')
    expect(saveChatState).not.toHaveBeenCalledWith('live', expect.anything())
  })

  it.each(['before', 'after'])(
    'saves new live messages when history resolves %s returning from the harness',
    async (timing) => {
      const returnFirst = timing === 'after'
      const live = { ...cloneHarness(), conversations: [], conversationGroups: [], threads: {} }
      const harness = cloneHarness()
      let finish!: (value: ChatState) => void
      const history = new Promise<ChatState>((resolve) => (finish = resolve))
      vi.mocked(loadChatState).mockImplementation((scope) => (scope === 'live' ? history : new Promise(() => {})))
      const { result, rerender } = renderHook(
        (scope: 'live' | 'harness') => useConversations(scope === 'live' ? live : harness, scope),
        { initialProps: 'live' as 'live' | 'harness' }
      )
      act(() => result.current.createConversation('live-only'))
      const messages = [{ id: 'm', messageRole: 'user' as const, body: 'Keep this live edit', timestamp: 'Now' }]
      act(() => result.current.updateThread('live-only', messages))
      rerender('harness')
      act(() => result.current.createConversation('harness-only'))
      if (returnFirst) rerender('live')
      vi.mocked(saveChatState).mockClear()
      await act(async () => {
        finish({ ...cloneHarness(), activeConversationId: 'c2' })
      })
      expect(result.current.activeConversationId).toBe(returnFirst ? 'live-only' : 'harness-only')
      expect(result.current.threads).not.toHaveProperty(returnFirst ? 'harness-only' : 'live-only')
      expect(saveChatState).toHaveBeenCalledWith(
        'live',
        expect.objectContaining({
          activeConversationId: 'live-only',
          threads: { ...CHAT_HARNESS.threads, 'live-only': messages }
        })
      )
      if (!returnFirst) {
        // Reopening live history reads the merged save, not the original pending snapshot.
        const saved = vi.mocked(saveChatState).mock.calls.findLast(([scope]) => scope === 'live')
        vi.mocked(loadChatState).mockResolvedValueOnce(saved?.[1])
        await act(async () => rerender('live'))
        expect(result.current.activeConversationId).toBe('live-only')
        expect(result.current.threads['live-only']).toEqual(messages)
        expect(result.current.threads).not.toHaveProperty('harness-only')
      }
    }
  )

  it('restores the persisted active conversation id on hydration', async () => {
    const persistedState: ChatState = {
      conversations: [...cloneHarness().conversations].reverse(),
      conversationGroups: cloneHarness().conversationGroups,
      threads: cloneHarness().threads,
      activeConversationId: 'c2'
    }
    vi.mocked(loadChatState).mockResolvedValue(persistedState)

    const { result } = renderHook(() => useConversations(cloneHarness(), 'harness'))

    await waitFor(() => {
      expect(result.current.activeConversationId).toBe('c2')
      expect(result.current.conversations[0]?.id).toBe('c2')
    })
  })

  it('restores the persisted live-scoped selection with its thread on hydration', async () => {
    const persistedState: ChatState = {
      conversations: [
        {
          id: 'live-a',
          title: 'Live first',
          subtitle: '',
          createdAt: Date.now(),
          updatedAt: String(Date.now()),
          messages: []
        },
        {
          id: 'live-b',
          title: 'Live selected',
          subtitle: '',
          createdAt: Date.now(),
          updatedAt: String(Date.now()),
          messages: []
        }
      ],
      conversationGroups: [
        { title: 'Today', conversationIds: ['live-a', 'live-b'] },
        { title: 'Earlier', conversationIds: [] }
      ],
      threads: {
        'live-a': [{ id: 'msg-a', messageRole: 'assistant', timestamp: 'Now', body: 'Wrong thread' }],
        'live-b': [{ id: 'msg-b', messageRole: 'assistant', timestamp: 'Later', body: 'Live thread survives reload' }]
      },
      activeConversationId: 'live-b'
    }
    vi.mocked(loadChatState).mockResolvedValue(persistedState)

    const { result } = renderHook(() => useConversations(cloneHarness(), 'live'))

    await waitFor(() => {
      expect(result.current.activeConversationId).toBe('live-b')
      expect(result.current.threads['live-b']?.[0]?.body).toBe('Live thread survives reload')
      expect(result.current.threads['live-a']?.[0]?.body).toBe('Wrong thread')
    })
  })

  it('normalizes restored conversation groups with a rolling 24-hour Earlier cutoff', async () => {
    const now = Date.now()
    const stillToday = new Date(now - 23 * 60 * 60 * 1000).toISOString()
    const earlier = new Date(now - 24 * 60 * 60 * 1000 - 1).toISOString()
    vi.mocked(loadChatState).mockResolvedValue({
      conversations: [
        { id: 'now', title: 'Now', subtitle: '', createdAt: now, updatedAt: new Date(now).toISOString(), messages: [] },
        { id: 'still-today', title: 'Still today', subtitle: '', createdAt: now, updatedAt: stillToday, messages: [] },
        { id: 'earlier', title: 'Earlier', subtitle: '', createdAt: now, updatedAt: earlier, messages: [] }
      ],
      conversationGroups: [
        { title: 'Today', conversationIds: ['now'] },
        { title: 'Earlier', conversationIds: ['still-today', 'earlier'] }
      ],
      threads: { now: [], 'still-today': [], earlier: [] },
      activeConversationId: 'now'
    })

    const { result } = renderHook(() => useConversations(cloneHarness(), 'live'))

    await waitFor(() => {
      expect(result.current.conversationGroups).toEqual([
        { title: 'Today', conversationIds: ['now', 'still-today'] },
        { title: 'Earlier', conversationIds: ['earlier'] }
      ])
    })
  })

  it('falls back safely from malformed persisted state without mutating fixture data', async () => {
    const fallback = cloneHarness()
    const snapshot = cloneHarness()
    vi.mocked(loadChatState).mockResolvedValue({} as ChatState)

    const { result } = renderHook(() => useConversations(fallback, 'harness'))

    await waitFor(() => {
      expect(result.current.conversations[0]?.title).toBe(snapshot.conversations[0]?.title)
    })

    expect(fallback).toEqual(snapshot)
  })

  it('resets to updated fallback data when the scope stays unchanged without persisted state', async () => {
    const fallback = cloneHarness()
    const updatedFallback = cloneHarness()
    updatedFallback.conversations[0] = {
      ...updatedFallback.conversations[0],
      title: 'Updated fallback conversation'
    }

    const { result, rerender } = renderHook(({ data }) => useConversations(data, 'harness'), {
      initialProps: { data: fallback }
    })

    await waitFor(() => {
      expect(result.current.conversations[0]?.title).toBe(fallback.conversations[0]?.title)
      expect(loadChatState).toHaveBeenCalledWith('harness')
    })

    act(() => {
      rerender({ data: updatedFallback })
    })

    await waitFor(() => {
      expect(result.current.conversations[0]?.title).toBe('Updated fallback conversation')
    })
  })

  it('derives titles from the first user line and moves updated conversations to the front', async () => {
    vi.mocked(loadChatState).mockResolvedValue({
      conversations: cloneHarness().conversations,
      conversationGroups: cloneHarness().conversationGroups,
      threads: cloneHarness().threads,
      activeConversationId: 'c2'
    })

    const { result } = renderHook(() => useConversations(cloneHarness(), 'harness'))

    await waitFor(() => {
      expect(result.current.activeConversationId).toBe('c2')
    })

    act(() => {
      result.current.updateThread('c2', [
        {
          id: 'message-1',
          messageRole: 'user',
          timestamp: 'Now',
          body: '\n\nFirst useful line that is intentionally longer than sixty characters for truncation\nsecond line ignored'
        }
      ])
    })

    await waitFor(() => {
      expect(result.current.conversations[0]?.id).toBe('c2')
      expect(result.current.conversations[0]?.title).toBe(
        'First useful line that is intentionally longer than sixty ch'
      )
      expect(result.current.threads.c2?.[0]?.body).toContain('second line ignored')
      expect(saveChatState).toHaveBeenCalledWith('harness', expect.objectContaining({ activeConversationId: 'c2' }))
      expect(trimThreadMessages).toHaveBeenCalled()
    })
  })

  it('renames conversations with normalized titles and persists the reordered list', async () => {
    const fallback = cloneHarness()
    const { result } = renderHook(() => useConversations(fallback, 'harness'))

    await waitFor(() => {
      expect(result.current.conversations[0]?.id).toBe('c1')
      expect(loadChatState).toHaveBeenCalledWith('harness')
    })
    await act(async () => {
      await Promise.resolve()
    })

    act(() => {
      result.current.renameConversation('c2', `  ${'Renamed capacity note '.repeat(10)}  `)
    })

    await waitFor(() => {
      const renamedConversation = result.current.conversations[0]
      expect(renamedConversation?.id).toBe('c2')
      expect(renamedConversation?.title.length).toBeLessThanOrEqual(140)
      expect(renamedConversation?.title).not.toMatch(/^\s|\s$/)
    })

    const renamedState = vi.mocked(saveChatState).mock.calls.at(-1)?.[1]
    expect(renamedState?.conversations[0]?.id).toBe('c2')
    expect(renamedState?.conversations[0]?.title.length).toBeLessThanOrEqual(140)

    act(() => {
      result.current.renameConversation('c2', '   ')
    })

    await waitFor(() => {
      expect(result.current.conversations[0]).toMatchObject({ id: 'c2', title: 'New chat' })
    })
  })

  it('deletes active conversations, removes their threads, and activates the next row', async () => {
    const fallback = cloneHarness()
    const { result } = renderHook(() => useConversations(fallback, 'harness'))

    await waitFor(() => {
      expect(result.current.activeConversationId).toBe('c1')
      expect(loadChatState).toHaveBeenCalledWith('harness')
    })
    await act(async () => {
      await Promise.resolve()
    })

    act(() => {
      result.current.deleteConversation('c1')
    })

    await waitFor(() => {
      expect(result.current.conversations.some((conversation) => conversation.id === 'c1')).toBe(false)
      expect(result.current.threads.c1).toBeUndefined()
      expect(result.current.activeConversationId).toBe('c2')
    })

    const deletedState = vi.mocked(saveChatState).mock.calls.at(-1)?.[1]
    expect(deletedState?.activeConversationId).toBe('c2')
    expect(deletedState?.conversations.some((conversation) => conversation.id === 'c1')).toBe(false)
    expect(deletedState?.threads.c1).toBeUndefined()
  })
})
