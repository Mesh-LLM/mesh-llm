import { act, render, screen } from '@testing-library/react'
import type { UIMessage } from '@tanstack/ai-react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ChatSessionProvider } from '@/features/chat/api/chat-session'
import { useChatSession } from '@/features/chat/api/chat-session-hooks'
import {
  MAX_CHAT_MESSAGE_BODY_CHARS,
  MAX_CHAT_THREAD_MESSAGES,
  loadChatState,
  saveChatState
} from '@/features/chat/api/chat-storage'
import type { useMeshChat } from '@/features/chat/api/use-chat'
import { DataModeProvider } from '@/lib/data-mode'

const chatMock = vi.hoisted(() => ({
  messages: [] as UIMessage[],
  noMessages: [] as UIMessage[],
  onResponseMetadata: undefined as Parameters<typeof useMeshChat>[0]['onResponseMetadata']
}))

vi.mock('@/features/chat/api/chat-storage', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  loadChatState: vi.fn(),
  saveChatState: vi.fn()
}))

vi.mock('@/features/chat/api/use-chat', () => ({
  useMeshChat: ({ conversationId, onResponseMetadata }: Parameters<typeof useMeshChat>[0]) => {
    if (conversationId !== 'chat-1') return { messages: chatMock.noMessages, status: 'ready' }

    chatMock.onResponseMetadata = onResponseMetadata
    // An endless save loop would hang act(), so the messages go away after a few saves and the test fails instead.
    const looping = vi.mocked(saveChatState).mock.calls.length >= 5
    return { messages: looping ? chatMock.noMessages : chatMock.messages, status: 'ready' }
  }
}))

function userMessage(index: number, content: string): UIMessage {
  return { id: `user-${index}`, role: 'user', createdAt: new Date(0), parts: [{ type: 'text', content }] }
}

function LiveView() {
  const { activeMessages } = useChatSession()
  return <p>{`${activeMessages.length} messages, last has ${activeMessages.at(-1)?.body.length} characters`}</p>
}

function chatView() {
  return (
    <DataModeProvider initialMode="live" persist={false}>
      <ChatSessionProvider>
        <LiveView />
      </ChatSessionProvider>
    </DataModeProvider>
  )
}

async function renderIdleChat(messages: UIMessage[]) {
  chatMock.messages = chatMock.noMessages
  const { rerender } = render(chatView())
  await act(async () => undefined)
  chatMock.messages = messages
  rerender(chatView())
}

const longMessage = userMessage(0, `Long question\n${'x'.repeat(MAX_CHAT_MESSAGE_BODY_CHARS)}`)
const longThread = Array.from({ length: MAX_CHAT_THREAD_MESSAGES + 1 }, (_, index) => userMessage(index, 'Hello'))

describe('ChatSessionProvider', () => {
  beforeEach(() => {
    vi.mocked(saveChatState).mockReset().mockResolvedValue(undefined)
    vi.mocked(loadChatState).mockResolvedValue({
      conversations: [{ id: 'chat-1', title: 'New chat', updatedAt: '' }],
      conversationGroups: [],
      threads: { 'chat-1': [] },
      activeConversationId: 'chat-1'
    })
  })

  it.each([
    {
      name: 'a message over the storage limit',
      messages: [longMessage],
      view: `1 messages, last has ${MAX_CHAT_MESSAGE_BODY_CHARS + 14} characters`
    },
    {
      name: 'more messages than the storage limit',
      messages: longThread,
      view: `${MAX_CHAT_THREAD_MESSAGES + 1} messages, last has 5 characters`
    }
  ])('saves an idle chat with $name once and keeps showing all of it', async ({ messages, view }) => {
    await renderIdleChat(messages)

    expect(saveChatState).toHaveBeenCalledTimes(1)
    expect(screen.getByText(view)).toBeInTheDocument()
  })

  it('saves a long message again when its response metadata arrives', async () => {
    await renderIdleChat([longMessage])
    act(() => chatMock.onResponseMetadata?.({ messageId: 'user-0', model: 'model-a' }))

    expect(saveChatState).toHaveBeenCalledTimes(2)
    const savedState = vi.mocked(saveChatState).mock.calls[1]?.[1]
    expect(savedState?.conversations[0]?.title).toBe('Long question')
    expect(savedState?.threads['chat-1']).toMatchObject([{ id: 'user-0', model: 'model-a' }])
  })
})
