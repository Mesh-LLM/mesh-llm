import { useMemo } from 'react'
import type { UIMessage } from '@tanstack/ai-react'
import type { ThreadDocument, ThreadMessage } from '@/features/app-tabs/types'
import { getPartMetadataFileName } from '@/features/chat/api/build-input'

function parseTimestamp(value: string): Date | undefined {
  const parsed = new Date(value)
  return Number.isNaN(parsed.getTime()) ? undefined : parsed
}

function formatTimestamp(value: Date | undefined): string {
  return value && !Number.isNaN(value.getTime()) ? value.toISOString() : new Date().toISOString()
}

function messagePartsToThreadBody(parts: UIMessage['parts']): string {
  return parts
    .map((part) => {
      if (part.type === 'thinking') return `<think>${part.content}</think>`
      if (part.type === 'text') return part.content
      return ''
    })
    .join('')
}

function messagePartsToDocuments(parts: UIMessage['parts']): ThreadDocument[] | undefined {
  const documents = parts.flatMap((part) =>
    part.type === 'document' && part.source.type === 'data'
      ? [
          {
            value: part.source.value,
            mimeType: part.source.mimeType,
            fileName: getPartMetadataFileName(part.metadata)
          }
        ]
      : []
  )
  return documents.length > 0 ? documents : undefined
}

function threadMessageToParts({ body, documents = [] }: ThreadMessage): UIMessage['parts'] {
  return [
    ...(body || documents.length === 0 ? [{ type: 'text' as const, content: body }] : []),
    ...documents.map(({ value, mimeType, fileName }) => ({
      type: 'document' as const,
      source: { type: 'data' as const, value, mimeType },
      metadata: { fileName }
    }))
  ]
}

export function threadMessagesToUIMessages(messages: ThreadMessage[]): UIMessage[] {
  return messages.map((message) => ({
    id: message.id,
    role: message.messageRole,
    createdAt: parseTimestamp(message.timestamp),
    parts: threadMessageToParts(message)
  }))
}

export function uiMessagesToThreadMessages(messages: UIMessage[]): ThreadMessage[] {
  return messages
    .filter((m): m is UIMessage & { role: 'user' | 'assistant' } => m.role === 'user' || m.role === 'assistant')
    .map((message) => {
      return {
        id: message.id,
        messageRole: message.role,
        timestamp: formatTimestamp(message.createdAt),
        body: messagePartsToThreadBody(message.parts),
        documents: messagePartsToDocuments(message.parts)
      }
    })
}

export function useChatMessages(messages: UIMessage[]): ThreadMessage[] {
  return useMemo(() => uiMessagesToThreadMessages(messages), [messages])
}
