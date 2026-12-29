import { describe, expect, it } from 'vitest'

import { buildComposerMessageContent } from '@/features/chat/api/legacy-attachments'

describe('buildComposerMessageContent', () => {
  it.each([
    ['people.csv', 'text/csv', 'name,age\nZoë,36\n'],
    ['main.rs', '', 'fn main() {}\n']
  ])('sends the content of %s as named text', async (name, type, text) => {
    const content = await buildComposerMessageContent('Read this', [new File([text], name, { type })])

    expect(content).toEqual({
      content: [
        { type: 'text', content: 'Read this' },
        { type: 'text', content: `[Content from ${name}]\n\n${text}` }
      ]
    })
  })

  it.each([
    ['invalid UTF-8', [0x50, 0x4b, 0xff, 0xfe], 'UEv//g=='],
    ['a NUL byte', [0x50, 0x4b, 0x00, 0x04], 'UEsABA==']
  ])(
    'leaves a file with %s to the node, which converts it with a plugin or refuses it',
    async (_reason, bytes, value) => {
      const file = new File([new Uint8Array(bytes)], 'report.docx', { type: 'application/zip' })

      await expect(buildComposerMessageContent('', [file])).resolves.toEqual({
        content: [
          {
            type: 'document',
            source: { type: 'data', value, mimeType: 'application/zip' },
            metadata: { fileName: 'report.docx' }
          }
        ]
      })
    }
  )
})
