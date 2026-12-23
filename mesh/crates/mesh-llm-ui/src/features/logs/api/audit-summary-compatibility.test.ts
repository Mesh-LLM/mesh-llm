import { describe, expect, it } from 'vitest'
import { readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { SUMMARY_DESCRIPTORS } from './command-summary-descriptors'
import { BOOLEAN_SUMMARY_TOKENS, REDACTED_SUMMARY_TOKENS, STATIC_SUMMARY_TOKENS } from './command-summary-vocabulary'
import { parseLogAuditPage } from './schemas'
import { parseLogsSseFrame } from './sse'

function entry(sequence: number, commandSummary: string) {
  return {
    entryId: `audit-${sequence}`,
    occurredAt: '2026-12-22T14:00:00.000Z',
    source: 'cli',
    code: 'cli_command',
    sequence,
    contextVersion: 1,
    subjectKind: 'cli_command',
    commandSummary
  }
}

describe('current CLI audit command compatibility', () => {
  it.each([
    { name: 'static words', fn: 'is_static_summary_token', values: STATIC_SUMMARY_TOKENS },
    { name: 'boolean options', fn: 'is_boolean_option', values: BOOLEAN_SUMMARY_TOKENS },
    { name: 'redacted markers', fn: 'is_redacted_marker', values: REDACTED_SUMMARY_TOKENS }
  ])('mirrors the Rust vocabulary for $name', ({ fn, values }) => {
    const file = resolve(process.cwd(), '../mesh-llm-events/src/command_summary_grammar/vocabulary.rs')
    const body = readFileSync(file, 'utf8').split(`fn ${fn}(`)[1]?.split('pub(super) fn ')[0]
    expect(body).toBeDefined()
    const tokens = [...(body ?? '').matchAll(/"([^"]+)"/g)].map((token) => token[1] ?? '')
    expect(tokens.length).toBeGreaterThan(0)
    expect([...values].sort()).toEqual([...new Set(tokens)].sort())
  })

  it('covers every command path in the maintained Rust descriptor files', () => {
    const directory = resolve(process.cwd(), '../mesh-llm-events/src/command_summary_grammar/descriptors')
    const paths = readdirSync(directory)
      .filter((name) => name.endsWith('.rs'))
      .flatMap((name) => {
        const source = readFileSync(resolve(directory, name), 'utf8')
        const descriptors = [...source.matchAll(/\bdescriptor(?:_with_conflicts)?\(\s*&\[([^\]]*)\]/g)]
        expect(descriptors).toHaveLength([...source.matchAll(/\bdescriptor(?:_with_conflicts)?\(/g)].length)
        return descriptors.map((match) =>
          [...(match[1] ?? '').matchAll(/"([^"]+)"/g)].map((token) => token[1]).join(' ')
        )
      })
    expect(paths.length).toBeGreaterThan(0)
    expect(SUMMARY_DESCRIPTORS.map((descriptor) => descriptor.path.join(' ')).sort()).toEqual(paths.sort())
  })

  it.each([
    'status --json',
    'status --json --port 9337',
    'plugins call',
    'plugins call name [REDACTED]',
    'completions',
    'kv-cache status',
    'kv-cache prune',
    'kv-cache clear',
    'kv-cache status --json --port 9337 --endpoint [REDACTED]',
    'kv-cache prune --yes --json --port 9337 --target [REDACTED] --model-identity [REDACTED] --endpoint [REDACTED]',
    'kv-cache clear --yes --json --port 9337 --model-identity [REDACTED] --endpoint [REDACTED]',
    'analytics status',
    'analytics status --json',
    'analytics enable',
    'analytics disable',
    'auth trust policy off',
    'auth trust policy prefer-owned',
    'auth trust policy require-owned',
    'auth trust policy allowlist',
    'auth trust policy off --trust-store [REDACTED]',
    'auth trust policy prefer-owned --trust-store [REDACTED]',
    'auth trust policy require-owned --trust-store [REDACTED]',
    'auth trust policy allowlist --trust-store [REDACTED]'
  ])('preserves a mixed page containing %s', (command) => {
    const summary = `mesh-llm ${command}`
    const page = parseLogAuditPage({
      items: [entry(1, 'mesh-llm models list --json'), entry(2, summary)],
      nextCursor: null
    })
    expect(page.items).toHaveLength(2)
    expect(page.items[1]?.commandSummary).toBe(summary)
    expect(
      parseLogsSseFrame({
        event: 'audit_entry',
        lastEventId: 'a1:2',
        data: JSON.stringify(entry(2, summary))
      })
    ).toMatchObject({ type: 'audit_entry', entry: { commandSummary: summary } })
  })
})
