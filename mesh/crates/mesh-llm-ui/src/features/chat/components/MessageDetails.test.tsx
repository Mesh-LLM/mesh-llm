import { useEffect } from 'react'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { MessageRow } from '@/features/chat/components/MessageRow'

describe('message details', () => {
  it('folds metrics, routing and plugin evidence together without hiding answer citations', async () => {
    const user = userEvent.setup()
    const inspect = vi.fn()
    const mounted = vi.fn()
    const unmounted = vi.fn()
    function Evidence() {
      useEffect(() => {
        mounted()
        return unmounted
      }, [])
      return <a href="/plugins/evidence">Open evidence</a>
    }
    render(
      <MessageRow
        messageRole="assistant"
        timestamp="Now"
        body="Read the [source](https://example.com)."
        route="local-node"
        tokens="27 tok"
        inspect={inspect}
        footer={<Evidence />}
      />
    )
    const details = screen.getByRole('button', { name: 'Details' })
    expect(details).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByRole('link', { name: 'source' })).toBeVisible()
    expect(screen.getByText('Open evidence')).not.toBeVisible()
    expect(screen.getByText('local-node')).not.toBeVisible()
    expect(screen.queryByRole('button', { name: /Inspect/ })).not.toBeInTheDocument()
    details.focus()
    await user.keyboard('{Enter}')
    expect(details).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('link', { name: 'Open evidence' })).toBeVisible()
    expect(screen.getByText('local-node')).toBeVisible()
    await user.click(screen.getByRole('button', { name: /Inspect/ }))
    expect(inspect).toHaveBeenCalledOnce()
    await user.click(details)
    expect(screen.getByText('Open evidence')).not.toBeVisible()
    expect(mounted).toHaveBeenCalledOnce()
    expect(unmounted).not.toHaveBeenCalled()
  })

  it('keeps stopped and failed states visible without expanding diagnostics', () => {
    const { rerender } = render(
      <MessageRow messageRole="assistant" timestamp="Now" body="Partial answer" state="stopped" tokens="3 tok" />
    )
    expect(screen.getByText('(stopped)')).toBeVisible()
    expect(screen.getByRole('button', { name: 'Details' })).toHaveAttribute('aria-expanded', 'false')
    rerender(<MessageRow messageRole="assistant" timestamp="Now" body="Connection failed" state="error" />)
    expect(screen.getByRole('alert')).toBeVisible()
    expect(screen.getByText('Connection failed')).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Details' })).not.toBeInTheDocument()
  })

  it('does not add an empty disclosure to a plain message', () => {
    render(<MessageRow messageRole="assistant" timestamp="Now" body="A plain answer" />)
    expect(screen.queryByRole('button', { name: 'Details' })).not.toBeInTheDocument()
  })
})
