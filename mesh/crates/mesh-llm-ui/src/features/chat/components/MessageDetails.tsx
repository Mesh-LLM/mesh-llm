import * as Collapsible from '@radix-ui/react-collapsible'
import { ChevronRight } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { cn } from '@/lib/cn'

/** Keep plugin contributions mounted when folded so their state is preserved. */
export function MessageDetails({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false)

  return (
    <Collapsible.Root
      className="mt-2 text-[length:var(--density-type-caption)] text-fg-faint"
      open={open}
      onOpenChange={setOpen}
    >
      <Collapsible.Trigger asChild>
        <button
          type="button"
          className="inline-flex items-center gap-1 rounded-[var(--radius-sm)] outline-none hover:text-fg-dim focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          onClick={(event) => event.stopPropagation()}
        >
          <ChevronRight aria-hidden={true} className={cn('size-3', open && 'rotate-90')} />
          Details
        </button>
      </Collapsible.Trigger>
      <Collapsible.Content forceMount hidden={!open} className="space-y-2 pt-2">
        {children}
      </Collapsible.Content>
    </Collapsible.Root>
  )
}
