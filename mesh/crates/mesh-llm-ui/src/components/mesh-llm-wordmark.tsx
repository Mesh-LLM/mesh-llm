import { cn } from '@/lib/utils'

type MeshLlmWordmarkProps = {
  className?: string
}

// Outlined MESH LLM lockup drawn as a mask so it takes the current text color.
export function MeshLlmWordmark({ className }: MeshLlmWordmarkProps) {
  return (
    <span
      role="img"
      aria-label="Mesh LLM"
      className={cn('block aspect-[686/201] h-6 bg-current', className)}
      style={{
        WebkitMask: 'url(/mesh-llm-lockup.svg) center / contain no-repeat',
        mask: 'url(/mesh-llm-lockup.svg) center / contain no-repeat'
      }}
    />
  )
}

MeshLlmWordmark.displayName = 'MeshLlmWordmark'
