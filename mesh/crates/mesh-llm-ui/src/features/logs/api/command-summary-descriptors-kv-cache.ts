import { JSON_FLAGS, YES_JSON, descriptor } from './command-summary-descriptor-options'
import type { SummaryDescriptor } from './command-summary-descriptor-types'

export const KV_CACHE_DESCRIPTORS: readonly SummaryDescriptor[] = [
  descriptor(['mesh-llm', 'kv-cache', 'status'], JSON_FLAGS, ['--endpoint'], true),
  descriptor(['mesh-llm', 'kv-cache', 'prune'], YES_JSON, ['--target', '--model-identity', '--endpoint'], true),
  descriptor(['mesh-llm', 'kv-cache', 'clear'], YES_JSON, ['--model-identity', '--endpoint'], true)
]
