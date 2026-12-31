import type { MeshModelRaw } from '@/lib/api/types'
import { formatModelSizeGB } from '@/lib/format-model-size'
import type { ModelSummary } from '@/features/app-tabs/types'

function formatContext(contextLength: number | undefined): string {
  if (contextLength == null) return 'Unknown'

  const k = Math.round(contextLength / 1000)
  return `${k}K`
}

function mapModelStatus(status: 'warm' | 'cold'): ModelSummary['status'] {
  if (status === 'warm') return 'warm'
  return 'offline'
}

export function adaptModelsToSummary(models: MeshModelRaw[]): ModelSummary[] {
  return models.map((model) => ({
    name: model.name,
    quantAlias: model.quant_alias,
    displayName: model.display_name?.trim() || undefined,
    family: model.family ?? model.name.split('/')[0] ?? 'unknown',
    size: formatModelSizeGB(model.size_gb),
    context: formatContext(model.context_length),
    status: mapModelStatus(model.status),
    workloadClass: model.workload_class,
    tags: model.tags ?? [],
    nodeCount: model.node_count,
    fullId: model.name,
    paramsB: model.params_b,
    paramsLabel: model.params_b != null ? `${model.params_b}B` : undefined,
    quant: model.quantization,
    sizeGB: model.size_gb,
    meshVramGB: model.mesh_vram_gb,
    diskGB: model.disk_gb,
    ctxMaxK: model.context_length == null ? undefined : Math.round(model.context_length / 1000),
    moe: model.capabilities?.moe ?? model.moe ?? false,
    vision: model.capabilities?.vision ?? model.vision ?? model.tags?.includes('vision') ?? false,
    capabilities: model.capabilities,
    license: model.license,
    fitLabel: model.fit_label
  }))
}
