import { ApiError, parseApiErrorBody } from '@/lib/api/errors'
import type { RuntimeConfigValidateResponse } from './config-adapter-types'

import { env } from '@/lib/env'
async function expectJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const { body: message } = await parseApiErrorBody(response)
    throw new ApiError(response.status, message, message)
  }

  return response.json() as Promise<T>
}

export async function validateRuntimeConfigToml(toml: string, path?: string): Promise<RuntimeConfigValidateResponse> {
  const response = await fetch(`${env.managementApiUrl}/api/runtime/config/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ toml, path })
  })
  return expectJson<RuntimeConfigValidateResponse>(response)
}
