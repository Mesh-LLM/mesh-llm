import { useCallback, useMemo } from 'react'
import { useQuery, useQueryClient, type UseQueryResult } from '@tanstack/react-query'
import type { ModelsResponse, StatusPayload } from '@/lib/api/types'
import type { ConfigurationHarnessData } from '@/features/app-tabs/types'
import { useStatusQuery } from '@/features/network/api/use-status-query'
import { useModelsQuery } from '@/features/network/api/use-models-query'
import { configKeys, pluginKeys } from '@/lib/query/query-keys'
import {
  adaptStatusToConfiguration,
  applyRuntimeControlConfig,
  createConfigurationDefaultsValuesFromMeshConfig,
  fetchRuntimeControlConfig,
  mergeConfigurationIntoMeshConfig,
  type RuntimeControlApplyInput,
  type RuntimeControlApplyResponse,
  type RuntimeControlConfigResult
} from '@/features/configuration/api/config-adapter'
import {
  changedPluginCommandApprovals,
  describePluginCommandApprovals
} from '@/features/configuration/api/config-adapter-http'
import { confirmPluginCommands } from '@/features/configuration/api/plugin-command-confirmation'

const CONFIG_CONTROL_QUERY_KEY = configKeys.runtimeControl()

type ConfigQueryResult = {
  data: ConfigurationHarnessData | undefined
  isError: boolean
  isFetching: boolean
  isPending: boolean
  statusQuery: UseQueryResult<StatusPayload, Error>
  modelsQuery: UseQueryResult<ModelsResponse, Error>
  controlConfigQuery: UseQueryResult<RuntimeControlConfigResult, Error>
  applyDefaults: (input: RuntimeControlApplyInput) => Promise<RuntimeControlApplyResponse | null>
}

export function useConfigQuery(options?: { enabled?: boolean }): ConfigQueryResult {
  const queryClient = useQueryClient()
  const statusQuery = useStatusQuery(options)
  const modelsQuery = useModelsQuery(options)
  const controlConfigQuery = useQuery({
    queryKey: CONFIG_CONTROL_QUERY_KEY,
    queryFn: fetchRuntimeControlConfig,
    staleTime: 30_000,
    retry: false,
    enabled: options?.enabled ?? true
  })

  const defaultsValues = useMemo(
    () =>
      controlConfigQuery.data?.snapshot
        ? createConfigurationDefaultsValuesFromMeshConfig(
            controlConfigQuery.data.snapshot.config,
            controlConfigQuery.data.schema
          )
        : undefined,
    [controlConfigQuery.data]
  )

  const data = useMemo(() => {
    if (!statusQuery.data || !modelsQuery.data) return undefined
    if ((options?.enabled ?? true) && !controlConfigQuery.data?.schema) return undefined

    return adaptStatusToConfiguration(
      statusQuery.data,
      modelsQuery.data.mesh_models ?? [],
      defaultsValues,
      controlConfigQuery.data?.schema,
      controlConfigQuery.data?.snapshot?.config,
      controlConfigQuery.data?.controlState
    )
  }, [controlConfigQuery.data, defaultsValues, modelsQuery.data, options?.enabled, statusQuery.data])

  const applyDefaults = useCallback(
    async (input: RuntimeControlApplyInput) => {
      const endpoint = controlConfigQuery.data?.bootstrap.endpoint?.trim()
      const snapshot = controlConfigQuery.data?.snapshot

      if (!endpoint || !snapshot) return null

      const config = mergeConfigurationIntoMeshConfig(snapshot.config, input, controlConfigQuery.data?.schema, {
        includeModelAssignments: true,
        controlState: controlConfigQuery.data?.controlState
      })
      const approvals = changedPluginCommandApprovals(snapshot.config, config)
      if (approvals.length > 0) {
        const commands = describePluginCommandApprovals(config, approvals)
        if (!(await confirmPluginCommands(commands))) {
          throw new Error('Plugin command approval was cancelled.')
        }
        const latestHash =
          queryClient.getQueryData<RuntimeControlConfigResult>(CONFIG_CONTROL_QUERY_KEY)?.snapshot?.config_hash
        if (
          input.expectedConfigHash !== undefined &&
          latestHash !== undefined &&
          latestHash !== input.expectedConfigHash
        ) {
          throw new Error(
            'Configuration changed on the node while you had unsaved edits. Revert to load the latest config before saving.'
          )
        }
      }

      const applied = await applyRuntimeControlConfig(
        endpoint,
        snapshot,
        input,
        controlConfigQuery.data?.schema,
        controlConfigQuery.data?.controlState,
        approvals
      )
      if (applied.response.success) {
        queryClient.setQueryData<RuntimeControlConfigResult>(CONFIG_CONTROL_QUERY_KEY, (current) => {
          if (!current) return current
          return {
            ...current,
            snapshot: applied.snapshot
          }
        })
        await Promise.all([
          queryClient.invalidateQueries({ queryKey: CONFIG_CONTROL_QUERY_KEY }),
          queryClient.invalidateQueries({ queryKey: pluginKeys.all })
        ])
      }
      return applied.response
    },
    [controlConfigQuery.data, queryClient]
  )

  return {
    data,
    isPending: statusQuery.isPending || modelsQuery.isPending || controlConfigQuery.isPending,
    isFetching: statusQuery.isFetching || modelsQuery.isFetching || controlConfigQuery.isFetching,
    isError: statusQuery.isError || modelsQuery.isError || controlConfigQuery.isError,
    statusQuery,
    modelsQuery,
    controlConfigQuery,
    applyDefaults
  }
}
