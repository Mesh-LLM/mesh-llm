# Local administration (`local_admin.v1`)

> Draft contract for the Operator cutover. It may change before it is released.

A plugin that administers the node it is installed on, from a browser page or
from a script, does it through credential-gated loopback resources on the host's
existing HTTP listener (`:3131`). Mesh keeps what only it can do: validating and
persisting configuration, owning model and cache lifecycle, and running the
generic plugin host. Everything administration-specific, such as the remote
listener, the CLI and the pages, belongs to the plugin. The first consumer is
the [Operator plugin](https://github.com/Mesh-LLM/operator-plugin).

These resources replace the retired `POST /api/runtime/control/*` routes and
`GET /api/runtime/control-bootstrap`. An older host answers 404 for every path
below.

## Who may call them

- **Loopback only.** The listener rejects a non-loopback caller before dispatch.
- **Credential.** The resources that disclose configuration or change runtime
  state also require the owner-only management credential: the 32-byte token
  file `owner-control-token-v2` beside the owner keystore, created on first use
  with mode `0600`. `MESH_LLM_OWNER_CONTROL_TOKEN_FILE` overrides the location.
  `GET /api/runtime/control/owner-control-token` answers 403 ("owner-control
  credentials must be obtained from the local owner-only token file"), so a
  plugin reads the file rather than the API. The host does not hand the path to
  plugin processes; the plugin's own configuration names it (Operator's
  `--host-token-file`).
- **Loopback is not authority.** Another local account must not be able to
  administer the node, so the credential is required even on loopback.
- **JSON for cache mutations.** `POST /api/runtime/kv-cache/prune` and
  `DELETE /api/runtime/kv-cache` reject a body that is not exactly
  `application/json`. A browser sends a cross-origin `text/plain` body without a
  preflight, so the media type forces the preflight this listener never answers.

## Resources

| Resource | Credential | Purpose |
| --- | --- | --- |
| `GET /api/runtime/config` | bearer | Redacted configuration snapshot and revision |
| `PUT /api/runtime/config` | bearer | Validate and apply a configuration at an expected revision |
| `POST /api/runtime/inventory/scan` | bearer | Rescan the local model inventory |
| `POST /api/runtime/model-intents` | bearer | Load, ensure, unload or drain a model |
| `GET /api/runtime/kv-cache` | loopback only | KV cache status |
| `POST /api/runtime/kv-cache/prune` | bearer, `application/json` | Prune the cache to a target size, optionally for one model |
| `DELETE /api/runtime/kv-cache` | bearer, `application/json` | Clear the cache, optionally for one model |

### Read configuration: `GET /api/runtime/config`

```json
{
  "node_id": "6d5f…",
  "revision": 3,
  "config_hash": "9c1e…",
  "hostname": "studio",
  "config": { "version": 1, "plugins": { }, "downloads": { } }
}
```

`hostname` is omitted when the host has none. Telemetry header values are
redacted on the way out; a write restores the redacted values it did not
replace, so a read-modify-write does not lose them.

### Apply configuration: `PUT /api/runtime/config`

```json
{
  "expected_revision": 3,
  "config": { "version": 1 },
  "plugin_command_approvals": [
    {
      "plugin": "operator",
      "command": "/usr/local/bin/operator",
      "args": []
    }
  ]
}
```

`config` is the full configuration, not a patch. The host compares
`expected_revision` with the current revision first, so a stale writer cannot
clobber a newer change:

| Status | Body | Meaning |
| --- | --- | --- |
| 200 | `success`, `current_revision`, `config_hash`, `apply_mode`, `diagnostics` | Applied. `apply_mode` is `live`, `staged` (a restart applies it) or `noop` |
| 409 | `error`, `current_revision` | The revision moved. Re-read and retry |
| 422 | `success: false`, `current_revision`, `config_hash`, `diagnostics` | Validation failed; nothing was persisted |
| 400 | `error` | Malformed request or a refused plugin command change |
| 500 | `error`, or an apply payload with `success: false` | Persisting failed, or the file was written and revision tracking failed |

A change to a plugin's executable command applies only when
`plugin_command_approvals` repeats that plugin, its command and its exact
arguments. The host checks the diff against the current configuration at the
local execution boundary, so a caller cannot quietly swap the binary the host
spawns.

### Rescan inventory: `POST /api/runtime/inventory/scan`

```json
{
  "disposition": "executed",
  "entries": [
    {
      "canonical_model_ref": "org/model:Q4_K_M",
      "display_name": "Model",
      "total_size_bytes": 4294967296,
      "metadata": { "parameter_size": "7B", "quantization_type": "Q4_K_M" }
    }
  ]
}
```

`disposition` is `executed` for a scan this request ran or `coalesced` when a
concurrent scan was already in flight. Attachments are serialized, so the answer
is never served from a scan that started after this request. A scan that fails
or exceeds 30 seconds answers 503.

### Model intents: `POST /api/runtime/model-intents`

```json
{ "action": "load", "model": "org/model:Q4_K_M", "profile": "chat" }
```

`action` is `load`, `ensure`, `unload` or `drain`. `unload` and `drain` take a
`model` or an `instance_id`; `drain` also takes `drain_timeout_secs`, which must
be inside the configured `runtime.drain_timeout_secs` to
`runtime.drain_timeout_max_secs` range.

```json
{ "intent_id": "local-1f0c…", "accepted_state": "present" }
```

`accepted_state` is `present` for `load` and `ensure`, `absent` for `unload` and
`draining` for `drain`. An intent lasts for the daemon session; it is not a
persisted configuration change. Unknown fields are rejected, and an available
intent channel is required: 503 when it is not.

### KV cache: `GET /api/runtime/kv-cache`

```json
{
  "version": 1,
  "format_version": 3,
  "configured": {
    "mode": "fixed",
    "directory": "/home/owner/.cache/mesh-llm/kv",
    "budget_bytes": 8589934592,
    "minimum_free_bytes": 1073741824,
    "sources": { }
  },
  "effective": { "state": "active", "reason": null, "manager": { } },
  "usage": { },
  "activity": { },
  "reconciliation": { },
  "inventory": []
}
```

`configured.mode` is `off`, `auto` or `fixed`; `effective.state` is `off`,
`active`, `read_only_low_space` or `degraded`, with a `reason` of
`read_only_low_space`, `insufficient_space`, `storage_error`,
`budget_below_entry_floor` or `storage_unavailable` when one applies.

`POST /api/runtime/kv-cache/prune` takes `{"target_bytes": 4294967296}` and
optionally `model_identity`; `DELETE /api/runtime/kv-cache` takes an optional
`model_identity` in its body. Both answer
`{"freed_bytes": 1073741824, "status": { … }}` with the status payload above.
They answer 409 when no disk cache is active, and 400 for an empty
`model_identity` or for a prune with no `target_bytes` while the cache has no
budget (a zero budget means "no cap", so that prune would clear everything).

## Compatibility

- **Host capability.** A host that serves these resources advertises
  `local_admin.v1` in `InitializeRequest.host_capabilities`. A plugin that needs
  them lists `capability("local_admin.v1")` in its manifest; on an older host it
  is refused at startup with `startup_disabled` ("host does not support required
  local_admin.v1 administration resources") instead of rendering a page that
  fails on its first call.
- **Additive.** New resources may appear, and responses may gain fields. Keep
  reading the ones named here and ignore unknown fields; existing paths, request
  fields and response fields keep their names and meanings.
- **Not for peers.** These resources are local administration. Nothing here is
  reachable from another node, and a plugin must not proxy them to one; remote
  administration is the plugin's own protocol (Operator's `mesh-operator/1`).

## Example

```sh
TOKEN_FILE="${MESH_LLM_OWNER_CONTROL_TOKEN_FILE:-$HOME/.mesh-llm/owner-control-token-v2}"
TOKEN="$(cat "$TOKEN_FILE")"
BASE=http://127.0.0.1:3131

curl -s -H "Authorization: Bearer $TOKEN" "$BASE/api/runtime/config" > config.json
jq '.config' config.json > config-body.json
REVISION="$(jq '.revision' config.json)"

jq -n --slurpfile config config-body.json --argjson revision "$REVISION" \
  '{expected_revision: $revision, config: $config[0]}' \
  | curl -s -X PUT -H "Authorization: Bearer $TOKEN" \
      -H 'Content-Type: application/json' --data-binary @- \
      "$BASE/api/runtime/config"

curl -s -X POST -H "Authorization: Bearer $TOKEN" \
  "$BASE/api/runtime/inventory/scan"

curl -s -X POST -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"action":"load","model":"org/model:Q4_K_M"}' \
  "$BASE/api/runtime/model-intents"
```

A configuration write is a conditional write: read, edit, then apply at the
revision you read, and re-read on 409.
