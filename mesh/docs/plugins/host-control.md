# Host control (`runtime_control.v1`)

A plugin can use its existing connection to read node status, manage configuration,
rescan inventory, request model changes and manage the disk prompt cache.
Mesh validates each request. The [Operator plugin](https://github.com/Mesh-LLM/operator-plugin)
provides the remote listener, CLI and console pages.

## Upgrading from owner control

[Operator v0.1.0](https://github.com/Mesh-LLM/operator-plugin/releases/tag/v0.1.0)
uses local HTTP bindings for its console controls. Install it only where all
local accounts are trusted. Operator 0.1.1 requires `owner_http_bindings.v1`
in addition to `runtime_control.v1`. To unlock **Node configuration** in that
version, choose the generated `owner-control-token-v2` file beside the node's
owner keystore in the trusted local console. Keep the keystore private. The
remote CLI authenticates the owner separately.

1. Back up the current configuration and keep local access to the node during
   the upgrade. Download the matching [Operator archive](https://github.com/Mesh-LLM/operator-plugin/releases)
   before switching hosts. The new host must advertise `runtime_control.v1`.
2. Stop the old daemon. Remove the ignored `[owner_control]` section. Install
   the archive with the new host using
   `mesh-llm plugins install --archive <path> --name operator`. Enable the
   plugin and its web UI. Start the daemon and verify the Operator pages open.
3. For remote access, use the packaged Operator executable to generate separate
   server and client identity files with `keygen`. Set `--admin-bind`,
   `--admin-identity`, `--owner-key` and, where used, `--trust-store` in
   the installed plugin's arguments. Use a reachable UDP address and restrict
   it to the administration network. Without a bind address the listener stays off.
4. Restart the daemon. On the server run `operator endpoint <server-key> <address:port>`.
   Replace the old endpoint token on each client and verify `operator get-config`
   with the client identity and the same owner. Keep private keys on their
   respective machines. An old Mesh token cannot authenticate to Operator.
5. If verification fails, stop the daemon and restore the previous host and
   backed-up configuration together before resuming remote administration.

## Why an RPC instead of HTTP

Mesh's management listener is always on. Administration routes there were
reachable by anything that could open a loopback connection, whether or not a
plugin was installed, so every node carried an administration surface it might
never use. The host's own console and CLI still use loopback routes for the
operations they own, but remote administration is not one of them.

The plugin lane is narrower in both directions:

- a plugin can only call it from its own installed process, and the host
  attributes the call to the plugin it launched;
- the host can refuse the whole family by capability, so an old host is a clean
  startup failure rather than a page that 404s on its first click.

## Identity and authorization

- **The connection is the credential.** The host binds a request to the plugin
  id of the connection that sent it. A plugin cannot act as another plugin, and
  its own manifest decides whether it may exercise the capability at all.
- **Capability gate.** A plugin lists `capability("runtime_control.v1")` in its
  manifest. A host that serves the lane advertises `runtime_control.v1` in
  `InitializeRequest.host_capabilities`; an older host does not, so
  `unsupported_requirement()` refuses the plugin at startup with
  `startup_disabled` instead of failing on its first call. The host also
  re-checks the manifest on each request, so a plugin without the capability
  gets an `INVALID_PARAMS` error even if it builds the request itself.
- **One capability for the family.** The verbs below are operations of a single
  capability; there is no `kv_cache.v1` or `model_lifecycle.v1` to negotiate
  separately. The host decides which operations it serves.
- **Local only.** Nothing here names a peer. A plugin that exposes these
  operations to a remote caller must authorize that caller in its own protocol
  and must not proxy the RPC to another node.

## Wire shape

```proto
message RuntimeControlRequest {
  oneof operation {
    ReadRuntimeConfigRequest read_config = 1;
    ApplyRuntimeConfigRequest apply_config = 2;
    ScanModelInventoryRequest scan_inventory = 3;
    SubmitModelIntentRequest model_intent = 4;
    KvCacheControlRequest kv_cache = 5;
    ReadNodeStatusRequest node_status = 6;
  }
}

message RuntimeControlResponse {
  uint32 status = 1;     // HTTP-equivalent status
  string body_json = 2;  // HTTP-equivalent body
}
```

Each response carries an HTTP-equivalent status and a JSON body. A
request the host refuses as malformed, or one from a plugin without the
capability, answers `proto::ErrorResponse` instead of a `RuntimeControlResponse`.

In Rust, `PluginContext::request_runtime_control` sends the request, checks the
host capability first, and fails if the host has not answered within 60
seconds.

## Operations

### Local node status (`node_status`)

Send an empty `ReadNodeStatusRequest` to sample this node. The response includes
`node_id`, optional hostname (null if unknown), `role` (host, worker or client),
`version`, `serving_models`, `hosted_models`, `vram_bytes` and
`host_ram_capacity_bytes`. Memory values describe capacity. They do not measure
current utilization. A watcher can request a fresh sample on each tick.

### Read configuration: `read_config`

No fields. Answers `200` with:

```json
{
  "node_id": "6d5f…",
  "revision": 3,
  "config_hash": "9c1e…",
  "hostname": "studio",
  "config": { "version": 1, "plugin": [], "downloads": { } }
}
```

`hostname` is omitted when the host has none. Telemetry header values are
redacted on the way out; an apply restores the redacted values it did not
replace, so a read-modify-write does not lose them.

### Apply configuration: `apply_config`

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

| Proto field | Meaning |
| --- | --- |
| `config_json` | The full configuration, not a patch |
| `expected_revision` | The exact revision returned by `read_config`; `0` matches only the initial revision |
| `plugin_command_approvals_json` | JSON array as above; empty means none |

The host compares `expected_revision` with the current revision before touching
anything, so a stale writer cannot clobber a newer change:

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

### Rescan inventory: `scan_inventory`

No fields. Answers `200` with:

```json
{
  "disposition": "executed",
  "snapshot": { "node_id": "…", "revision": 7, "config_hash": "…", "config": { "version": 1 } },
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

`snapshot` is the redacted `read_config` result sampled after the scan. The
caller can validate the node identity without another request.

`disposition` is `executed` for a scan this request ran or `coalesced` when a
concurrent scan was already in flight. Attachments are serialized, so the answer
is never served from a scan that started after this request. A scan that fails
or exceeds 30 seconds answers `503`.

### Model intents: `model_intent`

```json
{ "action": "load", "model": "org/model:Q4_K_M", "profile": "chat" }
```

`action` is `load`, `ensure`, `unload` or `drain`. `unload` and `drain` take a
`model` or an `instance_id`. For `drain`, specify a positive `drain_timeout_secs`
up to and including `runtime.drain_timeout_max_secs`. Omitting the field uses
`runtime.drain_timeout_secs` as the default.

```json
{ "intent_id": "local-1f0c…", "accepted_state": "present" }
```

`accepted_state` is `present` for `load` and `ensure`, `absent` for `unload` and
`draining` for `drain`. An intent lasts for the daemon session; it is not a
persisted configuration change. Unknown fields are rejected, and an available
intent channel is required: `503` when it is not.

`load` and `ensure` accept a `profile`. `load` also accepts optional
load-time sizing:

```json
{ "action": "load", "model": "org/model:Q4_K_M", "ctx_size": 8192, "parallel": 1 }
```

`ctx_size` is a number of tokens and `parallel` a number of lanes; both must be
positive integers when present, and an invalid value is rejected with `400`
using the same message the host's own load path returns. Omitted sizing uses the
host's defaults for the model. `ensure` accepts no sizing: it reconciles an
already-declared model at its configured size.

### KV cache: `kv_cache`

`operation` is `status`, `prune` or `clear`; `params_json` carries the
operation's fields. `status` answers the payload below:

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

`prune` takes `{"target_bytes": 4294967296}` and optionally `model_identity`;
`clear` takes an optional `model_identity`. Both answer
`{"freed_bytes": 1073741824, "status": { … }}` with the status payload above.
They answer `409` when no disk cache is active, and `400` for an empty
`model_identity` or for a prune with no `target_bytes` while the cache has no
budget (a zero budget means "no cap", so that prune would clear everything).

## Plugin pages: `http_bindings` access

The listener checks the loopback address and the Host and Origin headers.
These checks do not identify the caller's OS account. Other local accounts
can call `LOCAL` bindings. Use `OWNER` for sensitive reads and privileged
actions, including those used only by the local console.

| Value | Meaning |
| --- | --- |
| `HTTP_BINDING_ACCESS_UNSPECIFIED` (0) | Treated as `LOCAL`; older manifests keep working |
| `HTTP_BINDING_ACCESS_LOCAL` (1) | Trusted-local listener access only (the default) |
| `HTTP_BINDING_ACCESS_OWNER` (2) | Additionally requires the owner-control credential |

```rust
use mesh_llm_plugin::{http_get, plugin_manifest, resource};

let manifest = plugin_manifest()
    .item(resource("demo://admin", "Admin"))
    .item(http_get("/admin", "read_admin").owner_access())
    .build();
```

Register the `read_admin` handler in the plugin's operation router. Keep it
out of the manifest's public operations list. Publishing it as a general tool
would expose a second entry point without the binding's owner check.

The SDK requires the host to advertise `owner_http_bindings.v1` at startup
when a manifest declares an `OWNER` binding. Older hosts cannot enforce that
requirement, so the SDK refuses to start the plugin there. A manifest with
only `LOCAL` or unspecified bindings needs no such capability. There is no
`PUBLIC` access mode.

For `OWNER`, send `Authorization: Bearer <token>`. An invalid or missing
credential returns `401` even on loopback. The host creates
`owner-control-token-v2` beside its owner keystore with mode `0600` on Unix.
The file contains 32 random bytes encoded as hex. Setting
`MESH_LLM_OWNER_CONTROL_TOKEN_FILE` changes where the CLI looks for the token.
The host continues to use the path beside its keystore.

## Compatibility

- **Capability.** As above: list `runtime_control.v1` in the manifest and check
  `host_capabilities` before the first call.
- **Additive.** New operations may appear, and responses may gain fields. Keep
  reading the ones named here and ignore unknown fields; existing operation
  numbers, request fields and response fields keep their names and meanings.
- **One-way cut.** The retired routes and `mesh-llm runtime …` commands do not
  come back. A plugin that supported both hosts must branch on the capability
  and treat an old host as unsupported.

## Example

```rust
use mesh_llm_plugin::{PluginContext, host_capabilities, proto};

async fn apply_config(
    context: &mut PluginContext<'_>,
    config: serde_json::Value,
    expected_revision: u64,
) -> anyhow::Result<()> {
    if !context.host_supports(host_capabilities::RUNTIME_CONTROL) {
        anyhow::bail!("this host cannot apply runtime configuration");
    }
    let response = context
        .request_runtime_control(proto::RuntimeControlRequest {
            operation: Some(proto::runtime_control_request::Operation::ApplyConfig(
                proto::ApplyRuntimeConfigRequest {
                    config_json: serde_json::to_string(&config)?,
                    expected_revision,
                    plugin_command_approvals_json: String::new(),
                },
            )),
        })
        .await?;
    match response.status {
        200 => Ok(()),
        409 => anyhow::bail!("configuration changed; re-read and retry"),
        _ => anyhow::bail!("apply failed: {}", response.body_json),
    }
}
```

A configuration write is a conditional write: read, edit, then apply at the
revision you read, and re-read on `409`.
