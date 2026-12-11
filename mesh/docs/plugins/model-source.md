# Model sources (`model_source.v1`)

> Draft contract. It may change before it is released.

A `model_source.v1` plugin provides an alternative transport for acquiring model
files — for example a BitTorrent/Pirate Face client, a local LAN mirror, an
enterprise artifact registry, or an IPFS gateway — without baking third-party
protocols or dependencies into MeshLLM core.

## Division of responsibilities

The **plugin** owns only transport and source-specific indexing:

- Resolving whether a repository or file is listed (`availability`)
- Optionally listing repository files, immutable 40-hex commit SHA, and branch
  membership (`describe`)
- Downloading bytes into a host-owned staging directory (`fetch`)
- Optionally reacting to verified local cache commits (`notify_cached`) for
  opt-in seeding or peer gossip over `mesh_channel`

The **host** owns every policy, trust, and storage boundary:

- **Opt-in source ordering:** `[downloads].sources` defaults to
  `["huggingface"]`. A plugin is never invoked unless the operator lists its
  plugin name in `[downloads].sources`, per-model
  `[[models]].download_sources`, or `--download-source <source>`.
- **Integrity & cache commits:** the host creates a unique staging directory
  per attempt, verifies every staged file canonicalizes strictly inside
  `dest_dir`, verifies SHA-256 digests for all files before installing any of
  them, fails closed when an expected SHA-256 or 40-hex commit SHA is missing,
  atomically commits blobs and snapshot symlinks into the canonical local cache,
  and deletes the staging directory on both success and failure.
- **License gates / auth errors:** HTTP `401` (`AuthRequired`) and `403`
  (`Forbidden`) responses from Hugging Face never fall back to a plugin.
- **Peer stage-fetch isolation:** direct URI schemes declared by a plugin (such
  as `bt://` or `magnet:?`) are allowed only on local CLI/config paths when the
  plugin is opted in, and are unconditionally refused on peer stage-fetch paths.
- **Admission decoupling:** model admission never depends on a `model_source.v1`
  plugin's availability.

## Plugin contract

Declare the capability in the manifest and register a handler:

```rust
use mesh_llm_plugin::model_source::{
    model_source, ModelSourceAck, ModelSourceAvailability, ModelSourceRequest,
    ModelSourceResponse,
};

let plugin = SimplePlugin::new(/* ... */)
    .with_manifest(plugin_manifest![
        model_source()
            .uri_schemes(["bt", "magnet"])
            .supports_describe(true)
            .supports_notify_cached(true)
    ])
    .with_model_source(|request, _context| {
        Box::pin(async move {
            match request {
                ModelSourceRequest::Availability { repo, .. } => {
                    Ok(ModelSourceResponse::Availability(ModelSourceAvailability {
                        listed: true,
                        ..Default::default()
                    }))
                }
                ModelSourceRequest::Describe { .. } => { /* ... */ }
                ModelSourceRequest::Fetch(fetch) => { /* write files into fetch.dest_dir */ }
                ModelSourceRequest::NotifyCached { .. } => {
                    Ok(ModelSourceResponse::NotifyCached(ModelSourceAck { accepted: true }))
                }
            }
        })
    });
```

On the wire this is `InvokeServiceRequest` with `SERVICE_KIND_MODEL_SOURCE`
(`service_name = "model_source"`). It is host-private and is never projected as
an MCP tool or an HTTP route.

By default (`required(true)`), a plugin declaring `model_source.v1` fails to
initialize on a host that does not list `model_source.v1` in
`InitializeRequest.host_capabilities`.

## Operations

| `op` | Purpose | Host behavior |
|---|---|---|
| `availability` | Annotate search hits (`listed`, `seeders`, `infohash`, `license_gate`, `metadata`) | Best-effort with a short timeout; never fails search |
| `describe` | Return immutable 40-hex `revision`, `files`, and optional `branch_contains_commit` | Used for HF-less quant resolution and receipt audit branch verification (receipt audits fail closed unless `branch_contains_commit == Some(true)`) |
| `fetch` | Write requested files into host-owned `dest_dir` | Host checks path containment, verifies SHA-256 across all files before install, commits atomically, and cleans up `dest_dir` |
| `notify_cached` | Inform opt-in plugins that the host committed verified model files | Best-effort fan-out to plugins declaring `supports_notify_cached`; never fails a download |

## Peer gossip and seeding

Plugins that implement P2P swarm gossip or opt-in seeding combine
`model_source.v1` (`supports_notify_cached(true)`) with existing core plugin
primitives:

- `mesh_channel` and `mesh_event_peer_up` / `mesh_event_peer_down` for peer
  swarm announcements
- `plugin_status.v1` for `/api/status` transfer/seeding snapshots
- `config_schema` and `web_ui` for plugin-owned settings (DHT, upload caps,
  stall timeouts, index URLs)
