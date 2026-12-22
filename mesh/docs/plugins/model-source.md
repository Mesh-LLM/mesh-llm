# Model sources (`model_source.v1`)

> Draft contract. It may change before it is released.

A `model_source.v1` plugin provides an alternative transport for acquiring model
files — for example a private corporate registry (Artifactory, Harbor/OCI, S3,
GCS, R2), a local NAS mirror, an enterprise CDN, an air-gapped cache,
BitTorrent/Pirate Face, or IPFS — without baking third-party protocols or
dependencies into MeshLLM core.

## Division of responsibilities

The **plugin** owns transport, indexing, and source-specific credentials (via
its own `config_schema` and `[[plugin]]` settings):

- Resolving whether a repository or file is listed (`availability`)
- Optionally resolving a direct URI (`s3://...`, `oci://...`, `nas://...`,
  `bt://...`, `magnet:?...`) to a stable content ID / ETag / digest (`resolve`)
- Optionally searching private/non-Hugging-Face catalogs (`search`)
- Optionally listing repository files, immutable 40-hex commit SHA, and branch
  membership (`describe`)
- Downloading bytes into a host-owned staging directory (`fetch`) and handling
  best-effort cancellation (`cancel`)
- Optionally serving byte ranges (`read_range`) for sparse readers
- Optionally reacting to verified local cache commits (`notify_cached`) for
  opt-in seeding or peer gossip over `mesh_channel`

The **host** owns every policy, trust, and storage boundary:

- **Opt-in source ordering:** `[downloads].sources` defaults to
  `["huggingface"]`. A plugin is never invoked unless the operator lists its
  plugin name in `[downloads].sources`, per-model
  `[[models]].download_sources`, or `--download-source <source>`.
- **Integrity & cache commits:** the host creates a unique staging directory
  per attempt (and sweeps stale staging directories and `.verify-*` temp blobs
  left by crashes), verifies every staged file canonicalizes strictly inside
  `dest_dir`, verifies the exact requested file set (rejecting missing or
  unrequested extra files) and pinned 40-hex commit SHA (whether pinned by the
  caller or established by `describe`) before installing any file, copies each
  file to a host-owned temporary inode before SHA-256 verification (eliminating
  TOCTOU against open file descriptors or hardlinks), commits atomically into
  the canonical local cache, sends best-effort `cancel` to the live plugin on
  request-local timeout or caller cancellation (keeping the cancel guard armed
  until the RPC settles, without tearing down unrelated concurrent fetches),
  and deletes the staging directory on both success and failure.
- **Digest trust preference:** for repo-addressed plugin downloads when
  `"huggingface"` is included in the effective sources and reachable online,
  the host queries Hugging Face LFS tree metadata first and verifies
  plugin-fetched bytes against those host-sourced SHA-256 digests. If Hugging
  Face metadata is unavailable (or `"huggingface"` is omitted from
  `[downloads].sources`), the host falls back to the configured plugin's
  declared SHA-256 digests — meaning the configured plugin is trusted for
  integrity in that case.
- **Offline mode:** when `HF_HUB_OFFLINE=1`, the host never calls
  `model_source.v1` plugins for fetch, resolve, describe, search, availability,
  or range reads; already-cached direct URIs remain resolvable offline via
  their recorded cache alias.
- **License gates / auth errors:** HTTP `401` (`AuthRequired`) and `403`
  (`Forbidden`) responses from Hugging Face never fall back to a plugin. Note
  that for anonymous callers (no Hugging Face token), Hugging Face answers `401`
  rather than `404` when a repository does not exist on Hugging Face. Because
  `401` never falls back, a repository that exists *only* in a private mirror,
  NAS, or corporate registry will not be reached when `"huggingface"` is listed
  first (`["huggingface", "corp-nas"]`). Put the private plugin ahead of
  `"huggingface"` (e.g. `["corp-nas", "huggingface"]` or `["corp-nas"]`) or set
  `download_sources = ["corp-nas"]` on that `[[models]]` entry; conversely, keep
  `"huggingface"` ahead of plugins (or set `download_sources = ["huggingface"]`)
  for repositories where Hugging Face auth/license gates must be enforced.
- **Peer stage-fetch isolation:** split-stage loads (including peer-supplied
  DFlash drafts and split-coordination stage resolution) run under a
  peer-originated scope that unconditionally excludes `model_source.v1`
  plugins — neither direct URI schemes nor repo-addressed fallback are invoked.
  Plugin-only meshes should pre-stage models locally on participating nodes. By
  contrast, a model the operator explicitly configured locally with
  `lifecycle.load = "on_demand"` still resolves through its configured
  `download_sources` when first woken by an incoming request: the peer only
  triggers load timing for an operator-declared model, never the model
  reference or source.
- **Receipt audit trust model & sparse reads:** when `"huggingface"` is in the
  effective sources for the repository (from CLI `--download-source`, per-model
  `[[models]].download_sources`, or `[downloads].sources`), receipt audits
  always verify branch membership against Hugging Face and require expected LFS
  SHA-256 digests from Hugging Face before accepting locally cached or
  plugin-fetched bytes. In explicit plugin-only mode (`"huggingface"` omitted,
  such as an air-gapped private corporate registry or local NAS), the
  branch-attesting plugin's `describe(branch)` pins both the provider and the
  expected 40-hex commit and per-shard SHA-256 digests across cache hits and
  fresh fetches (failing closed unless `branch_contains_commit == Some(true)`
  and `revision` matches the claimed commit). Ordinary cold plugin audits stay
  on sparse byte-range reads (`read_range` into a bounded `SparseCopy` cache);
  full multi-shard model downloads during audits are disabled by default and
  require `[downloads].allow_full_audit_downloads = true`.
- **`notify_cached` scoping:** files fetched from a `model_source.v1` plugin
  notify only that supplying plugin (never leaking across unrelated plugins in
  the source list). Files fetched from Hugging Face notify opted-in plugins in
  effective sources only for files freshly downloaded over the network (never
  for pre-existing local cache hits) and only when no Hugging Face auth token
  is configured (via `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`,
  `$HF_HOME/token`, `$XDG_CACHE_HOME/huggingface/token`, or
  `~/.cache/huggingface/token`).
- **Admission decoupling:** model admission never depends on a `model_source.v1`
  plugin's availability.
- **Windows symlink note:** when committing repo-addressed models into the
  Hugging Face cache layout, the host creates a relative symlink from
  `snapshots/<commit>/<file>` to `blobs/<sha256>` (falling back to a hard link
  or copy on Windows accounts without symlink privileges). Skippy's HF package
  indexer only trusts the local blob digest when the snapshot entry is a
  symlink; without Developer Mode or Administrator privileges on Windows,
  serving a mirror-only or air-gapped repo-addressed model falls back to
  querying Hugging Face for the SHA-256. Enable Windows Developer Mode (or use
  a direct URI such as `nas://...` / `s3://...`) in air-gapped Windows
  environments until Skippy accepts host-verified digests directly.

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
            .uri_schemes(["s3", "corp"])
            .supports_resolve(true)
            .supports_describe(true)
            .supports_search(true)
            .supports_range_read(true)
    ])
    .with_model_source(|request, _context| {
        Box::pin(async move {
            match request {
                ModelSourceRequest::Availability { repo, .. } => {
                    Ok(ModelSourceResponse::Availability(ModelSourceAvailability {
                        listed: true,
                        summary: Some(format!("mirrored {repo} on corp S3")),
                        ..Default::default()
                    }))
                }
                ModelSourceRequest::Resolve { .. } => { /* map URI -> content_id / ETag */ }
                ModelSourceRequest::Search { .. } => { /* return private catalog hits */ }
                ModelSourceRequest::Describe { .. } => { /* return commit + files */ }
                ModelSourceRequest::Fetch(fetch) => { /* write files into fetch.dest_dir */ }
                ModelSourceRequest::Cancel { .. } => {
                    Ok(ModelSourceResponse::Cancel(ModelSourceAck { accepted: true }))
                }
                ModelSourceRequest::ReadRange { .. } => { /* return base64 byte range */ }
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
| `availability` | Annotate search hits (`listed`, `revision`, `content_id`, `size_bytes`, `license_gate`, `summary`, `metadata`) | Best-effort with bounded concurrency and a short timeout; never fails search |
| `resolve` | Map a direct URI (`s3://`, `oci://`, `nas://`, `bt://`, `magnet:?`) to a stable `content_id` before fetching | Prevents authority/bucket cache collisions and supports cache invalidation for mutable tags; plugins returning `content_id` from both `resolve` and `fetch` must return the same ID for the same immutable artifact |
| `search` | Surface private or local-only models not listed on Hugging Face | Best-effort; merged into `/api/search` when `supports_search = true` |
| `describe` | Return immutable 40-hex `revision`, `files`, and optional `branch_contains_commit` | Used for HF-less quant resolution and plugin-only receipt audit branch verification |
| `fetch` | Write requested files into host-owned `dest_dir` | Host validates exact file set, pinned commit, path containment, copies to host-owned temp inodes, verifies SHA-256 before install, commits atomically, and cleans up `dest_dir` |
| `cancel` | Best-effort cancellation of an in-flight `fetch_id` | Sent to the live plugin on request-local timeout or caller cancellation without tearing down unrelated fetches |
| `read_range` | Sparse byte-range read for random-access sources (CDN, S3, NAS, mirror) | Optional capability gated by opt-in sources, offline/peer isolation, and a 16 MiB per-read cap |
| `notify_cached` | Inform opted-in plugins that the host committed verified model files | Plugin fetches notify only the supplying plugin; unauthenticated HF fetches notify opted-in plugins declaring `supports_notify_cached` |

## Peer gossip and seeding

Plugins that implement P2P swarm gossip or opt-in seeding combine
`model_source.v1` (`supports_notify_cached(true)`) with existing core plugin
primitives:

- `mesh_channel` and `mesh_event_peer_up` / `mesh_event_peer_down` for peer
  swarm announcements
- `plugin_status.v1` for `/api/status` transfer/seeding snapshots
- `config_schema` and `web_ui` for plugin-owned settings (DHT, upload caps,
  stall timeouts, index URLs)
