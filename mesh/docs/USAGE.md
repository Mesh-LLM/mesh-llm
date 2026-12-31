# Usage Guide

Use this operational reference for installation details, setup, service mode,
model storage, and runtime control.

For command-by-command CLI usage, model resolution rules, and JSON automation examples, see [CLI guide](https://meshllm.cloud/docs/reference/cli/). For the field-by-field `config.toml` reference, see the [canonical configuration reference](https://meshllm.cloud/docs/configuration/config-reference/).

## Installation details

Install the latest release executable:

```bash
curl -fsSL https://meshllm.cloud/install.sh | bash
```

On Windows, use PowerShell:

```powershell
irm https://meshllm.cloud/install.ps1 | iex
```

To opt into the latest published prerelease bundle instead:

```bash
curl -fsSL https://meshllm.cloud/install.sh | bash -s -- --pre-release
```

On macOS and Linux, follow the installer's printed `PATH` instructions.
On Windows, open a new terminal if the installer updated your user `PATH`.
If setup didn't run during installation, use `mesh-llm setup` to configure
the runtime and optionally install the background service. For a foreground
node, skip the service with `mesh-llm setup --no-service`.

On Windows the installer also adds a **MeshLLM** entry to the Start menu. It
opens the web console at `http://127.0.0.1:3131/`, starting the node first when
it is not running: through the `mesh-llm` scheduled task when `setup` installed
the service, otherwise with `mesh-llm serve` in the background. Set
`MESH_LLM_INSTALL_NO_SHORTCUT=1` (or pass `-NoShortcut` to a saved copy of the
script) to skip it.

It also installs the MeshLLM notification-area icon from the
[Mesh-LLM/mesh-llm-tray](https://github.com/Mesh-LLM/mesh-llm-tray) release
pinned in the script, into `%LOCALAPPDATA%\Programs\MeshLLM Tray`, only when
the download matches the SHA-256 pinned with it, and starts it after `setup`
in an interactive session. The icon shows
whether the node is up and opens the console. Starting the node from the icon
requires the scheduled task created when you opt into the background service
during `setup`. The icon can also stop the node. Tick
**Start with Windows** in its menu to keep it. In an interactive session a
copy that is already running is stopped, replaced and started again; otherwise
it is kept. `mesh-llm uninstall` stops and removes the icon it installed, with
its Start with Windows entry, so the installer adds it only when the installed
`mesh-llm uninstall --dry-run` plans that step. Set `MESH_LLM_INSTALL_NO_TRAY=1` (or
pass `-NoTray`) to skip it.

If you set `MESH_LLM_VULKAN_AVAILABLE=1` on 0.80.0 because `vulkaninfo` is
unavailable, use `SKIPPY_VULKAN_AVAILABLE=1` in your shell or service
environment before restarting the upgraded host.

Source builds must use `just`:

```bash
git clone https://github.com/Mesh-LLM/mesh-llm
cd mesh-llm
just build
```

Requirements:

- `just`
- `cmake`
- Rust toolchain
- Node.js 24 and pnpm 10 or newer for the console
- `sccache` and the [platform linker](../../CONTRIBUTING.md#prerequisites)

Backend-specific notes:

- NVIDIA builds require `nvcc`
- AMD builds require ROCm/HIP
- Vulkan builds require the Vulkan development files and `glslc`
- CPU-only and Jetson/Tegra are also supported

For full build details, see [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Common commands

Choose one startup command per machine. If a node is already running, use
[local runtime control](#local-runtime-control) to load a model into it.

| Task | Command |
| --- | --- |
| Start a model without public discovery | `mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M` |
| Use another node's model by invite | `mesh-llm client --join-file invite.txt` |
| Join a public mesh as a client | `mesh-llm client --auto` |
| Join a public mesh as a serving node | `mesh-llm serve --auto` |
| Look for a named public mesh | `mesh-llm discover --name "my-mesh"` |
| Inspect local GPUs | `mesh-llm gpus` |

To pin an inference request to a specific mesh provider, use the HTTP API's
`x-mesh-target` header alongside the exact model ID. See
[provider selection](PROVIDER_SELECTION.md) for discovery, curl and SDK examples,
fail-closed behavior, and paid-provider requirements.

Mesh workflow details live in [MESHES.md](MESHES.md). Big-model split serving
lives in [SKIPPY_SPLITS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/SKIPPY_SPLITS.md).

If you run `mesh-llm` with no arguments, it prints a short usage summary and exits. Use `mesh-llm --help` for the full reference. It does not start the console or bind ports until you choose a mode.
Bare `mesh-llm serve` loads startup models from `[[models]]` in `~/.mesh-llm/config.toml`.

## Benchmark tuning

`mesh-llm benchmark tune` measures local model-serving throughput for already-downloaded local models. It resolves local targets, plans safe startup settings, creates temporary per-trial configs, starts isolated local `mesh-llm serve` children, sends OpenAI-compatible chat-completion requests, reports decode tok/s plus setup/readiness/request/shutdown/total timing stats for each context/batch/ubatch/mmap/mlock/flash-attention/speculative-decoding candidate, and keeps trial logs in a `mesh-llm-tune` folder in the system temporary directory. The report gives the path of each log.

Benchmark tune reports the raw highest-throughput trial, the Pareto frontier for decode tok/s versus `ctx_size`, and a recommended trial. By default, the recommendation treats candidates within `10.0%` of the raw best decode tok/s as throughput-equivalent, then chooses the largest context window among those candidates. Decode tok/s here is completion tokens over the whole request, prefill included. The readiness request sends a different prompt, so it doesn't put the measured one in the cache. A trial's `prefill` counts show how many prompt tokens were cached anyway and how long the rest took. They're missing when the trial failed or the server didn't report them all, and missing means unknown, not uncached.

```bash
mesh-llm benchmark tune --model /models/qwen3-8b.gguf
mesh-llm benchmark tune --models /models/qwen3-8b.gguf,/models/mixtral.gguf --json
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --ctx-sizes 4096,8192,16384 --batch-sizes 1024,2048 --ubatch-sizes 256,512
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --mmap-values auto,true,false --mlock-values true,false
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --flash-attention on,off
mesh-llm benchmark tune --model /models/qwen3-mtp.gguf --speculative-types auto
mesh-llm benchmark tune --model /models/qwen3-mtp.gguf --speculative-types mtp --debug-telemetry --json
mesh-llm benchmark tune --model /models/qwen3-mtp.gguf --speculative-types mtp,mtp-ngram,disabled --spec-draft-max-tokens 4,8,16
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --throughput-tolerance-pct 2.5
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --apply
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --apply --replace-existing
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --launch-args
```

If `--mmap-values` is omitted, benchmark tune tries `auto`, `true`, and `false`. If `--mlock-values` is omitted, it tries `false` and only tries `true` when the current mlock limit can cover the evaluated budget. If `--flash-attention` is omitted, flash attention is not varied during the sweep; when supplied (e.g. `--flash-attention on,off`), trial count doubles and the recommendation applies the best flash attention setting.
If `--speculative-types` is omitted, benchmark tune uses `auto`: native MTP and the bounded MTP + request-local N-gram cache composite are tried for MTP-looking targets, locally discoverable draft models are tried when available, and a disabled baseline is included for comparison. Use `--speculative-types mtp,mtp-ngram,draft,disabled` to force an explicit speculative sweep, or `--no-speculative-tune` to run only the disabled baseline.
Use `--apply` to write the recommended settings into `~/.mesh-llm/config.toml`, and combine with `--replace-existing` to overwrite existing writable recommendation fields. `--launch-args` runs the same trials and prints generated `mesh-llm serve` arguments for local launch without writing config, so it cannot be combined with `--apply`.
Use `--debug-telemetry` when proving speculative decoding behavior: each trial log includes Skippy debug telemetry, including `llama_stage.native_mtp.*` summary attributes for MTP drafted, accepted, rejected, and accept-rate counts.

Use `mesh-llm gpus detect` when you want to refresh the raw hardware fingerprint, bandwidth, and compute hints rather than benchmark model-serving throughput.

## Setup

Use `mesh-llm setup` after the executable is installed. It configures the native runtime and can install the background service on macOS, Linux, and Windows.

See [CLI guide](https://meshllm.cloud/docs/reference/cli/) for the setup flags and the service options.

## Model catalog

List or fetch models from the built-in catalog:

```bash
mesh-llm download
mesh-llm download 32b
mesh-llm download 72b --draft
```

Draft pairings for speculative decoding:

| Model | Size | Draft | Draft size |
|---|---|---|---|
| Qwen2.5 (3B/7B/14B/32B/72B) | 2-47GB | Qwen2.5-0.5B | 491MB |
| Qwen3-32B | 20GB | Qwen3-0.6B | 397MB |
| Llama-3.3-70B | 43GB | Llama-3.2-1B | 760MB |
| Gemma-3-27B | 17GB | Gemma-3-1B | 780MB |

## Specifying models

`mesh-llm serve --model` accepts several formats. Hugging Face-backed models are cached in the standard Hugging Face cache on first use.

```bash
mesh-llm serve --model Qwen3-8B
mesh-llm serve --model Qwen3-8B-Q4_K_M
mesh-llm serve --model https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf
mesh-llm serve --model bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf
mesh-llm serve --gguf ~/my-models/custom-model.gguf
mesh-llm serve --gguf ~/my-models/qwen3.5-4b.gguf --mmproj ~/my-models/mmproj-BF16.gguf
```

### Serve a local GGUF for development

Use `--local-model-only` to test one model directly with Skippy. This starts
the OpenAI-compatible API at `http://127.0.0.1:9337/v1` without discovery,
peers, plugins, the console, or the management API.

```sh
mesh-llm serve --local-model-only --gguf /models/model.gguf
```

Pass absolute paths to `--gguf`, `--model`, and `--mmproj`. Resolve symlinks
first, for example with `realpath` on a Hugging Face cache entry. This mode
can't resolve catalog names or Hugging Face references. The complete model
must fit within local capacity and any `--max-vram` limit.

For production clients, including tool calls, use regular `mesh-llm serve`.
It handles request normalization and can route to peers or split a model.
Use `--headless` to hide the console UI while keeping the management API.

### Serve chat, speech, and embeddings together

Start one node with Qwen3 for chat, Whisper for transcription and MiniLM
for embeddings. This example works with the v0.81.0 release. Run it in a
fresh directory with the API and console ports free.

```bash
curl -fL https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.bin -o ggml-tiny.bin

mesh-llm serve \
  --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M \
  --model "$PWD/ggml-tiny.bin" \
  --model second-state/All-MiniLM-L6-v2-Embedding-GGUF:Q8_0
```

In a second terminal, list the available models and their operations.
The OpenAI-compatible `/v1/models` list includes only language models.

```bash
curl -fsS 'http://127.0.0.1:9337/mesh/v1/models?available=true' \
  | jq '.data[] | {id, operations}'
```

Use the ID for each operation on the same listener. The local Whisper file
can have an ID starting with `local-gguf/sha256-`.

| Operation | Endpoint |
| --- | --- |
| `chat` | `POST /v1/chat/completions` |
| `transcription` | `POST /v1/audio/transcriptions` |
| `embedding` | `POST /v1/embeddings` |

**ONNX support** arrived after v0.81.0. With a build that supports
`mesh-llm models search --onnx` and a matching runtime, you can also pass
an ONNX directory or its primary graph to `--model`. See the
[Skippy task model examples](https://github.com/Mesh-LLM/skippy/blob/004cbf758946916888969a7b29fe263beed1372e/docs-site/content/running-models/onnx.mdx).

## Startup config

`mesh-llm serve` also loads startup models from `~/.mesh-llm/config.toml` by default.

Use the persisted TOML for future starts or reloads. It does not rewrite active
sessions in place, and request payload values still win over any request
defaults from the file.

### Split a pre-copied local GGUF across nodes

Use `source_policy = "local-required"` when every split-serving node already
has the same GGUF bytes and the runtime must never fetch or copy the model. Use
the same logical `model` value on every node; `hardware.model_path` is
node-local and may be a different absolute path on each host. On Windows, write
it in single quotes, as in `model_path = 'C:\models\orca-70b-q4-k-m.gguf'`: TOML
reads a backslash in double quotes as an escape.

Node A can use `/etc/mesh-llm/node-a.toml`:

```toml
[[models]]
model = "orca-70b-q4-k-m"

[models.hardware]
model_path = "/srv/models/orca/orca-70b-q4-k-m.gguf"

[models.skippy]
source_policy = "local-required"
```

Node B can use the same logical model with its own path in
`/etc/mesh-llm/node-b.toml`:

```toml
[[models]]
model = "orca-70b-q4-k-m"

[models.hardware]
model_path = "/mnt/fast-storage/llms/orca-70b-q4-k-m.gguf"

[models.skippy]
source_policy = "local-required"
```

Start an unpublished mesh on node A, then use its join token on node B.
For private membership, configure [admission control](MESHES.md#ownership-and-admission-control)
on the participating nodes:

```bash
# node A
mesh-llm serve --config /etc/mesh-llm/node-a.toml --split

# node B
mesh-llm serve --config /etc/mesh-llm/node-b.toml --split --join <token>
```

For a split GGUF set, point `model_path` at the first shard on each node. Every
numbered shard must be present beside it and use the standard GGUF shard
naming. The directory may still differ per node:

```toml
[models.hardware]
model_path = "/srv/models/orca/orca-70b-q4-k-m-00001-of-00004.gguf"
```

The CLI naming form is also supported. Put the policy in a small config file:

```toml
# /etc/mesh-llm/strict-local.toml
[defaults.skippy]
source_policy = "local-required"
```

Then give every node the same plain alias and its own local source path:

```bash
# node A
mesh-llm serve --config /etc/mesh-llm/strict-local.toml \
  --gguf /srv/models/orca/orca-70b-q4-k-m.gguf \
  --model orca-70b-q4-k-m --split

# node B
mesh-llm serve --config /etc/mesh-llm/strict-local.toml \
  --gguf /mnt/fast-storage/llms/orca-70b-q4-k-m.gguf \
  --model orca-70b-q4-k-m --split --join <token>
```

Strict local-source behavior has these operator-visible invariants:

- A source must be an absolute, regular, non-symlink local GGUF path. A
  sharded source must start at `-00001-of-000NN.gguf`; every shard is part of
  the identity. Direct GGUFs are supported, but `hf://` layer packages are not
  valid strict-local sources.
- A plain GGUF is identified by its SHA-256. For a sharded set, mesh-llm hashes
  every shard and derives an order-sensitive aggregate SHA-256 from the shard
  ordinal, size, and digest. The resulting `local-gguf://sha256/...` identity
  and synthetic manifest contain no absolute path or filename.
- The first strict content-addressed verification of a source snapshot hashes
  every source byte and never consults the persistent digest sidecar. Within
  one process, later inventory/load checks may reuse that verified identity
  only while file size, modification time, inode change time, device, and
  inode remain unchanged; otherwise they rehash.
  The persistent cache at `~/.mesh-llm/cache/hashes` (or
  `MESH_LLM_HASH_CACHE_DIR`) remains limited to legacy path-local identities in
  `fallback` mode, and to the name an already hashed local GGUF is listed
  under. That name finds the file only while the cache holds its digest and the
  file is unchanged. After the file changes, or the cache is emptied or moved,
  load the file once by its path. A changed file then has a new name.
  Names are looked up only in the Hugging Face cache folder. After a restart,
  a file elsewhere needs its path, or `hardware.model_path` in its config
  entry. The registered path is only a node-local locator.
- Strict inventory and load never consult the model catalog or Hugging Face
  and never use peer artifact transfer. A missing file, incomplete shard set,
  or SHA-256 mismatch excludes that node or fails startup instead of fetching
  replacement bytes.
- Treat the configured GGUF set as immutable for the lifetime of a strict
  topology. mesh-llm verifies its identity during inventory and immediately
  before load, but the native runtime subsequently opens the operator-owned
  path; this mode is not a sandbox against another local process replacing the
  file in that final interval.
- Nodes must advertise local-GGUF content-ID support before they can enter a
  strict split topology. Older nodes, where the additive capability is absent,
  are excluded before coordinator election and revalidated again before
  package inventory. They may remain in the mesh for compatible work, but
  cannot host this strict-local split.
- Omitting `source_policy`, or setting it to `"fallback"`, preserves the
  existing resolver and mixed-version behavior, including catalog, Hugging
  Face, and peer artifact transfer where eligible. A model-level policy
  overrides `[defaults.skippy]`; leaving it unset inherits the default.

## Request logging

The embedded console includes a local **Logs** tab for request history,
details, and bounded maintenance operations. It is not a public mesh service:
the log routes accept trusted-local management access only. The request ledger
shows active requests and terminal outcomes, and uses a dedicated log event
stream with an authoritative REST refresh and bounded polling recovery when
needed. Ledger filters are applied through REST hydration; only supported
request-ID filters are sent to the stream, and the last cursor is reused when
the stream reopens. A host without the logs capability remains inert rather
than retrying the old status stream.

Logging retains metadata by default. Redacted artifact capture is an explicit
configuration choice and never restores data that was not captured. For
retention, exports, scoped cleanup, webhook retry, privacy, and recovery
guidance, use [LOGGING.md](LOGGING.md).

## Runtime mode and daemon lifecycle

The `[runtime]` section controls daemon-level behavior: operating mode, startup
failure policy, drain timeouts, and opt-in host activity adaptation.

```toml
[runtime]
mode = "serve"                        # "client" | "serve" (default) | "on_demand"
startup_failure_policy = "best_effort" # "best_effort" (default) | "fail_fast"
drain_timeout_secs = 30               # 1..=3600, default 30
drain_timeout_max_secs = 300          # 1..=3600, default 300, must be >= drain_timeout_secs

[runtime.activity]
enabled = false                       # opt-in, default false
idle_after_secs = 300                 # 30..=86400, default 300
poll_interval_secs = 5                # 1..=60, default 5
resume_debounce_secs = 30             # 0..=300, default 30
response = "pause_remote"             # "pause_remote" (default) | "pause_all" | "reduce_priority"
advertisement = "coarse_state"        # "none" | "availability_only" | "coarse_state" (default) | "private_coarse_state"
```

### Operating modes

- **`serve`** (default, also when the field is absent): the daemon starts mesh
  gossip, discovery, tunnels, management, owner-control, OpenAI ingress, and
  plugins before resolving models. Configured and CLI models load eagerly as
  startup intents.
- **`client`**: read-only safety boundary. The node joins the mesh and routes
  requests but never serves local models. Persisted `client` mode conflicts
  with explicit `serve` or `--model`/`--gguf`/`--mmproj` flags and fails
  **before** listeners start. Remediation: change the config mode to `serve`
  or `on_demand`, or remove the model flags.
- **`on_demand`**: the daemon starts worker-capable but idle. Configured models
  are preference/candidate metadata, not eager intents. Models load only when
  explicitly requested through local commands, owner-control lifecycle
  commands, advisory local demand, or explicit CLI `--model`/`--gguf`
  arguments. Explicit CLI models remain eager startup intents.

### Startup failure policy

- **`best_effort`** (default): continue starting if a configured model fails to
  load. The daemon stays alive and degraded; the error is logged. A model that
  could not be fetched because the network was down is tried again after 15
  seconds, then less and less often, at least every 5 minutes. The wait ends
  when you unload that model, or load it yourself.
- **`fail_fast`**: abort startup if any eager startup model fails to load.
  Applies **only** to eager startup intents. The daemon waits for terminal
  outcomes, then orderly closes listeners and metadata and exits nonzero with a
  bounded summary. Owner and advisory failures never kill the daemon.

### Drain timeout

- `drain_timeout_secs` (default 30): seconds before forcibly unloading a
  draining instance after new work is rejected.
- `drain_timeout_max_secs` (default 300): maximum allowed drain timeout cap.
  Per-command overrides are capped by this value.
- Force drain uses deadline 0 (immediate unload).

### Peer model downloads

A peer that coordinates a split model can ask this node to inventory and load
one stage of it. By default the node fetches what the stage needs: layer
packages and GGUFs from Hugging Face, or package artifacts from the
coordinator. This happens even for a model this node never configured.

```toml
[runtime]
peer_model_downloads = false   # or: mesh-llm serve --no-peer-model-downloads
```

With this setting:

- Configured models, `--model`/`--gguf` models, local API loads, and this
  node's own split coordination still download and serve as usual.
- A peer's stage load is accepted only when its model files are already on
  local disk. Otherwise the node refuses it with an error that names
  `runtime.peer_model_downloads`, and the coordinator logs that error.
- A peer's inventory query for a layer package that is not in the local cache
  gets an empty answer.
- The node tells the mesh in gossip that it refuses peer model downloads.
  A coordinator that knows this leaves the node out of a split when its
  inventory shows it would have to fetch, and reports
  `peer_model_downloads_refused` for it. The split readiness API reports
  the same reason. Older nodes ignore the gossip field and fall back to the
  refusal error above.

`runtime.mode = "client"` also stops peer stage loads, but it stops all local
serving too. Owner-control `load` and `ensure` commands are not affected: they
come from a node with this node's owner key, and they only start models listed
in this node's config.

### Host activity policy

Activity adaptation is **opt-in** (`enabled = false` by default). When enabled,
the daemon detects host activity and adapts inference admission:

- `idle_after_secs` (default 300): seconds of inactivity before transitioning
  to idle.
- `poll_interval_secs` (default 5): how often to poll the activity detector.
- `resume_debounce_secs` (default 30): seconds to wait after activity resumes
  before re-enabling admission.
- `response`: what to do when activity is detected:
  - `pause_remote` (default): reject new inbound QUIC HTTP and stage transport
    work; local API/OpenAI/plugin work continues.
  - `pause_all`: also reject local OpenAI/plugin model dispatch. Management,
    owner-control, health, status, and unload/drain remain reachable.
  - `reduce_priority`: keep admissions open and invoke the best-effort priority
    controller. May surface degraded status on failure.
- `advertisement`: how to advertise admission state to mesh peers:
  - `none`: emit nothing.
  - `availability_only`: publish hosted/serving availability as
    explicitly-known-and-empty while non-admitting.
  - `coarse_state` (default): emit the admission enum and also publish
    known-empty availability for old peers.
  - `private_coarse_state`: emit the enum only when public-discovery mode is off; use
    known-empty availability publicly.

**Platform support**: unsupported platforms report `Unknown` and never infer
idle. So do headless ones, except on Windows (see below). Manual override
(`Auto`/`Active`/`Idle`) is session-only and not persisted in config.
`reduce_priority` is best-effort: it captures the original process state,
applies only through a safe platform capability, and restores on
idle/shutdown.

**On Windows**, the host is active when any of these holds:

- keyboard or mouse input since the previous poll;
- a full-screen app in the foreground (a video too), or presentation mode;
- another program using 15 % or more of one 3D, Compute, Cuda or Graphics
  engine of a GPU, on average since the previous poll. Video and copy engines
  do not count. Neither do the node, the processes it started, the desktop
  compositor, browsers (Chrome, Edge, Firefox, Brave, Opera) and animated
  wallpapers (Wallpaper Engine, Lively).

A node in session 0, such as one started over SSH or by a third-party service
wrapper, only sees the GPU signal. The service that `mesh-llm setup` installs
runs in your own session and sees all three.

An inference server that the node did not start, such as Ollama or Lemonade
behind the `openai-endpoint` plugin, counts as another program. So does an
engine that a plugin started and left running when it exited. A peer's request
to it loads the GPU, so with `pause_remote` or `pause_all` the node pauses
itself. It resumes once the host has been idle for `idle_after_secs` plus
`resume_debounce_secs`, 330 seconds by default. On such a node, use
`reduce_priority` or leave the activity policy off.

**Privacy**: no raw owner payloads, input events, app/window names, usernames,
idle durations, timestamps, or detector errors appear in gossip, public status,
logs, or telemetry. Only the coarse admission enum and known-empty availability
are advertised.

### Daemon states

`/api/status` includes an optional `runtime.daemon_state` field derived with
this precedence:

1. `stopping` — shutdown in progress
2. `degraded` — terminal failure or priority restoration failure
3. `ready_serving` — local model serving inference
4. `ready_proxying` — healthy remote/plugin route, no local serving
5. `ready_idle` — listeners ready, no models loaded
6. `starting` — not yet ready

Coexistence is represented by capability booleans (`worker_capable`,
`local_serving`, `proxying`, `plugin_ingress`, `accepting_local`,
`accepting_remote`), not extra enum combinations.

### Runtime status and activity API routes

- `GET /api/runtime/intents` — filtered intent list, capped at 256 entries.
  Shows durable/configured and session intents, but never raw owner payloads or
  detector details.
- `GET /api/runtime/activity` — current activity policy status.
- `PUT /api/runtime/activity/override` — set manual override (`auto`/`active`/`idle`).
- `DELETE /api/runtime/activity/override` — restore auto.

### Compatibility

Additive defaulted TOML needs no config-version bump. Canonical config still
travels as TOML. Public `/0` and `/1` ALPN remain unchanged. Owner-control ALPN
remains unchanged. Old peers treat missing admission as eligible (legacy
behavior). New lifecycle commands may return typed `CONTROL_UNSUPPORTED` on
older hosts.

The example below shows every configuration section with annotations. All
sections and fields are optional unless noted. A setting you leave out keeps its
automatic value, so copy only what you want to change. The commented lines need
a value of your own, another setting, or a runtime path that is not wired yet.

```toml
# ~/.mesh-llm/config.toml
#
# Comprehensive configuration reference.
#
# Precedence (highest → lowest):
#   explicit request field value
#   → per-model config ([[models]] entry)
#   → [defaults.*] global config
#   → family / topology policy
#   → built-in runtime defaults
#
# Request defaults are merged ONLY at the OpenAI frontend boundary when the
# incoming request field is absent or null. They never enter StageConfig,
# protobuf, or any lower runtime layer.

version = 1

# ---------------------------------------------------------------------------
# GPU assignment policy
# ---------------------------------------------------------------------------

[gpu]
# "auto"   — let the planner pick the best visible device (default)
# "pinned" — require an explicit device= in every model or in [defaults.hardware]
assignment = "auto"
parallel   = 2        # total parallel inference slots across all models

# ---------------------------------------------------------------------------
# Node identity and network
# ---------------------------------------------------------------------------

[owner_control]
bind           = "0.0.0.0:7447"          # QUIC listen address
advertise_addr = "203.0.113.10:7447"     # address announced to peers (same port as bind)

# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

[telemetry]
enabled  = true
endpoint = "http://localhost:4318"       # OTLP/HTTP collector (metrics endpoint)

# ---------------------------------------------------------------------------
# Global defaults — applied to every model that does not override the field
# ---------------------------------------------------------------------------

# --- Context, batching, and KV cache -------------------------------------
[defaults.model_fit]
ctx_size         = 8192          # context window size (tokens)
batch            = 512           # n_batch — prompt-processing chunk
ubatch           = 128           # n_ubatch — micro-batch within a batch
cache_type_k     = "auto"        # KV key dtype: auto f16 q8_0 q4_0
cache_type_v     = "auto"        # KV value dtype (same enum)
flash_attention  = "auto"        # auto enabled disabled
kv_offload       = "auto"        # bool or "auto" — KV residency / offload policy
kv_unified       = "auto"        # bool or "auto"; auto derives from lane count; false selects per-sequence KV
cache_ram_mib    = 0             # host-RAM L2 budget in MiB; 0 = disabled; requires L3
cache_idle_slots = 0             # idle slot retention count (schema-reserved)
prompt_cache     = "auto"        # bool or "auto" — reuse previous prompt KV
swa_full         = false         # sliding-window attention (model-family specific)

# exact-prefix cache sub-section
[defaults.model_fit.prefix_cache]
enabled              = true
max_entries          = 64
max_bytes            = 0         # 0 = no explicit byte cap
min_tokens           = 64
shared_stride_tokens = 32        # stride for shared-prefix record matching
shared_record_limit  = 4         # max retained shared-prefix records
# Durable L3 (disk) KV cache policy, all optional. Leave every key unset to use
# Skippy's defaults. A key left out takes its default whatever other keys are
# set, so each key changes only itself:
# turn_persistence             = "idle-only"        # (default) | turn-end | off
# record_format                = "append-only-delta"  # (default) | full-snapshot
# shutdown_flush               = true              # off by default: write prefixes still in
#                                                    # memory to disk when the model stops
# shutdown_flush_budget_bytes  = 1073741824        # 1 GiB once the flush is on
# shutdown_flush_timeout_ms    = 5000              # 5 s once the flush is on
# model_disk_budget_bytes      = 5368709120        # e.g. a 5 GiB cap for this model
# model_disk_low_water_percent = 75                # requires model_disk_budget_bytes
# Schema-reserved fields (accepted but not yet wired to runtime):
# keep_tokens          = 256     # session prompt retention
# context_shift        = "auto"  # long-context shift
# checkpoint_interval  = 100     # KV checkpoint cadence
# checkpoint_count     = 5       # KV checkpoint retention
# lookup_cache_static  = "/path/to/static.cache"
# lookup_cache_dynamic = "/path/to/dynamic.cache"

# --- Hardware and model loading ------------------------------------------
[defaults.hardware]
# device = "pci:0000:65:00.0"    # stable ID from `mesh-llm gpus`; needs [gpu] assignment = "pinned"
gpu_layers       = "auto"        # integer >= -1, or "auto" (all layers)
safety_margin_gb = 2.0           # reserved headroom; maps to fit_target_mib
# fit_target_mib = 22528         # explicit allocatable-memory target (MiB)
                                 # do NOT write derived values back into TOML
mmap             = "auto"        # bool or "auto" — memory-mapped model load
mlock            = false         # pin model pages in RAM

# Rejected by `mesh-llm config validate` and at startup today:
#   model_runtime (the installed runtime decides: `mesh-llm runtime install`),
#   placement, split_mode, main_gpu, tensor_split, fit_context, direct_io,
#   repack, op_offload, no_host_buffer, warmup, check_tensors, lora_adapters,
#   control_vectors

# staged (skippy) layer ownership — set by planner; override only when manual
# stage_layer_start = 0
# stage_layer_end   = 15

# model artifact — typically set per-model; unusual in [defaults]
# model_path  = "/models/default.gguf"
# hf_repo     = "org/model-GGUF"
# hf_file     = "model-q4_k_m.gguf"
# mmproj      = "mmproj-f16.gguf"

# MoE (Mixture-of-Experts) expert placement
# cpu_moe   = "auto"   # true: every block's routed experts in host memory;
#                      # false or "auto": keep them on the GPU
# n_cpu_moe = 0        # routed experts of the first N blocks in host memory

# --- Throughput, scheduling, and CPU -------------------------------------
[defaults.throughput]
parallel             = 1           # concurrent request slots
continuous_batching  = "auto"      # bool or "auto"
threads              = 8           # CPU inference thread count
threads_batch        = 4           # CPU batch-processing thread count
tuning_profile       = "balanced"  # macro preset: throughput balanced saver
                                   #   throughput → larger batch/ubatch, more parallel
                                   #   balanced   → preserve runtime defaults
                                   #   saver      → smaller batch/ubatch, lower parallel
                                   # explicit low-level fields always win over preset

# Rejected in model config — stays operational/host-level:
# slot_prompt_similarity, priority, cpu_affinity, numa, poll
# threads_http       — HTTP worker pool
# sleep_idle_seconds — power-management idle

# --- Skippy staged serving -----------------------------------------------
[defaults.skippy]
source_policy                   = "fallback" # default; use local-required only for pre-copied GGUFs
prefill_chunking                = "auto"    # auto fixed schedule adaptive-ramp; all but "auto" need a split
# prefill_chunk_size            = 512       # tokens per prefill chunk; split serving only
lifecycle_startup_timeout_ms    = 30000     # stage startup grace period (ms)
lifecycle_health_interval_ms    = 5000      # health-check interval (ms)
# generation_admission_timeout_secs = 300   # max wait for a generation lane (s); also added to the
#                                           # prefill budget, which helps hosts slower than 64 tok/s.
#                                           # 0 = no lane-wait limit; the prefill budget still applies.
#                                           # A request served by another node still has to send its
#                                           # first byte within the routing node's own 5 min limit.
#                                           # A local request is also cut after 10 min without a first
#                                           # byte unless MESH_OPENAI_BACKEND_TIMEOUT_SECS is raised
#                                           # (the local proxy follows it).

# Staged-only / manual topology (set by planner; override carefully)
# prefill_chunk_schedule = "128,256,512"   # custom progressive schedule
# Rejected: binary_stage_transport, stage_model_path, stage_role, stage_topology

# --- Speculative decoding ------------------------------------------------
[defaults.speculative]
strategy                   = "auto"          # auto disabled mtp or a package strategy id
mode                       = "auto"          # external draft-model mode: auto disabled draft
draft_selection_policy     = "auto"          # auto manual heuristic
pairing_fault              = "warn_disable"  # warn_disable fail_open fail_closed
draft_acceptance_threshold = 0.0             # 0.0 = use runtime default
spec_default               = "auto"          # bool or "auto"

# Draft model source (per-model is more typical; these are global fallbacks)
# draft_model = "org/draft-GGUF:Q4_K_M"
# draft_hf_repo    = "org/draft-GGUF"
# draft_hf_file    = "draft-q4_k_m.gguf"

# Native MTP strategy override
# strategy = "mtp"  # force native model MTP when available
# strategy = "disabled"       # disable package/model native MTP
# draft_max_tokens = 1        # MTP/draft max draft-token window (native MTP defaults to the package's prediction_depth, else 1)
# draft_min_tokens = 0        # MTP/draft min draft-token window

# Draft hardware (leave unset to share host model's device)
# draft_gpu_layers   = -1
# draft_device       = "CUDA1"
# draft_threads      = 4
# draft_cache_type_k = "q8_0"
# draft_cache_type_v = "q8_0"

# N-gram proposer and MTP extension.
# `cache` is request-local and requires ngram_max <= 4; `suffix` is a pure-Rust
# longest-suffix (prompt-lookup) matcher allowing ngram_max <= 64.
# ngram_proposer            = "cache"  # cache | suffix
# ngram_min                 = 2
# ngram_max                 = 4
# ngram_max_proposal_tokens = 6        # output budget, separate from ngram_max
# extension_max_tokens      = 6        # fixed request-local continuation horizon

# Target VerifyWindow and native-MTP recovery controls
# verify_window_min_tokens                    = 1
# verify_window_max_tokens                    = 6
# verify_window_pipeline_depth                = 2
# native_mtp_reject_cooldown_tokens           = 4
# native_mtp_suppress_cooldown_drafts         = true
# native_mtp_suppress_cooldown_draft_limit    = 1

# --- Request defaults (merged at OpenAI frontend only) -------------------
[defaults.request_defaults]
# Sampling — explicit request values always win
temperature       = 0.8
top_p             = 0.95
top_k             = 0            # 0 = disabled
min_p             = 0.05
typical_p         = 1.0
top_nsigma        = 0.0
dynatemp_range    = 0.0
dynatemp_exponent = 1.0
repeat_penalty    = 1.1
repeat_last_n     = 64
presence_penalty  = 0.0
frequency_penalty = 0.0
# seed            = 42           # fixed seed; unset = random

# Mirostat sampling (alternative to top_p/top_k)
mirostat_mode          = "disabled"  # "disabled", 1 or 2
mirostat_entropy       = 5.0
mirostat_learning_rate = 0.1

# Stop sequences (string or list of strings)
stop = ["<|im_end|>", "</s>"]

# Token budget
max_tokens = 2048
ignore_eos = false

# Sampler ordering (leave unset to use runtime default)
# samplers         = ["top_k", "top_p", "temperature"]
# sampler_sequence = "kpt"

# Logit bias: token_id → bias delta (TOML inline table)
# logit_bias = { "12345" = -2.0, "67890" = 1.5 }

# Reasoning (for thinking models)
reasoning_format  = "auto"   # auto none deepseek deepseek-legacy hidden
reasoning_enabled = "auto"   # bool or "auto" / "on" / "off"
reasoning_budget  = "auto"   # integer, low/medium/high, auto, or unrestricted

# Chat template (leave unset to use model's embedded template)
# chat_template      = "chatml"
# chat_template_file = "/path/to.jinja"
# Requests that set their own chat_template get a 400 unless this node
# enables the opt-in below. Templates run unsandboxed, so this trusts every
# caller that can reach the node, including mesh-routed requests.
# allow_request_chat_template = false
# jinja              = false
# skip_chat_parsing  = false

# System prompt injected at the start of every conversation
# system_prompt = "You are a helpful assistant."

# Schema-reserved (accepted, not yet wired):
#   dry, xtc, adaptive  — advanced sampler bags
#   backend_sampling    — raw backend sampling passthrough
#   grammar, json_schema, logprobs
#   prefill_assistant, chat_template_kwargs

# When max_tokens remains unset, Mesh caps output at min(8192, context left
# after the prompt). For reasoning-capable chat templates, an omitted/auto
# reasoning budget resolves to min(4096, half the effective output cap).
# low/medium/high map to 1024/4096/8192 and also clamp to half the output cap.
# Numeric budgets are explicit; 0 ends thinking immediately and unrestricted
# removes only the reasoning cap. Explicit request fields override model config,
# which overrides package profiles, which override these fallbacks.
# Generation phase diagnostics report the selected package profile and a
# generation_default_sources map labeling every supported field as request,
# deployment, package, or fallback.

# --- Multimodal ----------------------------------------------------------
[defaults.multimodal]
# mmproj         = "org/repo/mmproj-F16.gguf" # vision projector path or HF ref; usually per-model
# mmproj_url     = "https://huggingface.co/org/repo/resolve/main/mmproj.gguf"
mmproj_offload   = "auto"                     # bool or "auto"
image_min_tokens = 1
image_max_tokens = 4096
media_marker = "<__media__>"
batch_max_tokens = 1024
glm_dsa_policy = "auto"                       # "auto" or "v1"
generation_signal_window = 16

# Schema-reserved (accepted, not yet wired):
#   embeddings, reranking, pooling, vocoder

# --- Advanced server (operational — reject most in model config) ---------
[defaults.advanced.server]
alias = "my-cluster"   # friendly name shown in /api/status
# host, port, reuse_port, timeout, metrics, slots, props, and api_prefix are
# operational or rejected here, not model-settings controls.

# ===========================================================================
# Per-model entries — each [[models]] block overrides specific defaults
#
# List each model once: two entries with the same `model` are rejected
# ("duplicate public served identity"), even with different settings.
# ===========================================================================

# ---------------------------------------------------------------------------
# Example 1: GPU-heavy model with speculative decoding
# ---------------------------------------------------------------------------

[[models]]
model = "unsloth/Qwen3-8B-GGUF:Q4_K_M"

[models.model_fit]
ctx_size        = 16384
batch           = 1024
ubatch           = 256
cache_type_k    = "f16"
cache_type_v    = "f16"
flash_attention  = "enabled"
prompt_cache     = true

[models.model_fit.prefix_cache]
enabled     = true
max_entries = 128
min_tokens  = 128

[models.hardware]
# device = "pci:0000:65:00.0"   # stable ID from `mesh-llm gpus`; needs [gpu] assignment = "pinned"
gpu_layers        = 99          # all layers on GPU
fit_target_mib    = 22528       # 22 GiB target
mmap              = true

[models.throughput]
parallel            = 4
continuous_batching = true
tuning_profile      = "throughput"
threads             = 16
threads_batch       = 8

[models.skippy]
source_policy          = "fallback" # or "local-required" for identical pre-copied GGUFs
# Split serving only; a model that runs on one node does not start with these:
# prefill_chunking       = "schedule"
# prefill_chunk_size     = 256
# prefill_chunk_schedule = "128,256,512,1024"

[models.speculative]
mode                   = "draft"
draft_model            = "unsloth/Qwen3-0.6B-GGUF:Q8_0"
draft_selection_policy = "manual"
pairing_fault          = "warn_disable"
draft_max_tokens       = 8
draft_gpu_layers       = 28
draft_device           = "CUDA1"
draft_cache_type_k     = "q8_0"
draft_cache_type_v     = "q8_0"

[models.request_defaults]
temperature      = 0.7
top_p            = 0.9
repeat_penalty   = 1.05
max_tokens       = 4096
reasoning_format = "hidden"
reasoning_budget = 512
system_prompt    = "You are a helpful coding assistant."
stop             = ["<|im_end|>"]

[models.advanced.server]
alias = "qwen3-8b"

# ---------------------------------------------------------------------------
# Example 2: CPU-only small model, minimal config
# ---------------------------------------------------------------------------

[[models]]
model = "bartowski/google_gemma-3-1b-it-GGUF/google_gemma-3-1b-it-Q4_K_M.gguf"

[models.hardware]
gpu_layers    = 0
mmap          = true

[models.model_fit]
ctx_size = 4096
batch    = 128
ubatch   = 64

[models.throughput]
threads        = 4
threads_batch  = 4
tuning_profile = "saver"

[models.request_defaults]
temperature = 0.9
max_tokens  = 512

[models.advanced.server]
alias = "gemma-tiny"

# ---------------------------------------------------------------------------
# Example 3: MoE model with CPU expert offload
# ---------------------------------------------------------------------------

[[models]]
model = "unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M.gguf"

[models.hardware]
gpu_layers     = 32
n_cpu_moe      = 4             # routed experts of blocks 0-3 in host memory
fit_target_mib = 20480

[models.model_fit]
ctx_size        = 8192
cache_type_k    = "q8_0"
cache_type_v    = "q8_0"
kv_offload      = true

[models.throughput]
parallel = 2
threads  = 8

[models.advanced.server]
alias = "qwen3-30b-a3b"

# ---------------------------------------------------------------------------
# Example 4: Vision model from Hugging Face
# ---------------------------------------------------------------------------

[[models]]
model = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"

[models.hardware]
hf_repo    = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF"
hf_file    = "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
gpu_layers = 99

[models.multimodal]
mmproj           = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF/mmproj-F16.gguf"
mmproj_offload   = true
image_min_tokens = 16
image_max_tokens = 16384

[models.model_fit]
ctx_size = 8192

[models.advanced.server]
alias = "qwen-vl"

# ---------------------------------------------------------------------------
# Plugin declarations
# ---------------------------------------------------------------------------

[[plugin]]
name    = "blackboard"
enabled = true
command = "mesh-llm-plugin-blackboard"

# [[plugin]]
# name    = "openai-endpoint"
# [plugin.settings]
# url     = "http://localhost:8000/api/v1"
#
# [plugin.startup]
# connect_timeout_secs = 75
# init_timeout_secs = 90
# optional = true
# lazy_start = true
```

Use the default config:

```bash
mesh-llm serve
```

If no startup models are configured, `mesh-llm serve` remains alive as a
healthy zero-model daemon. It reports `ready_idle` while no local, plugin, or
remote route is available, and can load a model later without restarting.

Or an explicit path:

```bash
mesh-llm serve --config /path/to/config.toml
```

Config precedence:

- Request values override per-model config, which override `[defaults.*]`, which
  override family or topology policy, which finally override built-in runtime
  defaults.
- Request defaults only fill missing or null request fields at the OpenAI
  frontend boundary. Explicit request values win, and those defaults never
  become `StageConfig`, runtime load structs, protobuf payloads, or lower-layer
  runtime settings.
- Explicit `--model` or `--gguf` ignores configured `[[models]]` for model
  selection and tuning. An exact, unique `--model` ref may still inherit its
  configured pinned GPU selector. Unmatched `--model` refs and `--gguf` paths
  carry no configured model identity but may inherit only
  `defaults.hardware.device`.
- Explicit `--ctx-size` overrides configured `ctx_size` for the selected startup
  models.
- Explicit `--device` overrides the inherited device selector. Stable GPU IDs
  and backend names such as `CUDA0` resolve before native startup, including
  under automatic assignment. `--device CPU` selects CPU without requiring a
  GPU inventory, while `--device auto` keeps the inherited selector. The flag
  also places the layers this node runs in a split that another node
  coordinates, and a node with several GPUs then offers no more memory than the
  one it names has. A GPU pinned in the config doesn't apply to those layers.
- Explicit `--mesh-guardrails <disabled|metrics|enforce>` seeds the
  server-side mesh guardrail mode for hosted Skippy startup models and later
  runtime-loaded models.
- `mmproj` is optional and only used when that startup model needs a projector
  sidecar.
- `skippy.*` staged-serving controls stay staged-only. Prefill controls,
  speculative draft controls, and manual stage layer ranges apply only when
  the model is started in staged mode. Activation frames always use raw f32.
- `safety_margin_gb` resolves to `hardware.fit_target_mib` by subtracting the
  reserved MiB from detected allocatable memory, and the derived target is not
  written back into TOML.
- Changing this file affects future starts or reloads, not active sessions.
- Plugin entries stay in the same file. An entry without a `command` names an
  installed plugin. If that plugin is not installed (after `plugins delete`,
  for example), the node starts without it and prints a warning that says how to
  install it or to remove the entry. `mesh-llm config validate` still refuses
  its `[plugin.settings]`, which nothing can check, and so does every save from
  the console, whatever it changes, until the plugin is installed again or its
  settings are removed. Two leftovers still stop the node: a model whose
  `provider` is that plugin, which `plugins delete` names, and an
  `approve_operations` name that only that plugin declared. An entry that
  grants access to requests still stops the node, as before, unless it is
  optional.
- `[plugin.startup]` controls how long mesh-llm waits for an external plugin to
  connect and initialize. `optional = true` lets the node start when the plugin
  cannot, also for an entry with a `command`, and drops the warning about a
  plugin that is not installed, unless its settings keep the console from
  saving. `lazy_start = true` defers process launch until direct plugin use.
  This is useful for very slow legacy hosts or emulator-assisted startup paths.

## Choosing a serving strategy

`--strategy` names what the deployment is optimising for, and composes the
settings that intent needs. It exists because the performance work for splits
shipped as a dozen separate flags, and reaching a measured operating point meant
knowing which ones to set together.

```bash
mesh-llm serve --model meshllm/gemma-4-E4B-it-Q4_K_M-layers --split --strategy throughput
```

| Strategy | For | Composes |
| --- | --- | --- |
| `balanced` | default for a single request | one-time latency placement on splits, leaving batching and speculation alone |
| `interactive` | single-stream and agentic coding | `ngram-suffix` speculation, a run-ahead admission budget, final-stage batching off, layers packed onto the fastest node |
| `throughput` | fleet tokens per second | final-stage decode batching, decode-wave grouping, speculation off, and closed-loop rebalancing when the model is split |

**It only fills in values nobody has stated.** An explicit `[defaults.*]` or
`[models.*]` value survives, and an explicit flag such as
`--speculative-strategy` or `--parallel` overrides whatever the strategy chose.
Startup logs show which settings the strategy applied and which settings
the operator supplied.

Everything a strategy sets lands in `[defaults]`, never on an individual model,
so a `[models.*]` block still wins. The log names the full path it wrote —
`defaults.speculative.strategy`, not `speculative.strategy` — because a model
that overrides the same key keeps its own value while the global default is
still written for the models that do not.

When a split is needed, the default and `balanced` optimise one request.
Each token runs through the stages in sequence, so they minimise the sum
of predicted stage times plus the network cost. This applies to explicit
splits and to models that exceed local capacity. It does not force a split
or enable live rebalancing. `interactive` uses the same placement.

`throughput` estimates how quickly the pipeline can produce tokens across
the available lanes. Both the slowest stage and total work per lane limit
that rate. Mesh also charges for network hops, so adding another worker
must save enough compute time to pay for the extra transfer. Throughput
enables live rebalancing whenever the model is split, including models too
large for one node. An explicit `--auto-balance` takes precedence.

Mesh first tries the coordinator and workers with valid decode rates.
When network timings are unknown, it prefers the fewest feasible stages
at the selected context and lane count before comparing compute times.
A locally pinned GPU contributes only its own rate. An explicit
`--device` also applies to incoming worker stages. A CPU pin or a pin to
one of several GPUs skips the all-device benchmark, so those workers use
capacity-based placement. Mesh refreshes expired or mismatched hardware
measurements at startup and checks their age again when advertising or
planning a split. Measurements expire after 30 days. A heartbeat cannot
extend that window.

Only the CUDA, ROCm and Metal runtimes ship `skippy-gpu-benchmark`.
Vulkan and CPU nodes have no measured speed out of the box. If a split
needs a node without a usable speed, Mesh falls back to capacity and
network costs. An unrated spare does not invalidate a feasible measured split.

For a host that spreads layers over several GPUs, each token visits those
layers in sequence. Mesh uses the slowest measured device rate when the
layer shares are unknown. It checks whole layers against the individual
card budgets and checks CPU-resident blocks against available host RAM.
A CPU-only stage needs a reported RAM or RAM offload budget. If a worker
hides both, Mesh skips that worker for CPU-only placement.
Other processes can change the free memory before the backend loads a
stage. The backend makes the final allocation decision.

Remote estimates require recent direct contact and the original measurement
time in the advertised GPU inventory. Older peers can still participate
without this optional timestamp. Missing, expired, future-dated or invalid
measurements leave that worker unrated. Mesh keeps the full pool available
for capacity and network placement if the coordinator lacks a rate, the
measured workers cannot fit the workload, or another plan can meet a missed
network target at the same workload. A late benchmark does not interrupt
an active request.

For a split loaded directly from GGUF, use the same Skippy native ABI on
every node. The ABI version is part of the planning manifest's package ID.
A worker rejects a different ID even when the GGUF files are identical.

Check the topology log for `placement_objective`, `closed_loop`,
`auto_balance_applied` and `placement_fallback`. When the reason is
`missing_or_stale_candidate_speed`, match the short node IDs in
`missing_speed_nodes` to `stages`. Only selected nodes without a usable
measurement appear in this list. An initial cut override
suppresses predicted times for the replaced cut. A topology lock follows
its own validation path (`validated locked split runtime topology`). Every
automatic placement must still fit weights, context, lanes, recurrent state
and runtime headroom within the device and configured memory limits.
`--max-vram` limits the planning budget. It does not enforce a physical
high-water mark on GPU allocations.

During a live change the coordinator keeps its current stage until the
replacement is ready. If the two stages would exceed its memory budget,
Mesh keeps the healthy split. After a worker loss it falls back to a local
load if the model fits, or withdraws the split. A manual unload takes
priority over an in-progress swap.

If a planned replacement fails after draining requests, Mesh checks the
previous run and coordinator term on every worker. A missing or replaced
stage triggers withdrawal and a fresh election before serving resumes.

`throughput` and `interactive` are opposed on purpose. A batched final stage
produces no native multi-token-prediction drafts, so last-stage batching and
speculation cannot both be active — that is enforced in the engine, not a
preference. `throughput` takes the batching; `interactive` takes the drafts.

Two honest limits. `throughput` buys fleet throughput and spends per-request
latency: on the two-node lab it reached 0.84x the unsplit pair's aggregate while
a request took about 25% longer. And `interactive` picks the N-gram proposers
because they suit input-grounded output; on freeform prose they can be a net
loss, so measure the real workload rather than assuming an uplift. They only run
on a split: a node that holds the whole model generates without them.

## Speculative decode configuration

Configure speculative decoding under `[defaults.speculative]` for all staged
models, or under `[models.speculative]` to override one configured model. CLI
flags have the highest precedence, followed by the selected model, then
`[defaults.speculative]`; package strategies supply the remaining declared
defaults. The resolved plan is validated once before Skippy starts.

Set `strategy = "auto"` to use a package recommendation, `"disabled"` for
the no-speculation baseline, or `"mtp"` for native MTP. A package may also
publish stable names such as `mtp-cache`; that name is valid only for the
package that declares it. Direct GGUF serving can use `ngram-suffix`, or
`ngram-cache` when it supplies valid N-gram bounds.

```toml
[[models]]
model = "meshllm/GLM-4.7-Flash-MTP-GGUF:Q4_K_M"

[models.speculative]
strategy = "mtp"
ngram_min = 2
ngram_max = 4
ngram_max_proposal_tokens = 6
extension_max_tokens = 6
verify_window_min_tokens = 1
verify_window_max_tokens = 6
verify_window_pipeline_depth = 2
```

`ngram_min` and `ngram_max` determine the history match length.
`ngram_max_proposal_tokens` is separately the maximum continuation length.
The request-local cache is limited to `ngram_max <= 4`. N-gram settings may run
standalone or, with native MTP, form one composite proposal. All combinations
are verified together by the target, so tuning these values changes speculative
work, not output correctness.

The `suffix` proposer is a pure-Rust longest-suffix matcher
("prompt-lookup decoding"). Unlike `cache` it is not bound by
llama.cpp's 4-token match window, so it can match long verbatim repeats in the
context (up to `ngram_max <= 64`) and copy long, high-confidence drafts. It is
designed for input-grounded, repetitive workloads — re-emitting a file with a
small edit, echoed tool output, repeated identifiers — and stays silent when no
sufficiently long match exists. Benchmark the target workload before assuming
an uplift or neutrality on freeform prose. `ngram_min` is the minimum verbatim
match length before it drafts; draft length scales with match length up to
`ngram_max_proposal_tokens`.

```toml
[models.speculative]
strategy = "mtp"
ngram_proposer = "suffix"
ngram_min = 5
ngram_max = 32
ngram_max_proposal_tokens = 48
extension_max_tokens = 48
verify_window_min_tokens = 1
verify_window_max_tokens = 32
verify_window_pipeline_depth = 2
```

Suffix can also run without MTP by setting `strategy = "ngram-suffix"` and
omitting the extension controls. Without N-gram settings, it uses `ngram_min`,
`ngram_max`, and `ngram_max_proposal_tokens` as above. Layer packages may
declare `ngram-suffix` as a request-local proposer and standalone strategy. See
[Suffix N-gram Proposer](https://github.com/Mesh-LLM/skippy/blob/main/docs/SUFFIX_NGRAM_PROPOSER.md) for the lookup
contract, telemetry, and benchmark requirements.

### DFlash block drafts

A DFlash or DFlash2 draft is a small model trained for one target. It reads
hidden states from several target layers and drafts a whole block in one pass.

Known targets use their DFlash draft by default under `strategy = "auto"`, with
nothing to configure. The target is recognised from its GGUF metadata, so every
quant matches, and the draft is pinned to a Hugging Face revision and SHA-256:

| Target | Draft | Backends |
|---|---|---|
| Qwen3.5-9B | `AtomicChat/Qwen3.5-9B-DFlash-GGUF` | all |
| Qwen3.6-27B | `AtomicChat/Qwen3.6-27B-DFlash-GGUF` | all |
| Qwen3.8-27B | `z-lab/Qwen3.8-27B-DFlash2-GGUF` | all |
| Qwen3.6-35B-A3B | `aminya/Qwen3.6-35B-A3B-DFlash2-GGUF` | CUDA and others |
| Qwen3.6-35B-A3B | `Alittlehammmer/Qwen3.6-35B-A3B-DFlash-GGUF-llama.cpp` | Metal |
| Qwen3-Coder-Next | `AtomicChat/Qwen3-Coder-Next-DFlash-GGUF` | Metal only |
| Nemotron-3.5-Bolt-E4B | `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` | all |
| Nemotron-3.5-Lightning-30B-A3B | `magnitudedev/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark-GGUF` (DSpark) | CUDA and others |
| Laguna-S-2.1 | `poolside/Laguna-S-2.1-GGUF` (`laguna-s-2.1-DFlash-BF16.gguf`) | CUDA and others |
| DeepSeek-V4-Flash-0731 | `unsloth/DeepSeek-V4-Flash-0731-GGUF` (DSpark, `dspark-…-Q8_0.gguf`) | CUDA and others |

Nemotron-3.5-Bolt-E4B has Gemma-4-E4B-It's shape and Nemotron-3.5-Lightning-30B-A3B
has Nemotron-3-Nano-30B-A3B's; both are told apart by their GGUF names. Lightning's
draft is a DSpark draft: a DFlash draft with a Markov head that conditions each
drafted token on the one before it. It replaces Lightning's native MTP head on
CUDA; on Metal, which has no NVFP4 kernels for the draft, native MTP stays the
default.

DeepSeek-V4-Flash-0731 ships its DSpark draft in the checkpoint; it is told apart
from DeepSeek-V4-Flash, which has the same shape, by name. Its GGUFs carry no MTP
head, so the draft replaces plain decoding.

A load uses the draft once it is in the Hugging Face cache. A missing draft
downloads in the background and the load does not wait for it: it serves with
the native MTP the draft would have replaced, or without speculation. A later
load attaches the draft once it passes its size, digest and pairing checks and
fits the memory plan. A cached draft that fails its size or digest check is
removed so the next load downloads it again. A cataloged draft
also replaces native MTP that is on only because the GGUF carries NextN layers.
An explicit draft, strategy, N-gram setting, MTP tuning or package strategy
keeps its own choice. `spec_default = false` turns automatic speculation off,
including the cataloged draft, unless a `strategy` is also set: any configured
strategy, `"auto"` included, counts as explicit and re-enables the automatic
defaults.

To use a draft that is not in the catalog, set `strategy = "dflash"` and point
`draft_model_path` at a local GGUF whose architecture is `dflash` (`draft_model`
takes a Hugging Face ref instead of a path):

```toml
[[models]]
model = "Qwen/Qwen3-4B-GGUF:Q4_K_M"

[models.speculative]
strategy = "dflash"
draft_model_path = "/models/Qwen3-4B-DFlash.Q8_0.gguf"
```

`draft_max_tokens` caps the block. Without it the cap is 6 on Metal and 15
elsewhere, held to the draft's trained block. On Metal a draft you configure
that was trained on a block of 2 to 8 tokens, with the anchor at block
position 0, drafts its whole block: cap block - 1. A DSpark draft that drafts
from the anchor keeps the cap of 6. Block length adapts to the
measured verify cost and acceptance of each request, up to the cap;
`SKIPPY_DFLASH_ADAPTIVE=0` is an off switch that pins blocks at the cap.

A split serves DFlash too. Each stage forwards the target features the draft
reads, the final stage holds the draft (a default draft is fetched into that
node's own cache), and each block is verified in one pass through every
stage. To use an explicit draft on a remote final stage, point `draft_model`
at a file under a commit-pinned Hugging Face cache snapshot on the planner.
The final stage resolves the same revision and verifies the file size and
SHA-256 in its own cache. A draft outside a pinned snapshot can be used when
the planner also runs the final stage. The split plan charges the final stage
for the draft, its context and the target tensors it borrows. Until the final
stage has its copy of a default draft, the split serves the native MTP the
draft replaces, if the model has it. Split blocks are capped at four draft
tokens unless `draft_max_tokens` is set, because every drafted token is a
verify row on every stage.

Three split optimisations are on by default, and each has an
environment-variable off switch for diagnosis. The final stage answers a
verified window before it drafts the next block, so stage 0 commits and streams
the window while the draft runs (`SKIPPY_DFLASH_EARLY_VERDICT=0` turns this
off). Feature rows travel as Q8 blocks, about half the bytes of BF16; the draft
only proposes, so this can change acceptance but never output
(`SKIPPY_DFLASH_FEATURE_ENCODING=bf16` sends BF16 rows). When every stage's
prefix cache holds a repeated conversation prefix, each stage restores it and
the prefix is not re-forwarded; on any miss, or with the cache off, the prompt
is forwarded as usual (`SKIPPY_PREFIX_CACHE=off` turns the prefix cache off
entirely).

DFlash drafts tokens for greedy and sampled requests; requests that ask for
logprobs decode normally. DSpark drafts (DFlash with a Markov head) run the same
way. LiliCorr drafts are refused unless `SKIPPY_DFLASH_LILICORR_HEADLESS=1`,
which runs one as plain DFlash without its correlation head. Windows runtimes
are not supported.

### Run-ahead admission

`verify_window_pipeline_depth` admits a fixed number of verify windows. Setting
`verify_window_runahead_tokens` instead admits by speculative-token budget: the
scheduler keeps dispatching while in-flight speculative tokens stay under the
budget, bounded by the native checkpoint-retention limit of 64 windows. `0` keeps
fixed-depth admission.

```toml
[models.speculative]
strategy = "ngram-suffix"
ngram_proposer = "suffix"
ngram_min = 5
ngram_max = 32
ngram_max_proposal_tokens = 48
verify_window_max_tokens = 32
verify_window_runahead_tokens = 96
```

Run-ahead also enables stale-tail cancellation: on divergence the driver sends a
discard range so buffered stale windows are answered without executing. Fixed
depth pays that recovery cost instead, which is why a deeper fixed depth can
measure *slower* than a shallower one.

Command line: `--speculative-verify-window-runahead-tokens 96`.

### Falling back to a draft model on an N-gram miss

A proposer miss otherwise costs a full round trip per token, which dominates
freeform text on high-latency links. `ngram_fallback = "draft"` proposes from the
configured draft model when the N-gram proposer has no candidates.

```toml
[models.speculative]
strategy = "ngram-suffix"
ngram_proposer = "suffix"
ngram_min = 5
ngram_max = 32
draft_model = "org/draft-GGUF:Q4_K_M"
ngram_fallback = "draft"
verify_window_pipeline_depth = 2
```

It requires an N-gram proposer, a configured draft model, and pipeline depth
greater than one — the serial draft loop is authoritative at depth 1. Each of
those is rejected at validation rather than starting cleanly with a fallback that
never fires. `none` is the default.

Command line: `--speculative-ngram-fallback draft`.

Both settings are workload-sensitive. The N-gram proposers pay off on
input-grounded output and can be a net loss on freeform prose, so measure the
target workload rather than assuming an uplift.

For package-authoring rules, see
[Layer Package Repositories](https://github.com/Mesh-LLM/skippy/blob/main/docs/LAYER_PACKAGE_REPOS.md).
For the wire shape of the `generation.speculative_decoding` manifest field, see
[Skippy Model Package v2 Schema](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/SKIPPY_PACKAGE_V2_SCHEMA.md#generation).
For strategy diagrams, CLI overrides, and the VerifyWindow telemetry used to
evaluate a configuration, see
[Pipelined VerifyWindow Decode](https://github.com/Mesh-LLM/skippy/blob/main/docs/PIPELINED_VERIFY_WINDOW.md).

## Lemonade integration

Use the `openai-endpoint` plugin to route requests to a local [Lemonade Server](https://lemonade-server.ai) through the same `http://localhost:9337/v1` API that mesh-llm exposes.

Start Lemonade first, either with the Lemonade Desktop app or with the CLI:

```bash
lemonade-server serve
curl -s http://localhost:8000/api/v1/models | jq '.data[].id'
```

Install the plugin:

```bash
mesh-llm plugins install openai-endpoint
```

You can also install directly from GitHub:

```bash
mesh-llm plugins install Mesh-LLM/openai-endpoint-plugin
```

Then enable the plugin in `~/.mesh-llm/config.toml`:

```toml
[runtime]
mode = "on_demand"

[[plugin]]
name = "openai-endpoint"

[plugin.settings]
url = "http://localhost:8000/api/v1"
```

Plugins that declare a host-projected web UI may independently disable that
console projection while leaving the plugin process and endpoint behavior
enabled:

```toml
[[plugin]]
name = "example-plugin"
enabled = true
web_ui_enabled = false
```

`web_ui_enabled` is meaningful only for a plugin that declares a web UI. It
does not install, start, stop, or disable the plugin process.

Install a package that includes the adapter's configuration schema. For an
existing configuration, move the top-level `url` into `[plugin.settings]`.

Start mesh-llm normally:

```bash
mesh-llm serve
```

No `[[models]]` entry or placeholder local model is required. With an installed,
enabled inference adapter and no local model startup request, this flow can start
without an available native runtime. Mesh prints a startup warning, advertises no
native model capacity, and rejects local-model and split-stage loads until a
compatible runtime is installed and Mesh restarts. Explicit local model arguments
and configured `[[models]]` entries retain the native runtime requirement.

Use an adapter release that declares `[plugin.settings].url` and supports the
host's plugin protocol. The enabled adapter must register an inference endpoint
during initialization to serve without a native runtime.

After startup, mesh-llm should include Lemonade-hosted models in its own model list:

```bash
curl -s http://localhost:9337/v1/models | jq '.data[].id'
```

Requests sent to mesh-llm with a Lemonade model ID are forwarded to Lemonade:

```bash
curl http://localhost:9337/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-0.6B-GGUF",
    "messages": [
      {"role": "user", "content": "hello"}
    ]
  }'
```

Notes:

- mesh-llm does not start or supervise Lemonade; run it separately with the Desktop app or CLI.
- On Windows, that makes Lemonade another program on the GPU: read
  [Host activity policy](#host-activity-policy) before enabling `runtime.activity`.
- Use the exact model ID returned by Lemonade's `/api/v1/models`.
- The plugin reads the URL from its validated settings at initialization.
- Plugin-process health and Lemonade endpoint health are separate; verify both
  before reinstalling the plugin.

Useful model commands:

```bash
mesh-llm models recommended
mesh-llm models installed
mesh-llm models search qwen 8b
mesh-llm models search --catalog qwen
mesh-llm models show Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
mesh-llm models download Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
mesh-llm models package unsloth/Qwen3-8B-GGUF:Q4_K_M --dry-run
mesh-llm models updates --check
mesh-llm models updates --all
mesh-llm models updates Qwen/Qwen3-8B-GGUF
mesh-llm models cleanup
mesh-llm models prune
```

## Node identity and multiple nodes per machine

By default, the node key lives at `~/.mesh-llm/key`, independent of
`MESH_LLM_DATA_DIR`, and defines the node's mesh identity. Set
`MESH_LLM_NODE_KEY_PATH` to select a different active key file. Running two
node processes that load the same key makes both present the same node id: the
mesh silently collapses to one node and no peer ever appears. If you run a
second `mesh-llm serve` on the same machine, give it its own identity first:

- `MESH_LLM_NODE_KEY_PATH=/path/to/second.key` — stable dedicated identity for
  the second node (recommended; the key file is created on first start). Its
  state, ownership certificate included, is kept apart from the default node's
  under `~/.mesh-llm/identities/`. Set the same variable for `mesh-llm auth`
  commands about that node.
- `MESH_LLM_EPHEMERAL_KEY=1` — throwaway in-memory identity for the process's
  lifetime; the node gets a fresh id on every restart, which discards owner
  attestation and node certificates.

A client (`mesh-llm client`) starts with an ephemeral key by default. Set
`MESH_LLM_NODE_KEY_PATH` to give it a stable identity instead, for example a
client that buys inference through a payment plugin: the seller binds each
open paid request to the buyer's node id, so a restart with a new id strands
it. `MESH_LLM_EPHEMERAL_KEY` still wins over the key path. Give the client its
own path, not the one a `serve` on the same machine uses, or both processes
present the same node id. Moving that client between a public mesh (`--auto`,
`--publish`, `--discover`) and a private one still rotates the key, in either
direction, to keep the two identities apart: settle open paid requests before
switching, because the new id cannot claim them.

`mesh-llm serve --join` now rejects an invite token that names the joiner's
own node id with an explicit error, instead of failing silently.

## Model storage

- Hugging Face repo snapshots are the canonical managed model store.
- Managed model scans use Hugging Face repo snapshots.
- Arbitrary local GGUF files still work through `mesh-llm serve --gguf`.
- Skippy materialized stage GGUFs are derived cache and can be preview-pruned
  with `mesh-llm models prune`.

Model downloads validate the Hugging Face Hub cache and Xet working cache
before worker threads start. If either location is read-only, mesh-llm warns
with the original operating-system error and uses a writable application-data
directory instead. `MESH_LLM_DATA_DIR` chooses that fallback root;
`HF_HUB_CACHE` and `HF_XET_CACHE` configure the two caches directly.

## Inspect local GPUs

```bash
mesh-llm gpus
mesh-llm gpus --json
mesh-llm gpus detect --json
```

This prints the local GPU inventory with stable IDs, backend device names, VRAM, unified-memory status, and cached bandwidth when a benchmark fingerprint is already present. Add `--json` for machine-readable inventory output. On CUDA, ROCm or Metal, run `mesh-llm gpus detect --json` to refresh the cached fingerprint and print the benchmark summary. Vulkan and CPU runtimes do not ship the benchmark tool.

## Local runtime control

Local hot load and unload target the running daemon on this machine.
To share a model with another node, start the host with
[`serve --model`](MESHES.md#create-an-unpublished-mesh-and-join-by-token).
A local load alone doesn't establish that peers can route to the model.

```bash
mesh-llm load Llama-3.2-1B-Instruct-Q4_K_M
mesh-llm unload Llama-3.2-1B-Instruct-Q4_K_M
mesh-llm status
mesh-llm runtime guardrails --mode enforce --port 3131
```

Management API endpoints:

```bash
# POST and DELETE here need the token that the node writes when it starts.
mesh_curl() {
  printf 'Authorization: Bearer %s' \
    "$(cat "${MESH_LLM_OWNER_CONTROL_TOKEN_FILE:-$HOME/.mesh-llm/owner-control-token-v2}")" |
    curl -sS --noproxy localhost -H @- "$@"
}

curl localhost:3131/api/runtime
curl localhost:3131/api/runtime/processes
mesh_curl -X POST localhost:3131/api/runtime/models \
  -H 'Content-Type: application/json' \
  -d '{"model":"Llama-3.2-1B-Instruct-Q4_K_M"}'
mesh_curl -X DELETE localhost:3131/api/runtime/models/Llama-3.2-1B-Instruct-Q4_K_M
mesh_curl -X POST localhost:3131/api/runtime/mesh-guardrails \
  -H 'Content-Type: application/json' \
  -d '{"mode":"enforce"}'
curl -s localhost:3131/api/status | jq '.runtime.openai_guardrails'
```

The guardrail mode update is also node-local. It changes the shared
server-side `GuardrailPolicy.mode` without restarting the process, so existing
hosted Skippy backends and future local runtime loads observe the new mode.
Single-owner remote load, ensure, unload, and drain are available through the
explicitly targeted owner-control commands below. Autonomous mesh-wide
placement and rebalancing remain future work; owner-control is not a public
mesh-wide load/unload mechanism.

## Owner-control plane

Owner-control is the private operator lane for commands directed at exactly one
owner-attested node. It does **not** replace the public mesh plane used for
join, gossip, routing, or inference. Config and inventory mutation are
exclusive to `mesh-llm-control/2`; the old mesh-plane config stream IDs are
reserved but no longer carry protobuf request/response handling.

`scan-refresh` is the first public owned-node command. It asks the explicitly
targeted remote node to rescan its managed model inventory, republishes the
model names from that exact scan, and returns the refreshed inventory to the
requester. The compatible protobuf operation remains named
`refresh_inventory` on the wire.

### Bootstrap contract

- New control clients need an explicit owner-control endpoint token. The token
  identifies and cryptographically pins one target; it is not inferred from a
  peer ID, public gossip, Nostr, routing state, or `/api/status`.
- Read a target node's local bootstrap policy from
  `GET /api/runtime/control-bootstrap` or
  `mesh-llm runtime bootstrap --json` on that node, then transfer the endpoint
  token to the controlling node out of band.
- The controlling node must have a valid owner key for the same owner. The
  target verifies requester ownership against the actual QUIC connection
  identity before dispatching a command.
- If no explicit endpoint is supplied, the current client contract returns `ControlEndpointRequired`.
- If an explicit endpoint is configured and fails, the client stays on owner-control and reports a structured failure. It does **not** silently fall back to mesh-plane config streams.

### Transport and fallback matrix

| Caller / target | Result |
|---|---|
| New client + explicit endpoint | Use `mesh-llm-control/2` only; no silent legacy downgrade |
| New client + no endpoint | `ControlEndpointRequired` |
| New client ↔ old node with no endpoint | `ControlEndpointRequired` by default |
| New client ↔ old owner-control node | Owner-control ALPN negotiation fails; update the target before sending control requests |
| Old owner-control client ↔ new node | Owner-control ALPN negotiation fails; update the client before sending control requests |
| Old client + new node | Legacy mesh-plane config stream IDs are reserved but rejected as unsupported/unknown |
| Old node ↔ new node public mesh join/routing | Public mesh ALPN negotiation, gossip, and routing remain compatible; owner-control is not required for join/routing |
| Old client + old node | Unchanged old-node behavior outside this release |

### Operator commands

Local owner-control requests also require a separate bearer credential for the
management API. On first startup after this change the host creates a new
owner-only `owner-control-token-v2` file beside its owner keystore. The old
`owner-control-token` is left in place but is no longer accepted: the previous
loopback token endpoint could expose it to other local accounts. Upgrade the
local CLI and console together with the host; older clients that fetch a token
from that endpoint will no longer work.

The local CLI reads the new file automatically. When the host uses a custom
owner keystore path, set `MESH_LLM_OWNER_CONTROL_TOKEN_FILE` to the token file
beside that keystore. The console asks for the token explicitly and retains it
only in the browser tab's memory. Read and transfer the token only through a
channel accessible to the host owner. The default location is
`~/.mesh-llm/owner-control-token-v2`.

Plugin command approvals now include the exact argument list. Updated hosts
reject older approval declarations that omit it; update the controlling client
before applying plugin command changes.

Inspect the local bootstrap policy:

```bash
mesh-llm runtime bootstrap --port 3131 --json
curl -s localhost:3131/api/runtime/control-bootstrap | jq .
```

Run owner-control requests through the local management API using an explicit endpoint token:

```bash
mesh-llm runtime get-config --port 3131 --endpoint '<control-endpoint>' --json
mesh-llm runtime scan-refresh --port 3131 --endpoint '<control-endpoint>'
mesh-llm runtime scan-refresh --port 3131 --endpoint '<control-endpoint>' --json
mesh-llm runtime apply-config \
  --port 3131 \
  --endpoint '<control-endpoint>' \
  --expected-revision 7 \
  --config /absolute/path/to/config.toml \
  --json
```

Owner lifecycle commands create session-only intents on the target node. They
never mutate durable config or TOML — use `apply-config` for persistent changes.

```bash
mesh-llm runtime load-model --port 3131 --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M
mesh-llm runtime unload-model --port 3131 --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M
mesh-llm runtime ensure-model --port 3131 --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M
mesh-llm runtime drain-model --port 3131 --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M
```

- `load-model`: one-shot present intent. Returns accepted lifecycle state.
- `ensure-model`: maintained present intent with bounded retry. Survives
  transient load failures for the session.
- `unload-model`: absent intent. The model is unloaded.
- `drain-model`: draining-then-absent intent. Already-admitted work finishes;
  new work is rejected. Unloads at zero in-flight or force-cancels at the
  configured drain deadline.

Legacy hosts that do not implement these commands return typed
`ControlUnsupported`, not a silent fallback to the public mesh.

Equivalent REST calls:

```bash
# POST and DELETE here need the token that the node writes when it starts.
mesh_curl() {
  printf 'Authorization: Bearer %s' \
    "$(cat "${MESH_LLM_OWNER_CONTROL_TOKEN_FILE:-$HOME/.mesh-llm/owner-control-token-v2}")" |
    curl -sS --noproxy localhost -H @- "$@"
}

mesh_curl -X POST localhost:3131/api/runtime/control/get-config \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>"}' | jq .

mesh_curl -X POST localhost:3131/api/runtime/control/scan-refresh \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>"}' | jq .

# Compatibility alias: retains the legacy snapshot-only response shape.
mesh_curl -X POST localhost:3131/api/runtime/control/refresh-inventory \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>"}' | jq .

mesh_curl -X POST localhost:3131/api/runtime/control/apply-config \
  -H 'Content-Type: application/json' \
  -d '{
    "endpoint":"<control-endpoint>",
    "expected_revision":7,
    "config":{"version":1}
  }' | jq .

mesh_curl -X POST localhost:3131/api/runtime/control/load-model \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>","model":"Qwen3-8B-Q4_K_M"}' | jq .

mesh_curl -X POST localhost:3131/api/runtime/control/unload-model \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>","model":"Qwen3-8B-Q4_K_M"}' | jq .

mesh_curl -X POST localhost:3131/api/runtime/control/ensure-model \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>","model":"Qwen3-8B-Q4_K_M"}' | jq .

mesh_curl -X POST localhost:3131/api/runtime/control/drain-model \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>","model":"Qwen3-8B-Q4_K_M"}' | jq .
```

The local REST facade is loopback-only. The public CLI spelling is
`runtime scan-refresh`; the old `runtime refresh-inventory` spelling remains a
hidden compatibility alias and continues to return the legacy config snapshot.
Neither facade discovers a target implicitly: both require `--endpoint` (or
the REST `endpoint` field).

### Scan-refresh result

The JSON response contains `target_node_id`, `disposition`, and `inventory`.
Inventory entries are sorted by `canonical_model_ref` and contain an optional
`display_name`, `total_size_bytes`, and optional compact model metadata. The
metadata includes the canonical model key plus GGUF-derived architecture,
quantization, tokenizer, dimensions, RoPE, special-token, and MoE fields when
known. `--json` prints this response unchanged; human output summarizes the
disposition, target, model count, total bytes, and sorted model references.

`disposition` is `executed` when this request performed the scan and
`coalesced` when it joined an already-running scan. Joined callers receive the
same successful inventory payload. A new client talking to an older
owner-control server may receive only the legacy wire snapshot; the command
still succeeds, but the REST fields `disposition` and `inventory` are `null`
and human output labels the result `compatibility-limited`. This does not mean
released nodes support the richer response fields.

Scan failures are returned to all joined callers and preserve the last good
inventory and model advertisements. Rich inventory results stay on the private
owner-control response path: they are not copied wholesale into peer state,
public gossip, runtime status, or `/api/status`. Endpoint tokens and raw command
results must not be logged or advertised. The node continues to publish only
its existing availability projection from a successful scan.

### Owner-control limits

- Inbound and outbound protobuf frames are limited to 8 MiB. An oversized
  generated response becomes `ControlUnavailable` before any oversized body is
  written.
- Client connect, stream-open, handshake, and request-write waits are bounded
  at 8 seconds, 2 seconds, 2 seconds, and 2 seconds respectively.
- Get/apply unary responses have a 5-second bound; inventory scans have a
  30-second bound. Watch acceptance has a 5-second bound, after which an
  accepted watch remains streaming without a unary deadline.
- The server bounds handshake and request reads at 2 and 5 seconds and admits
  at most 32 concurrent owner-control stream workers per connection.
- Request IDs are non-zero. Authentication, requester binding, target binding,
  request validation, deadline selection, and response-size enforcement occur
  in the common dispatcher path.

### Failure modes

| Error | Meaning | Typical operator action |
|---|---|---|
| `ControlEndpointRequired` / `control_endpoint_required` | No explicit endpoint was supplied | Read `runtime bootstrap`, then retry with the advertised endpoint token |
| `ControlUnsupported` / `control_unsupported` | Target accepted the connection path but does not speak `mesh-llm-control/2` | Verify the endpoint token targets an owner-control listener |
| `ControlUnavailable` / `control_unavailable` | Endpoint token, listener, network path, or local owner key loading failed | Verify the endpoint token, listener status, and local owner keystore/passphrase |
| `Unauthorized` / `unauthorized` | Same-owner handshake failed | Check that both nodes use the same owner identity and that the local key can be unlocked |
| `RevisionConflict` / `revision_conflict` | Apply request used a stale `expected_revision` | Re-read config, merge, and retry with the current revision |
| `LegacyJsonUnsupported` / `legacy_json_unsupported` | A legacy mesh-plane frame hit `mesh-llm-control/2` | Fix the caller to use owner-control protobuf frames |

### Transition note

Treat owner-control as the only lane for operator config and inventory clients. Legacy mesh-plane config stream IDs remain reserved for compatibility bookkeeping, but current nodes do not handle config subscribe/push requests on `mesh-llm/1`.

### Mixed-version checks

Use the [owner-control checks](design/TESTING.md#13-mixed-version-owner-control-coexistence)
to verify routing between releases separately from authenticated control between
current nodes. Record each binary's version and whether the target supports
the requested operation. An unavailable owner identity leaves the control
check unverified.
