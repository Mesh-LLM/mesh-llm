# CLI User Guide

This is a practical user guide to the `mesh-llm` CLI.
It explains what to run for common tasks, then documents each command and switch.

Catalog id definition: a catalog id is the model id shown in `mesh-llm models recommended` (for example `Qwen3-0.6B-Q4_K_M`).

## Get help

```bash
mesh-llm --help
mesh-llm <command> --help
mesh-llm setup --help
mesh-llm uninstall --help
mesh-llm doctor --help
mesh-llm models --help
mesh-llm models <subcommand> --help
```

## Start here (common tasks)

If you want to:

1. Finish a fresh install:

```bash
mesh-llm setup
```

2. Start serving on this machine:

```bash
mesh-llm serve --model Qwen3-0.6B-Q4_K_M
```

3. Join the public mesh:

```bash
mesh-llm serve --auto
```

4. Find a model you can run:

```bash
mesh-llm models search gemma --gguf
```

5. Inspect a model before downloading:

```bash
mesh-llm models show unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL
```

6. Download a model:

```bash
mesh-llm models download unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL
```

7. Check what is already installed:

```bash
mesh-llm models installed
```

8. Remove the executable and setup-owned files:

```bash
mesh-llm uninstall --dry-run
mesh-llm uninstall --yes
```

## Runtime entrypoints (`serve` / `client`)

If you want to start serving, join a mesh, or run as an API-only client, start here.

Examples:

```bash
mesh-llm setup
mesh-llm serve
mesh-llm serve --model Qwen3-0.6B-Q4_K_M
mesh-llm client --auto
```

### `setup`

Use this to finish a fresh install after the executable is on your `PATH`.

`mesh-llm setup` downloads and configures the native runtime, can install and
enable the background service on macOS, Linux, and Windows, and only
shows the GitHub star prompt when it is interactive and eligible. The star
prompt defaults to Yes, and `--yes` or `--no-interactive` skip it without
starring anything. Default output is concise; use `--verbose` when you want
service paths, commands, log locations, and detailed setup status.

Usage:

```bash
mesh-llm setup
mesh-llm setup --service
mesh-llm setup --no-service --skip-runtime
mesh-llm setup --yes
mesh-llm setup --verbose
```

Switches:

- `--yes`: automatically answer yes to setup prompts. This accepts the service prompt, skips the GitHub star prompt, and installs the `recommended` plugin set unless `--skip-plugin-install` is passed.
- `--no-interactive`: run without prompting. When service is not requested, setup prints guidance to rerun with `--service`. Also installs the `recommended` plugin set unless `--skip-plugin-install` is passed.
- `--service`: install and enable the background service.
- `--no-service`: skip installing and enabling the background service.
- `--skip-runtime`: skip downloading or configuring the native runtime.
- `--plugin-set NAME`: install that catalog plugin set without prompting, instead of offering the `recommended` set.
- `--skip-plugin-install`: skip the optional plugin step. Without it, setup offers the catalog's `recommended` set (today `capsules` and `openai-endpoint`): an interactive terminal shows a check-list (space toggles, Enter installs, Esc keeps none) and installs the ones you keep, while `--yes`, `--no-interactive`, and a run with no terminal print the same list and install the whole set without a prompt when this plugin store has had no earlier offer or set install (each user has their own); later runs only retry failed installs and announce new plugins, so a plugin you removed stays removed (`mesh-llm plugins sets install recommended` puts it back). `--plugin-set` names a different set instead. Each member is installed from the release the catalog pins for it. The flag does not affect the background-service question.
- `--verbose`: print detailed service paths, commands, log locations, and setup status.

On Windows, the background service is a per-user scheduled task that starts at
logon without elevation; see [Installing on Windows](../docs-site/content/getting-started/installing-windows.mdx).

### `uninstall`

Use this to remove a Mesh executable install and setup-owned service/runtime files from a machine.

By default, uninstall stops tracked `mesh-llm` processes, disables and removes
the per-user service when present, removes setup-owned service helper files,
removes the native-runtime cache, removes the composed bundle files placed
beside the executable (`product-manifest.json`, `host-imports.json`, and
`native-runtimes/`) while leaving the install directory and unrelated files in
place, and removes the executable last. It preserves
`~/.mesh-llm` configuration and identity data unless you explicitly pass
`--purge-config`.

Usage:

```bash
mesh-llm uninstall --dry-run
mesh-llm uninstall --yes
mesh-llm uninstall --yes --keep-cache
mesh-llm uninstall --yes --purge-config
mesh-llm uninstall --verbose --dry-run
```

Switches:

- `--dry-run`: print the cleanup plan without changing the machine.
- `--yes`: run without a confirmation prompt.
- `--json`: print dry-run plans and outcomes as JSON.
- `--verbose`: print detailed cleanup steps and removed paths.
- `--keep-cache`: preserve downloaded native runtimes.
- `--keep-service-files`: preserve setup-owned service helper files.
- `--purge-config`: remove `~/.mesh-llm` configuration and identity data.
- `--keep-config`: explicitly preserve configuration and identity data.
- `--binary-path <PATH>`: remove a specific executable path.

If the setup service configuration directory contains unrelated files,
uninstall leaves that directory in place and reports a warning instead of
recursively deleting it. Default text output is concise; use `--verbose` when
you want the full cleanup plan or exact removed paths.

### `doctor`

Use this only when troubleshooting a failed install or runtime problem. It reports local status and runtime diagnostics, not logs.

Usage:

```bash
mesh-llm doctor
```

Switches:

- `--json`: machine-readable output.

### Common runtime options

Use `mesh-llm serve --gguf model.gguf --experimental-streaming` to try in-process chat on a single node. Eligible local OpenAI chat completions use the embedded backend. Responses, Messages, continuations, receipts, exchange plugins, local-model-only and shared serving use the existing HTTP path. The flag is incompatible with `--memberships-config`. The direct path waits for the first generation event before sending a success status, so a long prefill delays the headers.

- `--join <TOKEN>`: join a specific mesh using an invite token (repeatable).
- `--discover[=NAME]`: discover a mesh and join it. With a name, joins the mesh matching that name. Without a name, behaves like `--auto`. The name must be `=`-attached (`--discover=alice`), so the next token is never mistaken for it (`--discover status` runs `status`).
- `--mesh-discovery-mode <nostr|mdns>`: choose the discovery provider. `nostr`
  is the default public/WAN-capable mode. `mdns` browses LAN DNS-SD records,
  requires a supplied matching invite token for join material and LAN detail
  proof, and disables public iroh relays plus raw STUN startup probing. LAN
  detail endpoints are only advertised when the management API is reachable
  from LAN peers, for example with `--listen-all`.
- `--auto`: auto-join the best discovered mesh.
- `--model <MODEL>`: model to serve (catalog id from `models recommended`, HF ref/URL, or path).
- `--gguf <GGUF>`: serve a specific local GGUF file directly (repeatable).
- `--port <PORT>`: API port (default `9337`).
- `--client`: API-only mode (no GPU/model serving).
- `--no-peer-model-downloads`: refuse peer split-stage requests that need model
  files this node does not already have. Local and configured models still
  load and serve. Same as `runtime.peer_model_downloads = false`; see
  [USAGE.md](USAGE.md#peer-model-downloads).
- `--console <CONSOLE>`: console/API management port (default `3131`).
- `--headless`: disable the embedded web UI; keep the management API on the `--console` port.
- `--bind-ip <IP>`: bind mesh QUIC to a specific local IP address. In default
  Nostr discovery mode the invite can still include relay/public candidates.
  In `--mesh-discovery-mode mdns`, only LAN/direct candidates are advertised.
  Use this on multi-interface hosts where Docker/CNI bridge addresses overlap
  across nodes.
- `--bind-port <PORT>`: bind mesh QUIC to a fixed UDP port, usually paired
  with `--bind-ip` for firewall or NAT rules.
- `--swarm-capture <DIR>`: write passive local mesh membership and connection
  diagnostics as JSONL. See [SWARM_CAPTURE.md](SWARM_CAPTURE.md) for the full
  debug-capture workflow.
- `--publish`: publish your mesh for discovery.
- `--no-default-plugins`: deprecated, hidden, and inert. Bundled default
  plugins were replaced by catalog
  [plugin sets](plugins/README.md#plugin-sets); a node start installs nothing.
- `--require-release-attestation`: when creating a requirement-aware mesh,
  require peers to present a trusted release attestation.
- `--release-signer-key <KEY>`: allow a release signer key in the creation-time
  attestation policy (repeatable). Use with `--require-release-attestation`.
- `--mesh-name <MESH_NAME>`: friendly mesh name in discovery.
- `--region <REGION>`: region hint for discovery.
- `--name <NAME>`: display name for this node.
- `--max-vram <MAX_VRAM>`: cap VRAM used for planning and fit decisions. With `gpu.host_ram_offload = true` on a GPU host, the RAM-backed budget is added on top of the capped VRAM; on a CPU-only or unified-memory host the cap bounds the whole budget.
- `--llama-flavor <LLAMA_FLAVOR>`: force backend binary flavor (`cpu|cuda|rocm|vulkan|metal`).
- `--config <CONFIG>`: explicit config file path. The file applies on future
  starts or owner-control reloads, not to already running sessions.
- `--owner-key <OWNER_KEY>`: keystore used to attest this runtime node.
- `--owner-required`: fail startup if owner attestation cannot be loaded.
- `--node-label <NODE_LABEL>`: attach a human label to this runtime node certificate.
- `--trust-policy <TRUST_POLICY>`: override the trust policy stored in the
  trust store (set with `auth trust policy`; `off` when unset).
- `--trust-owner <TRUST_OWNER>`: add trusted owner IDs on top of the local trust store.
- `--mesh-guardrails <MODE>`: server-side mesh guardrail mode for hosted
  Skippy backends (`disabled`, `metrics`, or `enforce`; default `disabled`).
  This controls `GuardrailPolicy.mode`; request-level `mesh_guardrails` flags
  cannot upgrade a disabled server.

Config file semantics:

- `mesh-llm serve` reads `~/.mesh-llm/config.toml` by default.
- Precedence is request values, then per-model config, then `[defaults.*]`, then
  family or topology policy, then built-in runtime defaults.
- Request defaults only fill absent or null request fields at the OpenAI
  frontend boundary. Explicit request values win, and the defaults never flow
  into `StageConfig`, runtime load structs, protobuf, or lower runtime.
- Staged-only controls stay staged-only. Prefill controls, speculative draft
  controls, and manual stage layer ranges only
  execute in staged mode.
- Unsupported or deferred rows are documented as rejected, not silent no-ops.

## Local request logging

The advanced help (`mesh-llm --help-advanced`) describes the node-local
logging store, artifact capture modes, retention, and configuration precedence.
Canonical request lifecycle events now use the production `OutputEvent`
projection. `--log-format json` writes one JSON object per stdout line, while
pretty and TUI output stays on stderr. The bounded local fields are request and
event IDs, replay channel and sequence, terminal outcome, HTTP status,
duration, and numeric token counts when available; prompts, completions,
artifact bodies, credentials, URLs, and free-form payload/error detail are
excluded. These local IDs stay out of mesh/network and OTLP telemetry; terminal
output is process observation, not the trusted-local ledger export.

The interactive request ledger is the embedded console's **Logs** tab. It is a
trusted-local management surface, distinct from `/api/events` and
`/api/runtime/events`; operators should use the console rather than parsing
terminal output to perform export, retention cleanup, request deletion, or
webhook retry. See [LOGGING.md](LOGGING.md) for the operator workflow and
privacy boundary.

## Commands

### `completions`

`mesh-llm completions <SHELL>` prints a shell completion script to stdout for `bash`, `zsh`, `fish`, `powershell`, or `elvish`. The command is hidden from `--help` and shows up under `--help-advanced`.

Source the script in your shell profile, for example `source <(mesh-llm completions bash)` for bash. The other shells use their own equivalent forms: zsh also accepts `source <(mesh-llm completions zsh)` after `compinit` has run (the script calls `compdef`, which `compinit` defines), or save the output on `fpath` as `_mesh-llm` before `compinit` runs; fish: `mesh-llm completions fish | source`; PowerShell: `mesh-llm completions powershell | Out-String | Invoke-Expression`; elvish: save the output on its module search path, for example `mesh-llm completions elvish > ~/.local/share/elvish/lib/mesh-llm.elv`, and `use mesh-llm` in your `rc.elv`.

### `models`

Start with `models` when you’re working with models: finding them, checking details, downloading them, or checking update state.

Subcommands:

- `recommended`
- `installed`
- `cleanup`
- `prune`
- `search`
- `show`
- `download`
- `package`
- `certify`
- `updates`
- `delete`

### `models recommended`

Run this when you want the official built-in model IDs (catalog IDs) and sizes.

Switches:

- `--json`: machine-readable output.

### `models installed`

Run this when you want to see what’s already on your machine.

Switches:

- `--json`: machine-readable output.

### `models cleanup`

Run this when you want to delete downloaded models that mesh-llm manages. The
default is a preview; `--yes` deletes the files.

Add `--unused-since 30d` to keep the models whose last recorded load or download is
less than 30 days old. Answering requests doesn't count, so it also matches a model that
a node loaded earlier and still serves. Without it, `--yes` deletes every managed
model.

### `models prune`

Run this when you want to clean derived Skippy materialized stage cache. The
default mode is a preview; pass the confirmation switch shown by
`mesh-llm models prune --help` to apply the cleanup.

This command treats materialized stages as derived cache and preserves active or
pinned stage artifacts.

### `models search`

Use this to find something you can actually download and run. Search returns GGUF models only.

Usage:

```bash
mesh-llm models search gemma --gguf
mesh-llm models search smoll --limit 5
mesh-llm models search qwen --catalog
```

Switches:

- `--gguf`: GGUF search. This is the only artifact type, so the flag is optional.
- `--catalog`: search only built-in catalog.
- `--limit <LIMIT>`: max results (default `20`).
- `--json`: machine-readable output.

### `models show`

Use this when you want to sanity-check one exact model ref before you download or serve it.

Usage:

```bash
mesh-llm models show unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL
```

Switches:

- `--json`: machine-readable output.

### `models download`

Use this when you’re ready to download one specific resolved model.

Usage:

```bash
mesh-llm models download unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL
```

Switches:

- `--draft`: also download the recommended draft model (if available).
- `--direct`: download the exact Hugging Face GGUF file directly, bypassing catalog layer-package resolution.
- `--json`: machine-readable output.

Before downloading, mesh-llm checks both the Hugging Face Hub destination and
the separate Xet working cache. A configured path that is read-only is replaced
with a writable mesh-llm data directory, and the warning reports the rejected
path, operating-system error, and selected replacement. Set
`MESH_LLM_DATA_DIR` to choose the fallback root, or set `HF_HUB_CACHE` and
`HF_XET_CACHE` independently when both locations should be explicit.

### `models package`

Use this to plan or submit a Hugging Face Job that splits a source GGUF into a
Skippy layer-package repository. This is spend-bearing, so the command defaults
to dry-run behavior and requires `--confirm` before it submits jobs.

Usage:

```bash
mesh-llm models package unsloth/Qwen3-8B-GGUF:Q4_K_M --dry-run
mesh-llm models package unsloth/Qwen3-8B-GGUF:Q4_K_M --confirm --follow
mesh-llm models package --status <job-id>
mesh-llm models package --logs <job-id>
mesh-llm models package --list
```

Switches:

- `--target <REPO>`: destination Hugging Face package repo.
- `--model-id <MODEL_ID>`: OpenAI-facing package model id.
- `--flavor <FLAVOR>`: package flavor, default `auto`.
- `--timeout <DURATION>`: HF Jobs timeout, default `1h` unless size estimates raise it.
- `--skippy-ref <REF>`: Skippy git ref used inside the job, default `main`. `--mesh-llm-ref` is accepted as the old name on `model-prepare`.
- `--dry-run`: print the resolved plan, selected hardware, timeout, and maximum cost without side effects.
- `--confirm`: submit the job.
- `--follow`: wait for submitted job progress.
- `--json`: machine-readable output.
- `--status <JOB_ID>`: inspect a job.
- `--logs <JOB_ID>`: fetch job logs.
- `--cancel <JOB_ID>`: cancel a job.
- `--list`: list known jobs.
- `--update-script`: refresh the bucket script before a confirmed submission.

Keep source refs in colon-selector form such as
`unsloth/Qwen3-8B-GGUF:Q4_K_M`. Do not use the deprecated separate `--quant`
form in generated job inputs.

### `models certify`

Use this when you want a repeatable Skippy layer-package confidence report
before treating a split package as ready for a release or rollout.

Choose exactly one mode: use `--package-only` for package integrity and local
stage materialization, or pass `--api-base` to also prove an already running
OpenAI-compatible mesh endpoint. Runtime certification checks the model list and
requires real text-bearing responses from both chat completions and Responses
API smoke requests, not only successful HTTP status codes.

Usage:

```bash
mesh-llm models certify hf://meshllm/gemma-4-E4B-it-Q4_K_M-layers --package-only --report-out cert.json
mesh-llm models certify unsloth/Qwen3-8B-GGUF:Q4_K_M --api-base http://127.0.0.1:9337 --json
```

Switches:

- `--package-only`: verify package resolution, artifact integrity, and local stage materialization without claiming runtime OpenAI readiness.
- `--api-base <URL>`: run `/v1/models`, `/v1/chat/completions`, and `/v1/responses` smoke gates against an already running mesh-llm API. The URL must be an `http` or `https` base URL.
- `--report-out <PATH>`: write the JSON certification report to disk.
- `--prompt <PROMPT>`: prompt for runtime smoke gates.
- `--max-tokens <N>`: max tokens for runtime smoke gates. Must be greater than zero when runtime gates are enabled.
- `--json`: print the certification report.

### `models updates`

Use this when you want to check for new upstream revisions or refresh cached repo metadata.

Usage:

```bash
mesh-llm models updates --check
mesh-llm models updates --all
mesh-llm models updates unsloth/gemma-4-31B-it-GGUF
```

Switches:

- `--all`: operate on all cached HF repos.
- `--check`: check only; do not refresh cache.
- `--json`: machine-readable output.

### `models delete`

Use this when you need to remove a specific managed model entry. Run
`mesh-llm models delete --help` first; deletion commands intentionally keep
confirmation behavior close to the CLI implementation so operators see the
current safety prompts.

### `download`

Use this to quickly download by built-in catalog ID or shorthand.

Usage:

```bash
mesh-llm download
mesh-llm download 32b
mesh-llm download Qwen3-0.6B-Q4_K_M --draft
```

Switches:

- `--draft`: download recommended draft model too.

### `update`

Use this to update mesh-llm and exit.

Switches:
- `--version <VERSION>`: install a specific release tag or version, for example `v0.60.0`.
- `--flavor <FLAVOR>`: pick the release bundle to download (`cpu`, `cuda`, `rocm`, `vulkan`, or `metal`). It does not add a GPU backend; use `mesh-llm runtime install` for that.
- `--detect-flavor`: re-detect the best host backend flavor before selecting the release bundle. Cannot be combined with `--flavor`.
- `--plugin-set <NAME>`: after the upgrade, explicitly install this catalog
  plugin set (see [plugin sets](plugins/README.md#plugin-sets)). Conflicts
  with `--skip-plugin-install`.
- `--skip-plugin-install`: skip optional plugin installation and its prompt.
  Required plugin repairs still run.
- `--no-interactive`: never prompt; installs no optional plugins unless
  `--plugin-set` names one.
- `--no-default-plugins`: deprecated alias for `--skip-plugin-install`.

The upgrade checks every installed plugin against the target host version and
automatically repairs known-incompatible managed plugins from verified catalog
pins; compatible plugins keep their versions, and an attended upgrade lists
available updates with `mesh-llm plugins update <NAME>`.
- `--auto-update`: available on most commands; when set, mesh-llm checks for a newer bundled release before proceeding. A node whose native runtime does not load also checks before it gives up, at most once an hour, or again after 5 minutes when it could not reach GitHub.

Without `--auto-update`, mesh-llm checks for a newer release and only shows it: as a notice at startup, and as the latest version in the web console, which checks again once a day.
Set `updates.check = false` in `config.toml` to turn these checks off, for example when a package manager updates mesh-llm. `MESH_LLM_NO_UPDATE_CHECK=1` does the same for one process and overrides the setting (`0` turns the checks back on). Neither turns off `--auto-update`, which is an explicit request, on a normal start or on one whose native runtime does not load.


### `release-attestation inspect`

Use this to inspect the embedded release attestation on the packaged `mesh-llm` executable.

Usage:

```bash
cargo run -p mesh-llm-release-attestation -- inspect --binary /path/to/mesh-bundle/mesh-llm --public-key-file /path/to/release-signing-public-key.json
```

Switches:

- `--binary <PATH>`: packaged `mesh-llm` executable to inspect.
- `--public-key-file <PATH>`: release-signing trust root required to validate an embedded stamped binary.
- `--json`: machine-readable output.

The command reports `missing`, `valid`, or `invalid`. It applies only to the
shipped executable, not SDK, XCFramework, or other native artifacts. Local and
dev builds are unstamped by default, so `missing` is normal there. A
post-download mutation can turn a stamped binary `invalid`, but the default
startup path still allows it because this is provenance and admission
hardening, not runtime integrity proof. Bare `inspect --binary ...` is only
enough to classify an unstamped binary as `missing`; if an embedded attestation
is present, the command requires `--public-key-file` and otherwise reports
`invalid` with an explicit error.

### `gpus`

Use this to inspect local GPU identity and capacity, including per-device VRAM, unified-memory state, and cached benchmark-derived bandwidth when present. `mesh-llm gpus detect` refreshes the raw hardware fingerprint, bandwidth, and compute hints used by local planning.

With a dynamically loaded native runtime (`dynamic-native-runtime` is a default feature of `mesh-llm`, so default Linux and macOS release binaries behave the same as Windows), `gpus` first loads the runtime `serve` would select, from bundled and installed runtimes only (it never downloads one), so devices, stable IDs and memory are the ones the node uses. The `download` command and the `models` subcommands that report or resolve a local fit (`search`, `show`, `download`) do the same before sizing models; the other `models` subcommands skip the load. Loading the runtime costs a few seconds (about five with a Vulkan runtime on a laptop; unmeasured with CUDA). When no runtime can be loaded, `gpus` falls back to what the operating system reports and says so on stderr; that fallback can miss memory the runtime does use, such as the shared memory of an integrated GPU.

Each GPU's `VRAM` line shows its capacity class and, in parentheses, the exact size reported. Exact sizes in GB are decimal (1 GB = 1,000,000,000 bytes), as for `serve --max-vram`. System RAM is also shown in GiB, because a machine sold with 16 GB of RAM has 16 GiB, which is 17.2 GB.

On an integrated GPU outside Metal, the device memory shown is already capped at its dedicated memory plus the RAM free when the node starts, so it moves with what other programs use at that moment. After the per-device lines, `gpus` prints what this host would advertise to a mesh and where each byte went: the enumerated device memory, the driver reserve, a platform reserve on unified-memory hosts, the configured safety margin (`defaults.hardware.safety_margin_gb`, counted in GiB, or the built-in 2 GiB when unset, shown as 2.1 GB), and the share left for mesh placement. On a host with accelerator memory the local fit plans on that memory only, unless `gpu.host_ram_offload = true` lets it also count system RAM; `gpus` then lists the RAM-backed budget, and otherwise says what the setting would add. Either way that budget feeds the local fit only and is never advertised as accelerator capacity. A CPU-only host keeps its RAM-backed budget regardless. `--json` carries the same figures under `advertised_memory`, with `host_ram_offload` stating the setting. A `serve --max-vram` ceiling is not applied here, so the usable share shown is the uncapped one.

### `config validate`

Use this to validate a mesh-llm config file before starting a node or applying
the file through owner-control. A `hardware.model_path` that `serve` would
refuse on this machine (relative, missing, or a symlink) is reported as a
warning rather than an error, because the file may be applied to a different
node, where that path can exist.

Usage:

```bash
mesh-llm config validate
mesh-llm config validate --config-path ~/.mesh-llm/config.toml
mesh-llm config validate --config-path ./mesh.toml --json
mesh-llm config validate --memberships-config ./memberships.toml
```

Switches:

- `--config-path <CONFIG_PATH>`: config TOML file to validate. If omitted,
  mesh-llm uses the global `--config` path, then `MESH_LLM_CONFIG`, then
  `~/.mesh-llm/config.toml`.
- `--json`: print a machine-readable validation report.
- `--memberships-config <PATH>`: validate a local memberships manifest instead
  of the ordinary configuration. Cannot be combined with `--config-path`.
  Checks schema and limits without reading token/trust files or loading a model.

Validation checks built-in settings and installed plugin config schemas.
Warning diagnostics are printed but do not make the command fail; error
diagnostics and TOML load/parse failures exit nonzero.

### `benchmark tune`

Use this to benchmark model-serving throughput for already-downloaded local models. It resolves local targets, plans safe startup settings, then starts isolated trial `mesh-llm serve` children from temporary configs and reports per-candidate decode tok/s. That rate is completion tokens over the whole request, prefill included.

The recommendation is tolerance-aware: benchmark tune reports the raw highest-throughput trial, computes the Pareto frontier for decode tok/s versus `ctx_size`, then recommends the largest context window whose decode throughput is within the configured tolerance of the raw best.

Examples:

```bash
mesh-llm benchmark tune --model /models/qwen3-8b.gguf
mesh-llm benchmark tune --models /models/qwen3-8b.gguf,/models/mixtral.gguf --json
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --ctx-sizes 4096,8192,16384 --batch-sizes 1024,2048 --ubatch-sizes 256,512
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --mmap-values auto,true,false --mlock-values true,false
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --flash-attention on,off
mesh-llm benchmark tune --model /models/qwen3-mtp.gguf --speculative-types auto
mesh-llm benchmark tune --model /models/qwen3-mtp.gguf --speculative-types mtp --debug-telemetry --json
mesh-llm benchmark tune --model /models/qwen3-mtp.gguf --speculative-types mtp,mtp-ngram,disabled --spec-draft-max-tokens 4,8,16 --spec-ngram-min 2,3 --spec-ngram-max 3,4
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --throughput-tolerance-pct 2.5
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --apply
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --apply --replace-existing
mesh-llm benchmark tune --model /models/qwen3-8b.gguf --launch-args
```

Switches:

- `--model <MODEL>`: benchmark one exact local model that is already downloaded.
- `--models <MODELS>`: benchmark multiple exact local models, separated by commas.
- `--json`: machine-readable benchmark tune report.
- `--apply`: persist the recommended settings to the local config file (`~/.mesh-llm/config.toml`).
- `--replace-existing`: when persisting, overwrite existing writable recommendation fields instead of preserving current values.
- `--launch-args`: run the same trials, then print a `mesh-llm serve` command for the recommended model, context size and device instead of the report. The other settings have no argument, so they follow as comments: a summary to carry over into the model's entry in the config, not lines to uncomment. Writes nothing, so it cannot be combined with `--apply`.
- `--ctx-sizes <TOKENS>`: comma-separated context sizes to benchmark. If omitted, tune derives a small context ladder up to the planned context.
- `--batch-sizes <VALUES>` / `--ubatch-sizes <VALUES>`: comma-separated batch and micro-batch values to benchmark. Candidates where `ubatch > batch` are skipped.
- `--mmap-values <VALUES>`: comma-separated mmap values to benchmark independently: `auto`, `enabled`/`true`, or `disabled`/`false`. If omitted, benchmark tune tries all three.
- `--mlock-values <VALUES>`: comma-separated mlock values to benchmark independently: `enabled`/`true` or `disabled`/`false`. If omitted, benchmark tune tries `false` and also tries `true` only when the mlock probe says the evaluated budget can be locked.
- `--flash-attention <VALUES>`: comma-separated flash attention values to benchmark independently: `on`/`enabled`/`true` or `off`/`disabled`/`false`. When omitted, flash attention is not varied during the sweep. When supplied (e.g. `--flash-attention on,off`), trial count doubles and the recommendation applies the best flash attention setting.
- `--speculative-types <VALUES>`: comma-separated speculative decoding types to benchmark: `auto`, `mtp`, `mtp-ngram`, `draft`, or `disabled`. If omitted, `auto` tries native MTP and the bounded MTP + request-local N-gram cache composite for MTP-looking targets, then discovered draft candidates and a disabled baseline.
- `--no-speculative-tune`: skip speculative sweeps and benchmark only the disabled speculative baseline.
- `--spec-draft-models <PATHS>`: comma-separated local draft GGUF paths for `draft` speculation trials. Tune also considers configured `draft_model` values and obvious local sibling draft/EAGLE GGUF files.
- `--spec-draft-max-tokens <TOKENS>` / `--spec-draft-min-tokens <TOKENS>`: comma-separated draft-token window candidates for MTP and draft speculation.
- `--spec-ngram-min <TOKENS>` / `--spec-ngram-max <TOKENS>`: comma-separated cache match-window candidates for `mtp-ngram` speculation.
- `--throughput-tolerance-pct <PCT>`: treat candidates within this percent of the raw best decode tok/s as throughput-equivalent, then prefer the largest `ctx_size` among them, default `10.0`.
- `--max-tokens <TOKENS>`: generated tokens per measured request, default `128`.
- `--startup-timeout-secs <SECONDS>` / `--request-timeout-secs <SECONDS>`: per-trial startup and HTTP request limits, both default `600`.
- `--debug-telemetry`: run each isolated trial with Skippy debug telemetry mirrored into the trial log. Use this to prove speculative decoding activity; MTP summaries appear as `stage.openai_decode` telemetry lines with `llama_stage.native_mtp.*` attributes.
- `--prompt <TEXT>`: prompt sent during measured chat-completion requests. The readiness request puts a warmup marker in front of it, so it doesn't put the measured prompt in the prefix cache.

Benchmark trials keep lifecycle timing stats in JSON under `benchmarks[].trials[].timings`: `setup_ms`, `readiness_ms`, `request_ms`, `shutdown_ms`, `total_ms`, and `readiness_attempts`. The legacy `elapsed_ms` field remains the measured chat-completion request duration used for decode tok/s.

`benchmarks[].trials[].prefill` says how the measured prompt was processed: `cached_tokens` were restored from the prefix cache, `uncached_tokens` were prefilled, and `uncached_ms` is the time that prefill took. Use `uncached_ms` for the prefill time: `ttft_ms` is what the client waited, so it also covers the request and the first generated token, even when `cached_tokens` is `0`. A failed trial has no `prefill`, and neither does one whose response lacked a count or a timing. Missing means unknown, not uncached.

`metrics_schema` says how a report was measured, not that its trials were uncached. In `streaming_v2` the readiness request sends a different prompt, but only a trial with `cached_tokens` `0` is known to be uncached, and the recommendation doesn't check that. In `streaming_v1` the readiness request sent the same prompt, so its prefill may have come from the cache: don't compare the two.

### `config validate`

Validate a mesh-llm configuration file without starting a node. A model path
that is unavailable on this machine is reported as a warning because the
configuration may be applied to another node.

Usage:

```bash
mesh-llm config validate
mesh-llm config validate --config-path ./mesh.toml --json
mesh-llm config validate --memberships-config ./memberships.toml
```

Switches:

- `--config-path <PATH>`: config TOML file; otherwise use the global `--config`
  path, `MESH_LLM_CONFIG`, or `~/.mesh-llm/config.toml`.
- `--memberships-config <PATH>`: validate a local memberships manifest instead
  of the ordinary configuration; conflicts with `--config-path`.
- `--json`: print a machine-readable validation report.

### `kv-cache`

Inspect and manage the node-local durable prompt cache. See [KV caching](https://meshllm.cloud/docs/capabilities/kv-caching/).

Usage:

```bash
mesh-llm kv-cache status
mesh-llm kv-cache prune --target 16GiB --yes
mesh-llm kv-cache clear --model-identity <MODEL_ID> --yes
```

Switches:

- `--endpoint <URL>` (repeatable): authenticated owner-control endpoint for an owned node.
- `--port <PORT>`: local console port (default `3131`).
- `--json`: print machine-readable output.
- `--target <SIZE>` (`prune` only): target size with an IEC suffix, such as `16GiB`.
- `--model-identity <ID>` (`prune`, `clear`): exact numerical model identity; display names are not accepted.
- `--yes` (`prune`, `clear`): skip the interactive confirmation prompt; required when stdin is not a terminal.

`status` reports configured and effective state for a local node. With `--endpoint`,
text output shows only the remote effective state; use `--json` to see its
configured state. `prune` evicts least-recently-used
inactive entries. Without `--target`, it targets 85% of the configured cache budget.
If the local console has no cache budget (budget is `0`), pruning requires
an explicit `--target`.

`clear` removes inactive entries for the specified model, or across the
entire cache root if `--model-identity` is omitted. Inference can then fall
back to cold prefill.

### `analytics`

Inspect or change anonymous usage reporting to Mesh maintainers. See [Analytics](https://meshllm.cloud/docs/reference/analytics/). This is separate from operator-configured OTLP `[telemetry]` export.

Usage:

```bash
mesh-llm analytics status
mesh-llm analytics status --json
mesh-llm analytics enable
mesh-llm analytics disable
```

Switches:

- `--json` (`status` only): print machine-readable status.

`enable` and `disable` write `[analytics] enabled` in the configuration.

### `load`

Use this to load a model into an already-running local mesh-llm runtime.

Usage:

```bash
mesh-llm load Qwen3-0.6B-Q4_K_M
```

Switches:

- `--port <PORT>`: target management/API port (default `3131`).
- `--ctx-size <TOKENS>`: context per lane for this load. Default: the model's `[[models]]` row, else planned for this node.
- `--parallel <LANES>`: concurrent lanes for this load. The native runtime allocates context × lanes KV cells. Default: the model's row, else `[gpu] parallel`, else planned.

The command waits up to 30 seconds. If the node is still loading (for example while it downloads the model), it says so and the load continues on the node; check with `mesh-llm status`. `Can't connect` means nothing is listening on the port.

### `unload`

Use this to unload a model from a running local runtime.

Switches:

- `--port <PORT>`: target management/API port (default `3131`).

### `status`

Use this to inspect model status from a running local runtime. Status snapshots that plugins publish (`plugins` in `/api/status`) are printed under `Plugins`, each with its state (`ready`, `stale` or `unavailable`), also when no model is served.

Switches:

- `--port <PORT>`: target management/API port (default `3131`).
- `--json`: print the node's `/api/runtime` and `/api/runtime/processes` payloads as JSON, verbatim under `{"runtime": ..., "processes": ...}`; a `plugins` key is added when plugins have published status.

### `kv-cache`

Use this to inspect and maintain the node-local durable prompt cache of a running local node. The disk tier itself is configured on `serve` with `--kv-cache-disk`, `--kv-cache-disk-dir`, and `--kv-cache-min-free`; [KV caching](../docs-site/content/capabilities/kv-caching.mdx) covers the cache behavior, configuration, and failure modes.

Usage:

```bash
mesh-llm kv-cache status
mesh-llm kv-cache status --json
mesh-llm kv-cache prune --target 16GiB --yes
mesh-llm kv-cache clear --yes
```

Subcommands:

- `kv-cache status`: show the configured and effective cache state, root, and used/budget bytes. With `--endpoint`, the human-readable output prints one line per node with its node id and effective state; the root and the used/budget bytes are only in the `--json` response.
- `kv-cache prune`: evict least-recently-used inactive entries, down to `--target` or, without it, to 85% of the configured disk-cache budget. When the disk cache has no budget, `--target` is required and the request otherwise fails with HTTP 400; use `kv-cache clear` to remove every inactive entry.
- `kv-cache clear`: remove all inactive entries; inference falls back to cold prefill.

Switches:

- `--target <TARGET>` (`prune` only): target size with an IEC suffix, for example `16GiB`. Optional when the disk cache has a budget (the default target is 85% of it); required when it has none.
- `--model-identity <ID>` (`prune` and `clear`): limit the operation to one exact numerical model identity. A display name is not rejected: it simply matches no entry, so the command still succeeds and reports `freed 0 bytes`. Do not read that as "nothing to clean" - the per-model inventory in `kv-cache status --json` is where the numerical identity of each model is listed; the human-readable status prints only the state, root and used/budget bytes.
- `--yes`: skip the interactive confirmation. Required when stdin is not a terminal.
- `--endpoint <ENDPOINT>`: authenticated owner-control endpoint of an owned node; repeat for several nodes. Without it the command talks to the local node.
- `--port <PORT>`: management/API port of the controlling node (default `3131`). The CLI always sends through this local loopback API, even with `--endpoint`; it is not the remote target's port.
- `--json`: print the raw management API response.

`prune` and `clear` only remove inactive entries, so a running inference is never interrupted.

### `analytics`

Use this to inspect or change anonymous usage reporting. The setting is `[analytics] enabled` in the config file, so a change survives restarts and upgrades. [Anonymous analytics](../docs-site/content/reference/analytics.mdx) lists exactly what is sent and every other way to turn reporting off.

Usage:

```bash
mesh-llm analytics status
mesh-llm analytics status --json
mesh-llm analytics enable
mesh-llm analytics disable
```

Switches:

- `--json` (`status` only): print machine-readable JSON with the effective setting, the reason, the install ID, the ingestion endpoint, and the config path.

A running node reads the setting at process start, so `analytics disable` does not reach into an already running process; it keeps reporting until it restarts. A restart alone only helps when nothing in the environment overrides the config: a truthy `MESH_LLM_ANALYTICS` takes precedence over `[analytics] enabled = false`, so remove or unset that variable as well. Run `mesh-llm analytics status` with the node's config and environment to see the effective setting and the reason for it.

### `private`

Use this to choose the other nodes your private requests (`@private`, `@incognito`) may go to. It edits `[private] nodes` in the config file, and a running node picks the change up without a restart. See [private routing](specs/private-routing.md).

```bash
mesh-llm private add studio     # a connected node's label or hostname, or a node id
mesh-llm private list           # the list, and which listed nodes are connected
mesh-llm private remove studio  # a name, a node id or a unique prefix of one
```

Switches:

- `--port <PORT>`: management/API port of the running node, used to look names up and show connection state (default `3131`).
- `--json` (`list` only): print machine-readable JSON.

### `runtime guardrails`

Use this to switch mesh guardrail mode on a running local runtime without
restarting it. The command updates the server-side shared guardrail policy used
by hosted Skippy backends and future runtime-loaded/replacement models.

Usage:

```bash
mesh-llm runtime guardrails --mode metrics --port 3131
mesh-llm runtime guardrails --mode enforce --port 3131 --json
```

Switches:

- `--mode <MODE>`: `disabled`, `metrics`, or `enforce`.
- `--port <PORT>`: target management/API port (default `3131`).
- `--json`: machine-readable response with `mode`, `updated_models`, and the
  current `status` payload.

Equivalent REST call:

```bash
# POST and DELETE here need the token that the node writes when it starts.
mesh_curl() {
  printf 'Authorization: Bearer %s' \
    "$(cat "${MESH_LLM_OWNER_CONTROL_TOKEN_FILE:-$HOME/.mesh-llm/owner-control-token-v2}")" |
    curl -sS --noproxy localhost -H @- "$@"
}

mesh_curl -X POST localhost:3131/api/runtime/mesh-guardrails \
  -H 'Content-Type: application/json' \
  -d '{"mode":"metrics"}' | jq .
```

Verify the active posture through `/api/status`:

```bash
curl -s localhost:3131/api/status | jq '.runtime.openai_guardrails'
```

### `runtime load-model`

Use this to load a model on a remote owner-attested node through the private
owner-control plane. The command enqueues a one-shot present intent on the
target node's reconciler and returns the accepted lifecycle state within the
unary deadline. It does not wait for the model to finish loading.

Usage:

```bash
mesh-llm runtime load-model --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M [--profile low-ctx]
```

Switches:

- `--endpoint <TOKEN>`: explicit owner-control endpoint token (required).
- `--model <REF>`: canonical model reference (required).
- `--profile <NAME>`: optional runtime profile.
- `--port <PORT>`: local management/API port (default `3131`).
- `--json`: machine-readable output.

Equivalent REST call:

```bash
# POST and DELETE here need the token that the node writes when it starts.
mesh_curl() {
  printf 'Authorization: Bearer %s' \
    "$(cat "${MESH_LLM_OWNER_CONTROL_TOKEN_FILE:-$HOME/.mesh-llm/owner-control-token-v2}")" |
    curl -sS --noproxy localhost -H @- "$@"
}

mesh_curl -X POST localhost:3131/api/runtime/control/load-model \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>","model":"Qwen3-8B-Q4_K_M"}' | jq .
```

### `runtime unload-model`

Use this to unload a model from a remote owner-attested node. The command
enqueues an absent intent and returns the accepted lifecycle state.

Usage:

```bash
mesh-llm runtime unload-model --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M
mesh-llm runtime unload-model --endpoint '<control-endpoint>' --instance-id abc123
```

Specify exactly one of `--model <REF>` or `--instance-id <ID>`. The endpoint,
port, and JSON switches are the same as `runtime load-model`.

### `runtime ensure-model`

Use this to ensure a model is loaded and maintained on a remote owner-attested
node. Unlike `load-model` (one-shot), `ensure-model` creates a maintained
present intent with bounded retry that survives transient load failures for
the duration of the session.

Usage:

```bash
mesh-llm runtime ensure-model --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M [--profile low-ctx]
```

Switches: same as `runtime load-model`.

### `runtime drain-model`

Use this to drain and unload a model on a remote owner-attested node. The
command enqueues a draining-then-absent intent. Already-admitted inference work
finishes; new work is rejected. The instance unloads immediately at zero
in-flight, or force-cancels remaining work at the configured drain deadline.

Usage:

```bash
mesh-llm runtime drain-model --endpoint '<control-endpoint>' --model Qwen3-8B-Q4_K_M
mesh-llm runtime drain-model --endpoint '<control-endpoint>' --instance-id abc123
```

Specify exactly one of `--model <REF>` or `--instance-id <ID>`. The endpoint,
port, and JSON switches are the same as `runtime load-model`.

### Owner lifecycle command semantics

All four owner lifecycle commands share these properties:

- **Session-only**: intents disappear when the target node restarts. They never
  mutate durable config or TOML. Use `runtime apply-config` for persistent
  configuration changes.
- **Private**: commands travel the `mesh-llm-control/2` ALPN, not the public
  mesh plane. They require an explicit endpoint token and same-owner
  authentication.
- **Legacy peers**: a current client talking to a released host that does not
  implement these commands receives a typed `ControlUnsupported` result, not a
  silent fallback to the public mesh.
- **Deduplication**: duplicate request IDs are idempotent within the unary
  deadline.
- **Privacy**: no raw owner payloads, model references, instance IDs, or
  lifecycle states appear in public gossip, `/api/status`, or telemetry beyond
  the coarse admission signal.

### `discover`

Use this to discover meshes through the selected discovery provider and
optionally select one automatically. The default provider is Nostr; pass
`--mesh-discovery-mode mdns` (before the command, or after `discover`) for LAN
mDNS discovery.

Switches:

- `--name <NAME>`: filter by mesh name (case-insensitive exact match).
- `--model <MODEL>`: filter discovered meshes by model name substring.
- `--min-vram <MIN_VRAM>`: filter by minimum VRAM (GB).
- `--region <REGION>`: filter by region.
- `--auto`: print best invite token (useful for piping).
- `--relay <RELAY>`: custom Nostr relay URL(s). Only valid with
  `--mesh-discovery-mode nostr`. Without it, `discover` searches
  `network.nostr_relays` from the config, or the built-in relays when that
  list is empty; a config that does not load stops the command, and so does
  a config named with `--config` or `MESH_LLM_CONFIG` that does not exist.
- `--mesh-discovery-mode <nostr|mdns>` (default: `nostr`): discovery provider
  for this command; overrides a top-level `--mesh-discovery-mode`. Joining an
  mDNS-discovered mesh still needs an invite token — pass top-level
  `--join <token>` before `discover`.

### `goose`

Use this to launch Goose already wired to mesh-llm’s OpenAI-compatible endpoint.

Switches:

- `--model <MODEL>`: model id from `/v1/models`.
- `--port <PORT>`: mesh-llm API port (default `9337`).

### `claude`

Use this to launch Claude Code already wired to mesh-llm’s OpenAI-compatible endpoint.

Switches:

- `--model <MODEL>`: model id from `/v1/models`.
- `--port <PORT>`: mesh-llm API port (default `9337`).

### `pi`

Use this to launch Pi already wired to mesh-llm’s OpenAI-compatible endpoint.

Switches:

- `--model <MODEL>`: model id from `/v1/models`.
- `--host <HOST|HOST:PORT|URL>`: Pi target host or URL (default `127.0.0.1:9337`).
- `--write`: write the mesh provider config without launching Pi.

### `opencode`

Use this to launch OpenCode already wired to mesh-llm’s OpenAI-compatible endpoint.

Before launching, it merges the mesh provider and MCP server into your persistent OpenCode config, the same file that `--write` updates, and OpenCode reads them from there. With `--write`, it does this without launching OpenCode.

Switches:

- `--model <MODEL>`: model id from `/v1/models`.
- `--host <HOST|HOST:PORT|URL>`: OpenCode target host or URL (default `127.0.0.1:9337`). Bare host forms assume `http`, default inference port `9337`, and default management port `3131`.
- `--write`: write a merged `~/.config/opencode/opencode.json` (`$XDG_CONFIG_HOME/opencode/opencode.json` when that variable is set, or `$OPENCODE_CONFIG_DIR/opencode.json` when that one is) that preserves unrelated root keys and sibling providers. If both variables are set, `OPENCODE_CONFIG_DIR` wins; an empty one counts as unset. If only `opencode.jsonc` exists, mesh-llm merges into that file instead; its comments are lost, because the file is rewritten as plain JSON.

### `skills`

Use this to install Agent Skills exposed by installed mesh plugins.

Usage:

```bash
mesh-llm skills install
mesh-llm skills install --agent goose --agent codex
mesh-llm skills install --all --dry-run
```

By default, the installer writes only to detected agents. Plugin packages expose
skills by shipping `skills/<name>/SKILL.md` under the plugin archive root.
Agent launch commands (`goose`, `pi`, `opencode`, and `claude`) install
available plugin skills for that agent before starting the session.

Switches:

- `--agent <AGENT>`: install to a specific agent (`goose`, `pi`, `codex`, `opencode`, `claude`); repeatable.
- `--all`: install to every supported target location even if the agent is not detected.
- `--dry-run`: print planned writes without changing files.
- `--force`: overwrite an existing user-owned skill directory with the same name.

### `stop`

Use this to stop local `mesh-llm` instances tracked in the runtime root.


### `blackboard`

Use this external plugin command to post/search/read shared mesh notes after
installing and configuring the blackboard plugin.

Usage:

```bash
mesh-llm plugins install blackboard
mesh-llm blackboard
mesh-llm blackboard "STATUS: testing gguf resolution"
mesh-llm blackboard --search "gemma"
```

Switches:

- `--search <SEARCH>`: search blackboard entries.
- `--from <FROM>`: filter by author.
- `--since <SINCE>`: last N hours.
- `--limit <LIMIT>`: max rows (default `20`).
- `--port <PORT>`: target management/API port (default `3131`).

### `plugins` (alias: `plugin`)

Use this to install, inspect, and manage native plugins. `plugin` remains an
alias for scripts that used the older singular spelling.

Subcommands:

- `plugins install <REFERENCE>...`: install one or more plugins from catalog
  names, GitHub `owner/repository` references, or GitHub URLs. References are
  installed in the order given; the command stops at the first failure and
  keeps the installs of other plugins that already succeeded. Two references
  to the same plugin share one install directory and metadata record, so the
  later reference replaces the earlier version. To install plugins together,
  list them in one command: `mesh-llm plugins install <NAME> <NAME>`.
- `plugins install --archive <PATH> --name <NAME> [--version <VERSION>]`:
  install a local `.tar.gz` or `.zip` release archive. `--name` is required;
  `--version` defaults to `dev`. These flags conflict with `<REFERENCE>...`.
- `plugins update <NAME>`: install the latest compatible release for an
  installed plugin.
- `plugins enable <NAME>`: mark an installed plugin runnable by mesh-llm.
- `plugins disable <NAME>`: keep an installed plugin on disk but prevent host
  startup from launching it.
- `plugins delete <NAME>`: remove the installed archive contents and local
  metadata. The config file is not changed: when it still has a `[[plugin]]`
  entry of that name, the command says so.
- `plugins info <NAME>`: show source, version, target, path, and latest known
  status for an installed or configured plugin. When a node is running (on the
  global `--console` port), also list the operations the plugin publishes there.
- `plugins sets list`: list the catalog's named plugin sets. Read-only; needs
  no running node.
- `plugins sets show <NAME>`: show one set's membership, descriptions,
  versions, and platform availability.
- `plugins sets install <NAME>`: install the set's current eligible members
  once; idempotent, and a partial failure reports every member and exits
  nonzero.
- `plugins search [QUERY]`: search the configured plugin catalog.
- `plugins list`: list installed, auto-registered, and configured plugins. Each
  row starts with the plugin name. Installed rows carry `version=`, `state=`, and
  `source=`; `state=` is the store's own enabled flag. `kind=runtime` rows are
  plugins the node itself serves or launches: a non-empty `command=` is the
  command mesh-llm would launch for the plugin (built-ins such as blobstore
  re-execute mesh-llm itself; plugins served in process show empty
  `command=` and `args=`). Inactive plugins show `kind=installed`
  (store package) or `kind=external` (an optional `[[plugin]]` entry with no
  command and no installed package to run) with `state=` and `error=` instead.
  When any row printed, a short legend on stderr follows the rows.
  `plugins info <name>` prints per-plugin detail. Example (`stderr` shown after
  the `stdout` rows):

  ```text
  $ mesh-llm plugins list
  blobstore	kind=runtime	command=/Users/me/.local/bin/mesh-llm	args=--log-format json --plugin blobstore
  image-tools	kind=external	state=missing	error=optional plugin not loaded: Plugin 'image-tools' is not installed. Run `mesh-llm plugins install image-tools` or set `command` to the plugin binary.

      Each row starts with the plugin name.
      Rows with version= and source= are packages in the plugin store; state=
      says whether the store has that package enabled.
      Rows with kind=runtime are plugins the node itself serves or launches.
      Inactive plugins show kind=installed (store package) or kind=external
      (an optional `[[plugin]]` entry with no command and no installed
      package to run) instead, with state=/error= giving the reason.
      A non-empty command= is the command mesh-llm would launch for the plugin.

      Run `plugins info <name>` for per-plugin detail.
  ```

Local archives are for authoring and validation. Rebuild and reinstall them;
`plugins update` remains a GitHub release workflow.

Plugin installation and enablement are separate from the optional web UI
projection. A plugin that declares a web UI can be shown or hidden with its
`web_ui_enabled` config field or the console toggle without changing its
process state.


### `auth`

Use this to manage owner identity and keystore files.

Subcommands:

- `auth init`: generate/save owner keypair.
- `auth status`: show identity/keystore status.

`auth init` switches:

- `--owner-key <OWNER_KEY>`: keystore path.
- `--force`: overwrite existing keystore.
- `--no-passphrase`: leave keys unencrypted.
- `--keychain`: store random unlock passphrase in OS keychain.

`auth status` switches:

- `--owner-key <OWNER_KEY>`: keystore path.

`auth sign-node` / `auth renew-node` / `auth rotate-node` switches:

- `--owner-key <OWNER_KEY>`: keystore path.
- `--node-label <NODE_LABEL>`: attach a human label to the signed node certificate.

`auth rotate-owner` switches:

- `--owner-key <OWNER_KEY>`: keystore path.

## Model reference formats

Supported for `models show`, `models download`, and `serve --model`:

1. Catalog id (an id from `mesh-llm models recommended`):

```bash
mesh-llm models show Qwen3-0.6B-Q4_K_M
```

2. HF repo or GGUF selector:

```bash
mesh-llm models show unsloth/gemma-4-31B-it-GGUF
mesh-llm models show unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL
```

3. HF URL:

```bash
mesh-llm models show https://huggingface.co/unsloth/gemma-4-31B-it-GGUF
```

4. Revision pin:

```bash
mesh-llm models show unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL@main
mesh-llm models show unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL@<commit-sha>
mesh-llm models show https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/main
```

5. Skippy layer package ref:

```bash
mesh-llm models show hf://meshllm/Qwen3-235B-A22B-UD-Q4_K_XL-layers@<commit-sha>
mesh-llm serve --model hf://meshllm/Qwen3-235B-A22B-UD-Q4_K_XL-layers@<commit-sha> --split
```

Prefer immutable `hf://namespace/repo@revision` refs for production split runs.

## Model resolution behavior

Resolution order:

1. exact catalog id
2. exact HF ref
3. HF URL
4. bare-name discovery

GGUF behavior:

1. GGUF search uses Hub `gguf` pre-filter.
2. Excludes sidecars like `mmproj*.gguf`.
3. Split GGUF uses first shard (`-00001-of-...`) for selection/display, and is selected only when every shard is listed in the repository.
4. `repo` with no selector uses fit-aware ranking against local VRAM.
5. `repo:SELECTOR` resolves exact quant/variant.

SafeTensors and MLX repositories are not served; see
[Migrating from SafeTensors and MLX serving](#migrating-from-safetensors-and-mlx-serving).

## Migrating from SafeTensors and MLX serving

MeshLLM serves GGUF models only.

- `mesh-llm serve --quant`, `--checkpoint-quantization` and
  `--checkpoint-imatrix` are removed. Convert the checkpoint to GGUF ahead of
  time, or pick a published GGUF such as `org/repo:Q4_K_M`.
- A SafeTensors or MLX ref (`org/repo/model.safetensors`, an MLX repo with no
  GGUF) is refused with a message asking for a GGUF.
- A repository that holds both formats resolves to its GGUF.
- `mesh-llm models search --mlx` and the `artifact=mlx` search filter are
  removed.
- `hardware.checkpoint_quantization` and `hardware.checkpoint_imatrix` do
  nothing; `mesh-llm config validate` rejects them. Remove them from
  `config.toml`.

## Machine-readable output (`--json`)

All `models` subcommands support `--json`.

Examples:

```bash
mesh-llm models search smoll --limit 1 --json | jq .
mesh-llm models show unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL --json | jq .
mesh-llm models download Qwen3-0.6B-Q4_K_M --json | jq .
mesh-llm models installed --json | jq .
mesh-llm models recommended --json | jq .
mesh-llm models updates --check --json | jq .
```

Shape summary:

- `search --json`: `{ filter, query, machine, results[] }`
- `show --json`: resolved model + `variants[]`
- `download --json`: requested/resolved refs + local `path`
- `installed --json`: `{ cache_dir, results[] }`
- `recommended --json`: `{ source, results[] }`
- `updates --json`: check/update results
- `package --json`: package job plan/status/log/list output

Automation tips:

1. Prefer explicit refs in scripts.
2. Pin `@<commit-sha>` when reproducibility matters.
3. Parse stable keys such as `type`, `ref`, `fit`, `path`, and `results`.

### `hermes --write` / `openclaw --write`

Add a named Mesh provider to an independently operated harness, without launching
an agent or starting Mesh. Mesh must already be running. Requires current Hermes
with the `providers` mapping and provider-scoped context overrides, or OpenClaw's
`models.providers` OpenAI-completions schema (qualified against 2026.9.4).

```bash
mesh-llm hermes --write
mesh-llm openclaw --write --host 127.0.0.1:9337
mesh-llm hermes --write --model auto --config-path /path/to/profile/config.yaml
```

The default wire model is `auto`; select provider `mesh` and model `auto` in
Hermes, or `mesh/auto` in OpenClaw. `--model mesh` opts into the ensemble route;
an exact advertised model ID pins the connection instead. Existing defaults,
credentials for other providers, and tool permissions are preserved. These
commands do not install plugins/skills or restart anything. Bare commands require
`--write`; there is no Hermes/OpenClaw launcher.

Default paths are `$HERMES_HOME/config.yaml` (otherwise `~/.hermes/config.yaml`)
and `$OPENCLAW_CONFIG_PATH` (otherwise `$OPENCLAW_STATE_DIR/openclaw.json`, falling
back to `~/.openclaw/openclaw.json`). Use `--config-path` for another profile.
An absent file is created. Existing files receive an exact sibling `.mesh-*.bak`
backup (no backup is written when the file already matches); serialization
normalizes formatting and removes comments, and concurrent `mesh-llm` writes to
the same file are serialized by an advisory lock beside it, so two invocations
cannot interleave. An editor that does not take that lock is still caught only
by the pre-write content check. On Unix, new config and backup files are mode
0600. Symlink files, included configs,
malformed mappings, legacy Hermes `custom_providers`, and conflicting existing
`mesh` providers are refused rather than overwritten. An identical provider is
accepted. Backups may contain secrets: keep them private. To undo, restore the
backup only if no later edits occurred, otherwise remove just the Mesh entries.

Context budgets come from `/v1/models` served metadata; aliases use the smallest
advertised budget. Missing metadata uses a warned 8192-token assumption, not a
capacity guarantee. `--context-length` can lower the budget. These are setup-time
snapshots: rerun/review configuration when the mesh's models or limits change.
Older Hermes versions may ignore provider context overrides; upgrade rather than
relying on the old alias fallback. Remote endpoints should use HTTPS or a trusted
tunnel. No credentials are discovered or read from the OS Keychain.
