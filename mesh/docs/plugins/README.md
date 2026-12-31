# Plugins

The [OpenAI exchange lifecycle contract v1](openai-exchange-lifecycle.md)
defines permissioned observation, read-only admission, exact byte commitments,
and scoped software identity for installed plugins. Its
[acceptance matrix](openai-exchange-acceptance.md) records validation status.

[Inference evidence](inference-evidence.md) states what the host facts and
receipt audits do and do not show.

Use this architecture reference to build and review `mesh-llm` plugins.

It describes the target architecture, not just the code as it exists today.

As implementation lands, this document should be updated to match the intended end state and the concrete protocol and runtime decisions that have been made.

Plugin-specific documentation:


- [DwarfStar (ds4)](dwarfstar.md) - run ds4 models (DeepSeek V4 Flash and others) on Apple Silicon with a bundled alternative engine
- [Flash-MoE](flash-moe.md) - external OpenAI-compatible backend adapter for single-node SSD expert streaming
- [Telemetry](telemetry.md) - OTLP metrics-only runtime telemetry and external metrics plugin notes
- [Request transforms](request-transform.md) - draft `request_transform.v1`: rewrite an inference request at its ingress node, after normalization and before routing
- [Host control](host-control.md) - `runtime_control.v1`: the capability-gated native RPC lane for privileged host operations (configuration, model inventory and lifecycle, disk prompt cache)
- [Stage sessions](stage-sessions.md) - authorize split inference per stage and report completed work to an operator-selected plugin
- [Virtual models](virtual-models.md) - request-orchestrating models backed by a plugin and host-routed inference
- [Managed provider models](managed-models.md) - model configuration, host-owned asset acquisition and provider residency policies
- [Model sources](model-source.md) - draft `model_source.v1`: acquire model files from alternate transports (private registries, S3/NAS, CDN, BitTorrent, IPFS) under host-owned source ordering, verification, and cache policy
- [Document OCR](document-ocr.md) - provider contract and mesh routing for `/mesh/v1/documents/ocr`, plus the sibling transcription, image/text similarity and depth task contracts
- [Web UI exemplar](exemplars/web-ui/README.md) - source-owned maintainer sample for v1 plugin web UI projection, read directly by tests to catch drift
- [Example plugin](https://github.com/Mesh-LLM/example-plugin) - minimal external plugin template (Rust binary, `plugin.toml`, CI and cross-platform release workflows for Linux/macOS/Windows on x86-64 and ARM64); start here when authoring a new plugin

The main goals are:

- keep `mesh-llm` decoupled from specific plugins
- let catalog plugin sets be offered without special-casing product behavior
- make MCP and HTTP first-class host projections
- support large request and response bodies without blocking control traffic
- keep plugin author boilerplate low

## Design Summary

A plugin is a local service process launched by `mesh-llm`.

The system has three core pieces:

- one long-lived control connection per plugin process
- zero or more short-lived negotiated streams for large or streaming data
- one declarative plugin manifest that the host `stapler` projects into MCP, HTTP, and optional promoted product APIs

`mesh-llm` remains the owner of:

- plugin lifecycle
- local IPC
- stapling manifest-declared services onto host-facing protocols
- HTTP serving
- MCP serving
- capability routing
- mesh participation and peer-to-peer transport

A plugin owns:

- its own feature logic
- local state
- operation handlers
- resource handlers
- prompt handlers
- plugin-specific mesh channel semantics

Plugins do not need to implement raw MCP or raw HTTP servers.

The `stapler` is the host projection layer that turns plugin manifests into exposed MCP and HTTP surfaces.

## Launch Contract

When `mesh-llm` launches an external plugin, it provides the host connection
details through environment variables:

| Variable                    | Meaning                                     |
| --------------------------- | ------------------------------------------- |
| `MESH_LLM_PLUGIN_ENDPOINT`  | Local IPC endpoint the plugin connects to   |
| `MESH_LLM_PLUGIN_TRANSPORT` | Transport kind, such as `unix` or `pipe`    |
| `MESH_LLM_PLUGIN_NAME`      | Configured plugin name                      |
| `MESH_LLM_CONSOLE_URL`      | This node's console base URL, when known    |

`MESH_LLM_CONSOLE_URL` is `http://127.0.0.1:<console port>` (the `--console`
port, also with `--listen-all`) for a plugin the running node launches, not
for a plugin run as a standalone command, so a plugin that reads the node's own
`/api/*`, such as `GET /api/plugin-keys` (`plugin_keys.v1`), reads this node and
not another one on the machine. It is set whenever the node is started with a
non-zero console port, headless included. With console port `0` the address is
not known when plugins start and the variable is not set. The node holds that port
from before plugins start, but serves it only after they have: until then a
connection is closed at once, so a plugin retries until it answers. Startup waits for every plugin's `initialize` before the console serves, so a plugin must not wait for the console inside `initialize`; it would never get an answer. Read the console after `initialize` returns. A value the
node inherited from its own environment never reaches the plugin: it is
replaced, or removed when the node sets none.

A plugin can declare an upstream URL under `[plugin.settings]`. The host
validates declared settings and passes them to the plugin in the initialization
request over local IPC.

Plugin-specific configuration should live in the plugin process or use generic
plugin config fields. The host should not special-case behavior for a plugin by
repository or package name.

## Plugin Web UI Projection Contract

For the maintained source-owned sample, start with
[`docs/plugins/exemplars/web-ui/`](exemplars/web-ui/README.md). The manifest,
bundle, config, and lifecycle fixtures there are part of the contract, and the
tests read them directly so the docs and implementation stay aligned.
Use the [React and Vite starter](exemplars/web-ui/react/README.md) to build
the same contributions from TSX and ship them in your plugin archive.

### Manifest Fields

The manifest's `web_ui` block is additive. It declares the local bundle roots,
page entries, and optional configuration-section entries that the host may
project.

Use the typed builders from `mesh_llm_plugin::manifest`:

- `web_ui`
- `web_ui_page`
- `web_ui_config_section`
- `web_ui_contribution`
- `web_ui_bundle`

Rules for the declared bundle paths:

- keep paths package-relative and below the package root; do not use an empty
  path or `.` as a bundle root
- declare exactly one non-empty bundle id and one bundle root for v1 whenever
  the block declares pages, config sections or contributions
- set every page, config-section and contribution `bundle_id` to that declared
  bundle id
- give every page and config section a non-empty id and display label/title
- keep page `route` values as slugs, not paths or URLs; do not include `/`,
  `\`, protocol syntax, or traversal-style dot prefixes
- keep non-empty page and config-section entry scripts inside that root; the
  installed package must contain each declared entry script
- reject remote URL schemes, absolute paths, and traversal segments
- treat `parent_tab = "integrations"` as the only supported parent-tab value for
  config sections, or omit `parent_tab`
- a page may set `placement = "primary"` to request promotion to a primary
  console tab (default, if omitted, is `"auxiliary"`); this is only a request —
  see "Primary Tab Placement" below for what else must be true before the host
  honors it
- set a contribution's `slot` to `chat_message` or `logs_request`

### Primary Tab Placement

A page's `placement` hint never forces anything on its own. The host projects a
page as a primary tab, next to `Network`/`Logs`/`Chat`/etc., only when BOTH of
these are true:

- the page's manifest declares `placement = "primary"`
- the operator has turned on the plugin's persisted `web_ui_primary_tab`
  preference (default off), alongside the existing `web_ui_enabled` preference,
  in Configuration › Plugins

If either is missing, the page renders as the existing auxiliary navigation
item instead — a plugin cannot promote its own page unilaterally, and an
operator preference alone does nothing until a page actually asks for it. At
most one page per plugin promotes; a manifest that hints `primary` on more than
one page only sees its first ready page promoted. The host also caps how many
plugin pages the primary header row will hold at once; once that cap is
reached, later-loaded plugins fall back to auxiliary placement even if both
conditions are met, to protect header space for the console's own tabs.

The manifest proto keeps the bundle field repeated as a forward-compatible wire
shape. V1 validation intentionally permits only one bundle root so the host has
one deterministic `asset_base_url` for page and config-section imports. An
empty `web_ui` block contributes no usable console surface.

### State Matrix

The host exposes exactly these web UI state names:

| State                | Meaning                                                                                      |
| -------------------- | -------------------------------------------------------------------------------------------- |
| `none`               | The plugin does not declare a web UI projection.                                             |
| `ready`              | The manifest and installed bundle are valid, and the host may mount it.                      |
| `disabled`           | The projection is installed and valid, but the persisted `web_ui_enabled` preference is off. |
| `invalid`            | The manifest or installed bundle failed validation, or the bundle root is missing.           |
| `plugin_not_running` | The plugin process is stopped, but installed metadata still carries the projection state.    |

### API And Console Surface

The web UI API uses the existing plugin namespace and these exact routes:

- `GET /api/plugins/:plugin/web-ui`
- `PATCH /api/plugins/:plugin/web-ui/enabled`
- `PATCH /api/plugins/:plugin/web-ui/primary-tab`
- `GET /api/plugins/:plugin/web-ui/config`
- `PATCH /api/plugins/:plugin/web-ui/config`
- `GET /api/plugins/:plugin/web-ui/assets/*asset`

The toggle route changes only the persisted `web_ui_enabled` projection
preference. It does not start, stop, or disable the plugin process.

The primary-tab route changes only the persisted `web_ui_primary_tab`
preference (`{ "enabled": bool }` in, the updated web UI state back). It is a
separate route from `web-ui/enabled` because the two preferences are
independent and separately host-owned: turning the web UI off should not
silently clear a saved primary-tab preference, and setting the preference does
nothing on its own unless the plugin's manifest also hints `placement =
"primary"` on a page (see "Primary Tab Placement" above).

Asset delivery is host-owned and same-origin. It serves only validated installed
bundle assets and only when the projection is `ready`. Console mounts use the
backend-provided `asset_base_url` from the web UI state; a ready state without
that URL is treated as a host error and no bundle code is imported.
Plugin assets are revalidated by the browser rather than cached as immutable,
because local reinstall and same-version development builds may replace them.

The config route is also host-owned and plugin-scoped. `GET` returns:

```json
{
  "plugin": "example",
  "settings": { "retention_days": 30 },
  "schema": { "plugin_name": "example" }
}
```

`PATCH` accepts a settings-only mutation:

```json
{
  "plugin": "example",
  "settings": { "retention_days": 45 },
  "unset": ["old_setting"]
}
```

The `plugin` field must match the mounted plugin when present. Mutations may
only touch plugin-owned `settings` keys; host-owned fields such as `enabled`,
`web_ui_enabled`, `web_ui_primary_tab`, `allow_peer_blocks`, `command`, `args`,
`url`, and `startup` are rejected.
Malformed requests return `400`; schema-invalid setting values return `422`;
successful mutations return the newly visible plugin config.

The console route is static TanStack routing, not dynamic route injection:

- `/plugins/$pluginName/$pageId`

Plugin routes do not become a new primary `AppTab` — the fixed `AppTab` union
(`network`, `reserves`, `logs`, `chat`, `configuration`) is unchanged. A ready
plugin with one declared page receives a direct auxiliary navigation item
labeled from its page manifest. When more than one plugin page is ready, the
console groups those entries under the auxiliary `Plugins` menu to protect
header space. A page whose manifest requests `placement = "primary"` and whose
plugin has the `web_ui_primary_tab` preference on instead renders alongside the
fixed tabs rather than joining the `AppTab` union (see "Primary Tab Placement"
above), using its manifest label (hidden below the `md` breakpoint, same as
the fixed tabs) and the same generic plugin icon as auxiliary placement — the
page manifest's own `icon` is not rendered in either placement; everything
else about it — the static route, the eligibility rules below — is unchanged.
Disabled, invalid, or stopped projections contribute no navigation item, in
either placement. The existing Configuration `Plugins` tab owns config-section
projection, and only ready config sections in the `integrations` projection
mount there.

The host draws a page header ("Plugin page", the page label and where it is
mounted from) above each plugin page. A page with its own title bar can set
`host_header = false` (`web_ui_page(...).host_header(false)`); the host then
draws no visible header, keeps the page label as its accessible heading, and
still names the plugin in the navigation.

A plugin can also put a small element next to the host's own data, outside its
pages. There are exactly two contribution slots:

| Slot | Where the host mounts it | What the host passes (`subject`) |
| --- | --- | --- |
| `chat_message` | under each finished assistant chat message | `messageId`, and when known `clientNonce`, `model`, `servedBy` |
| `logs_request` | in the Logs request inspector header | `requestId`, and when known `exchangeId` |

The host passes ids only, mounts nothing plugin-specific, and leaves the slot
empty when the projection is not ready or the bundle fails to load. What the
element shows (a note, a link to the plugin's own page) is the plugin's.

The console's Plugins panel shows installation status, the web UI toggle and
custom config sections. Declaring `config_schema` alone does not create form
controls. For an enabled web UI, a custom section can read plugin settings with
`GET /api/plugins/{name}/web-ui/config` and submit changes with `PATCH` to the
same path, for example `{"settings":{"retention_days":30}}`. The host validates
plugin settings against the schema and rejects changes to host-owned fields.
For plugins without a settings UI, edit the plugin settings in `config.toml`.

### Bundle Contract

Typed author bundles export `registerMeshPluginUi(host)` and return mount
handlers for pages and config sections.

- each mount handler returns an object with `unmount()`
- `unmount()` must tear down DOM content and detach host subscriptions
- read current plugin settings from `host.config.visible.settings`
- config sections use `host.config.requestMutation(...)`, not direct file writes
- configuration mutations require a local owner identity; initialize one with
  `mesh-llm auth init --no-passphrase` for an unencrypted development identity
- mutation errors reject the returned promise and are rendered by the host shell
- user-visible notices can be emitted with `host.notifications.show(...)`
- `host.network.fetchPlugin(path, init)` and `host.network.json(path, init)`
  accept plugin-relative API paths such as `http/items?limit=2`; origins,
  fragments, backslashes, and `.`/`..` path segments are rejected
- `host.network.json(...)` rejects non-2xx responses; use `fetchPlugin(...)`
  when the bundle needs to inspect a non-success status itself
- registrations must return a `pages` object, optional `configSections` and
  `contributions` objects, and `{ unmount() }` from every mounted handler; malformed results surface as
  host contract errors rather than failing later during cleanup
- the host imports bundle code only after the projection is ready, enabled,
  available, has a same-origin `asset_base_url`, and the requested page,
  section or contribution exists
- a contribution handler receives `{ element, host, contribution, subject }`;
  the host unmounts it and mounts it again when any id in `subject` changes,
  and it may mount once per chat message, so keep it small; every mount gets
  a fresh `element` that the host removes after `unmount()` or a failed mount,
  and a handler that resolves after its subject changed is unmounted at once
- ship browser-importable JavaScript; the host does not transpile TypeScript,
  JSX, CommonJS, or unresolved bare npm imports
- use the exemplar's self-contained `bundle/host-contract.d.ts` for author
  types; do not import private types from `mesh/crates/mesh-llm-ui`

Install multiple independent plugins in one command using catalog names,
GitHub `owner/repo` references, or GitHub URLs:

```bash
mesh-llm plugins install blackboard Mesh-LLM/metrics-plugin
```

A GitHub reference `Owner/<name>-plugin` installs plugin `<name>` from the
release asset `<name>-<tag>-<target>` for this platform; a repository without
the `-plugin` suffix installs under its own name. If the release assets use a
different plugin name (for example `Mesh-LLM/ln-payments-plugin` ships
`pay-lightning-<tag>-<target>`), that name is taken from the one versioned
asset for this release and platform.

Each reference uses the existing installer in order, including its permission
disclosures and existing-install handling. On the first failure, the command
exits unsuccessfully and names the failed reference; earlier successful installs
remain and later references are not attempted. This does not introduce plugin
dependencies or bundles. Each plugin keeps its own setup instructions.

For a pre-release or local package, exercise the real installer without a
GitHub release:

```bash
mesh-llm plugins install --archive ./cool-plugin-1.1.0-local.tar.gz \
  --name cool-plugin --version 1.1.0
```

`--archive` accepts `.tar.gz` or `.zip`, requires `--name`, and conflicts with
the positional catalog/GitHub reference. `--version` defaults to `dev`. Local
installs are replaced by reinstalling a rebuilt archive; `plugins update`
remains specific to GitHub release sources.

### Validation And Remediation

If the projection is `invalid` or assets are missing:

1. Check the packaged bundle root and the entry script paths in the manifest.
2. Remove remote URLs, absolute paths, and traversal segments.
3. Keep the bundle rooted under one directory and split files inside that root.
4. Confirm config sections either omit `parent_tab` or use `integrations`.
5. Reinstall or update the plugin package, then reload mesh-llm so the
   installed metadata is revalidated.

Invalid or missing web UI assets do not stop the plugin process or its
non-UI capabilities.

### Compatibility Guarantees

The web UI contract is additive and projection-only.

- older nodes can ignore unknown manifest fields
- `web_ui_enabled` stays independent from the plugin process `enabled` flag
- invalid, disabled, missing, and stopped web UIs remain visible in summary and
  API state
- disabling projection does not disable the plugin process

### Non-Goals

This contract does not include:

- iframe or sandbox isolation
- remote UI assets
- marketplace or discovery flow for plugin UIs
- RBAC specific to plugin web UIs
- a generic plugin event bus
- automatic form controls for each field in a plugin's configuration schema
- dynamic TanStack route mutation
- disabling the plugin process when web UI projection is turned off

## High-Level Model

The plugin system is projection-oriented at the DSL level and service-oriented at the runtime level.

Plugin authors think in terms of the host surfaces they contribute to:

- `mcp`
- `http`
- `inference`
- `provides`
- `mesh`
- `events`
- `web_ui`

The host runtime still executes native service invocations internally, but the author-facing DSL is organized by the surface the plugin contributes to.

This means:

- local MCP tools, resources, prompts, and completions live under `mcp`
- attached external MCP servers also live under `mcp`
- local HTTP routes live under `http`
- attached or plugin-hosted inference backends live under `inference`
- stable product capabilities live under `provides`

There is no separate top-level `services` section in the preferred DSL.

## GitHub Native Package Releases

Third-party plugins may be installed from GitHub repositories.

Supported install references:

```bash
mesh-llm plugins install https://github.com/mesh-llm/cool-plugin
mesh-llm plugins install mesh-llm/cool-plugin
mesh-llm plugins install mesh-llm/cool-plugin@1.1.0
mesh-llm plugins install https://github.com/mesh-llm/cool-plugin@1.1.0
```

If the reference omits a version, the installer resolves the latest compatible
GitHub release. If the reference includes `@<version>`, the installer resolves
that release or tag. Installers should accept both `1.1.0` and `v1.1.0` when
matching a versioned release.

Plugins are distributed as native binary archives. Unlike the main `mesh-llm`
runtime bundles, plugin archives do not carry GPU backend flavors. The release
asset name is selected only by plugin name, version, operating system, and CPU
architecture.

Versioned asset names use:

```text
<plugin-name>-<version>-<target-triple>.<archive-ext>
```

Stable alias asset names may also be published for latest-release installs:

```text
<plugin-name>-<target-triple>.<archive-ext>
```

For a plugin named `cool-plugin`, a `v1.1.0` release may publish:

```text
cool-plugin-v1.1.0-aarch64-apple-darwin.tar.gz
cool-plugin-v1.1.0-x86_64-apple-darwin.tar.gz
cool-plugin-v1.1.0-x86_64-unknown-linux-gnu.tar.gz
cool-plugin-v1.1.0-aarch64-unknown-linux-gnu.tar.gz
cool-plugin-v1.1.0-x86_64-pc-windows-msvc.zip
cool-plugin-v1.1.0-aarch64-pc-windows-msvc.zip
```

The installer should also tolerate the same names without a leading `v` in the
version segment when the release tag itself omits `v`:

```text
cool-plugin-1.1.0-aarch64-apple-darwin.tar.gz
```

Supported target triples:

| Platform            | Target triple               | Archive   |
| ------------------- | --------------------------- | --------- |
| macOS Apple Silicon | `aarch64-apple-darwin`      | `.tar.gz` |
| macOS Intel         | `x86_64-apple-darwin`       | `.tar.gz` |
| Linux x86_64        | `x86_64-unknown-linux-gnu`  | `.tar.gz` |
| Linux ARM64         | `aarch64-unknown-linux-gnu` | `.tar.gz` |
| Windows x86_64      | `x86_64-pc-windows-msvc`    | `.zip`    |
| Windows ARM64       | `aarch64-pc-windows-msvc`   | `.zip`    |

Archive contents should be rooted under one directory named after the plugin:

```text
cool-plugin/
  plugin.toml
  cool-plugin
  README.md
  LICENSE
  skills/
    cool-workflow/
      SKILL.md
```

On Windows, the executable should use `.exe`:

```text
cool-plugin/
  plugin.toml
  cool-plugin.exe
```

Only `plugin.toml` and the native executable are required. Documentation,
license files, and skill folders are optional but recommended when the plugin
has agent-facing workflows.

## Plugin Skills

Installed plugins may expose Agent Skills by shipping skill directories under
their extracted plugin root:

```text
cool-plugin/
  skills/
    cool-workflow/
      SKILL.md
      references/
      scripts/
      assets/
```

Each skill directory name must use the portable Agent Skills naming convention:
lowercase ASCII letters, numbers, and single hyphen separators. `SKILL.md`
should include `name` and `description` YAML frontmatter and should refer to
supporting files with paths relative to the skill directory. Avoid hard-coded
home directories, OS-specific absolute paths, and shell-specific commands unless
the skill documents the required platform in its `compatibility` field.

`mesh-llm skills install` copies plugin skills into detected agent skill
directories. `mesh-llm goose`, `mesh-llm pi`, `mesh-llm opencode`, and
`mesh-llm claude` also install available plugin skills for that launched agent
before starting the session. Existing user-owned skill directories are not
overwritten unless `--force` is passed to the explicit installer.

Current install targets:

| Agent       | Target                      |
| ----------- | --------------------------- |
| Goose       | `~/.agents/skills`          |
| Codex       | `~/.agents/skills`          |
| Pi          | `~/.pi/agent/skills`        |
| OpenCode    | `~/.config/opencode/skills` |
| Claude Code | `~/.claude/skills`          |

Install selection should follow this order:

1. Parse the owner, repository, and optional version from the install reference.
2. Resolve the requested GitHub release.
3. Detect the local target triple.
4. Prefer a versioned asset matching the release tag and local target triple.
5. Fall back to the stable alias for the same target triple.
6. Fail clearly if no compatible asset exists.

Installed plugin metadata should record:

- source repository
- installed version
- target triple
- downloaded asset name
- install path
- enabled or disabled state

The lifecycle commands operate on that metadata:

```bash
mesh-llm plugins update cool-plugin
mesh-llm plugins enable cool-plugin
mesh-llm plugins disable cool-plugin
mesh-llm plugins delete cool-plugin
```

`update` re-resolves the source repository, selects the newest compatible
release asset for the local target triple, and replaces the installed archive
only when a newer compatible version exists.

`enable` marks an installed plugin loadable by the host. `disable` keeps the
plugin installed but prevents host startup from launching it. `delete` removes
the installed archive, extracted files, and local plugin metadata.

## Plugin Sets

The catalog publishes named **plugin sets**: a name, a description, and a list
of catalog plugin names. `recommended` is the set setup and update offer; it
contains `capsules` today. Membership lives in the catalog, so adding or
removing a member needs no host rebuild, and installing a set installs its
current eligible members **once** — a later membership change never installs
or uninstalls anything on an existing machine. Sets grant no permissions and
never enable, disable, or update an installed plugin.

- `mesh-llm plugins sets list` — discover named sets. Read-only; needs no
  running node.
- `mesh-llm plugins sets show NAME` — membership, descriptions, resolved
  versions, and platform availability. Unavailable platforms and releases
  incompatible with the host display as unavailable.
- `mesh-llm plugins sets install NAME` — install the set's current missing
  members. Idempotent: already-installed members (whatever their state) are
  skipped, disabled state, settings, and data are preserved, and a partial
  failure reports every per-plugin result and exits nonzero.
- `mesh-llm setup` offers the `recommended` set in a pre-checked list when
  attended, and when unattended installs it (after printing it) the first
  time (when this plugin store has had no earlier offer or set install, which is per user; an offer made by an attended `update` counts), then only retries failures and announces new members; `--plugin-set NAME` selects any catalog set explicitly (and
  suppresses the prompt), and `--skip-plugin-install` skips optional
  installation. An
  optional install that fails never fails setup: it warns and shows the retry
  command.
- `mesh-llm update --plugin-set NAME` / `--skip-plugin-install` /
  `--no-interactive` carry the same choices on the host upgrade. Unattended
  runs install no optional plugins and never read input. When Windows must
  hand off to its host installer, an explicit `--plugin-set` is rejected before
  plugin repairs or host replacement. Update without that flag, then run
  `mesh-llm plugins sets install NAME` after the installer finishes.

Unknown set names report `Unknown plugin set 'missing'`, never an empty
success. The standalone set command fails; setup and update report optional
installation as incomplete while preserving their completed core result and
showing a retry command.

### Installed-plugin upgrade checks

Every path that replaces the host runs the same check and repairs on **every
installed plugin**, against the target host version, whatever its set
membership or origin (`mesh_llm_plugin_manager::upgrade_gate`):

- `mesh-llm update` checks before replacing the host.
- The automatic update at node start (`--auto-update`) checks after its other
  preflights and before replacing the host. A refusal keeps the running host,
  prints why, and the node starts on the version it has.
- The bootstrap scripts replace the host and then run `mesh-llm setup`, which
  checks against the host now installed, before the optional plugin phase. The
  host is already replaced, so a refusal is reported with the retry command
  (`mesh-llm update`) and setup continues.

| Installed plugin state | Attended upgrade | Unattended upgrade |
|---|---|---|
| Compatible, current | Keep version | Keep version |
| Incompatible, compatible release pinned | Automatically install the catalog-pinned release; explain why | Automatically install it; log why |
| Incompatible, no usable update | Report failed repair; do not activate the plugin | Same; never prompt |
| Compatibility unknown | Report unknown status and apply existing checks | Same |

Automatic repair stages and checks every required release, resolved from the
catalog entry, before replacing any package. If package placement fails, the installer
restores any packages already replaced in the batch. Repairs keep settings,
data, surface grants, and the current enabled state. A required repair that
cannot be made stops the managed upgrade before the new host is activated.
Compatible plugins stay at their installed versions: the catalog names no
release, so an upgrade neither knows nor advertises a newer one. Run
`mesh-llm plugins update NAME` to take the catalog-pinned release. If the catalog is unavailable, an upgrade
continues only when compatibility is established locally from what the
installed records retain; otherwise it stays unapplied with an explanation.
A node start never installs a missing set member; a plugin known to be
incompatible with the running host is not launched and reports the reason.

Compatibility metadata travels with the catalog entry and the packaged
`plugin.toml` (`min_host_version` /
`max_host_version`), and an install retains its effective bounds. An explicit
package bound takes precedence over the corresponding catalog bound; an
omitted package bound keeps the catalog declaration.
Missing metadata means **unknown**, not incompatible: legacy installs keep
running under the host's existing checks.

### Legacy default installations

Earlier MeshLLM releases bundled default plugins in `plugins/` beside the
host and installed them from a compiled-in pin list. That system is retired:
distributions carry no plugin archives, `plugins install-defaults` is a stub
that points at sets, and surviving default-managed records migrate to normal
managed records on first use — keeping their verified identity, settings,
data, enabled/disabled state, and exact surface grants (no silent grant
expansion). `--no-default-plugins` remains accepted as a deprecated alias of
`--skip-plugin-install`, and `MESH_LLM_NO_DEFAULT_PLUGINS=1` still skips
optional plugin installation; neither suppresses a required repair.

`capsules` keeps a signed record of each request this node serves, on
the node's own disk. By default it keeps SHA-256 digests of the request and
response, never their text; its default entry does not allow the OpenAI
exchange hook, so mesh-llm passes it no exchange text.
It makes no network calls unless the operator configures a witness URL.

## Hugging Face Plugin Catalog

`mesh-llm` uses a public Hugging Face Dataset as its plugin catalog
(`meshllm/plugin-catalog`, overridable with `MESH_LLM_PLUGIN_CATALOG_URL`).

The catalog is metadata only. It says which plugins exist, which repository
each one comes from, and which plugins belong to a named set. Native plugin
archives always come from the plugin's GitHub Releases.

### `plugins.jsonl`

The canonical plugin file is `plugins.jsonl`. Each line describes one plugin:

```json
{
  "name": "cool-plugin",
  "description": "Example plugin for mesh-llm.",
  "github_url": "https://github.com/mesh-llm/cool-plugin",
  "author_email": "dev@example.com",
  "author_name": "Mesh LLM",
  "version": "v0.1.0",
  "sha256": {
    "aarch64-apple-darwin": "9f2c…",
    "x86_64-unknown-linux-gnu": "41ab…"
  },
  "compatibility": { "min": "0.81.0" }
}
```

Required fields:

| Field          | Meaning                                                                                       |
| -------------- | --------------------------------------------------------------------------------------------- |
| `name`         | Unique plugin name. This should match the plugin manifest ID and GitHub release asset prefix. |
| `description`  | Short human-readable plugin description.                                                      |
| `github_url`   | GitHub repository URL used for install and update resolution.                                 |
| `author_email` | Plugin author or maintainer email.                                                            |
| `author_name`  | Plugin author or maintainer display name.                                                     |
| `version`      | The release tag an install takes. Hosts released before the catalog carried digests resolve by this tag alone, so it must name a published, stable release. |
| `sha256`       | The archive digest, lowercase hex, for each target triple the plugin publishes. The pinned platforms are the ones the entry publishes for: a platform with no digest resolves as unavailable in `plugins sets show` and setup's disclosure instead of failing at download. At least one platform must be pinned, and every key must be a triple the installer supports. |

Optional fields:

| Field | Meaning |
| --- | --- |
| `compatibility` | **Inclusive** `{"min": "0.81.0", "max": "0.90.0"}` bounds (either may be absent) declaring which MeshLLM host versions the plugin works with. `max: "0.90.0"` includes `0.90.0`, but excludes `0.90.1`. An install refuses a plugin that excludes the target host; upgrades retain the value with the installed record as `host_compatibility`. Absent means unknown, never incompatible. |

A catalog entry pins both the release and its bytes. A catalog install takes
the **pinned release tag** and verifies the archive for this platform against
the SHA-256 the entry pins before extracting it, refusing a mismatch. Whoever
controls the plugin repository can replace a release and the digest GitHub
reports for it, so GitHub's digest is only a cross-check and the catalog pin is
the authority. A new plugin version therefore reaches operators when the entry
names it: `version` and `sha256` change together, and `plugins update NAME`
takes the pinned release. `@version` on a catalog name is accepted only when it
is the pinned release. A reference that names no catalog entry (`owner/repo`, a
repository URL, or a local archive) has no pin to verify against; there GitHub's
reported digest is the only check.

### Plugin sets: `sets/`

Sets live in a `sets/` directory beside `plugins.jsonl`, one file per set, with
an index of the names:

```text
plugins.jsonl
sets/
  index.json        {"sets":["recommended"]}
  recommended.json  {"name":"recommended","description":"...","plugins":["capsules"]}
```

```json
{"name": "recommended", "description": "Plugins MeshLLM recommends for a new node.", "plugins": ["capsules", "openai-endpoint"]}
```

A host derives the index URL by replacing `plugins.jsonl` with
`sets/index.json`, then fetches `sets/<name>.json` for each listed name. Set
records never appear in `plugins.jsonl`, so hosts built before sets existed keep
parsing the plugin catalog they already know.

Set rules:

- the file name and the record's `name` must match: `sets/recommended.json`
  declares `"name": "recommended"`
- `name`, `description`, and `plugins` are required; set names use
  plugin-name characters and must be unique within the index
- `plugins` names catalog entries only (no nested sets), each unique, and every
  referenced name must exist in `plugins.jsonl`
- a set that cannot be fetched, parsed, or validated — or that names an unknown
  plugin — is dropped, never offered; it never fails the plugin catalog or a
  plugin install
- membership changes need no host rebuild, and installing a set installs its
  current missing members once: later membership changes never touch installed
  machines and never uninstall anything

Catalog rules:

- one plugin per JSONL line in `plugins.jsonl`
- `name` must be unique within the catalog
- unknown extra fields are ignored for forward compatibility
- catalog lookup never downloads native binaries from Hugging Face
- installing a catalog result uses its `github_url` and then follows the GitHub
  native package release flow

The public dataset's `recommended` set is what `mesh-llm setup` offers; it
initially carries `capsules` and `openai-endpoint`.

The CLI may resolve a bare plugin name through the catalog:

```bash
mesh-llm plugins install cool-plugin
```

Explicit GitHub references bypass catalog lookup:

```bash
mesh-llm plugins install mesh-llm/cool-plugin
mesh-llm plugins install https://github.com/mesh-llm/cool-plugin
```

## Core Principles

### 1. Bundled Plugins Are Allowed

Plugins shipped in this source tree may be auto-registered by the host.

That is acceptable coupling.

What is not acceptable is embedding one plugin's runtime behavior directly into core mesh logic. Core mesh transport and state should stay generic.

### 2. One Control Connection, Many Data Streams

Each plugin process has one long-lived control connection.

Use the control connection for:

- initialize / health / shutdown
- manifest registration
- small RPC-style requests
- mesh event delivery
- stream negotiation
- cancellation

Do not use the control connection for large uploads, downloads, or long-lived streaming responses.

For large or streaming payloads, the host and plugin negotiate a short-lived side stream.

### 3. MCP Is A Host Projection

`mesh-llm` is the MCP server.

Plugins do not need to implement MCP JSON-RPC directly. They declare MCP-facing services in the manifest, and the host `stapler` exposes them over MCP.

### 4. HTTP Is A Host Projection

`mesh-llm` owns the HTTP server.

Plugins may declare HTTP bindings, but they do not need to run an HTTP server themselves. The host `stapler` maps HTTP requests onto plugin operations and resources.

### 5. Capabilities Are Stable Product Contracts

When `mesh-llm` wants a stable product API such as `/api/objects`, core should depend on a named capability like `object-store.v1`, not on a specific plugin ID like `blobstore`.

## Architecture

### Control Session

There is one long-lived control session between host and plugin.

The control session is used for:

- plugin startup and manifest exchange
- health checks
- native service invocation requests and responses
- plugin-to-host notifications
- host-to-plugin mesh events
- opening and closing streams
- cancellation and error reporting

The control session should stay responsive even while the plugin is sending or receiving large payloads.

The native runtime contract is service-oriented, not MCP-oriented.

The host invokes services such as:

- operations
- prompts
- resources
- completions

MCP method names like `tools/call` and `prompts/get` are projection-layer concerns. They are not the preferred host/plugin runtime contract.

### Streams

Streams are short-lived negotiated channels for a single request, response, or transfer.

They are opened via the control session and then carry data independently.

Streams are used for:

- large HTTP request bodies
- large HTTP responses
- streaming uploads and downloads
- server-sent events or similar long-lived responses
- future bulk data flows between host and plugin

On Unix, streams map to short-lived Unix sockets.

On Windows, streams map to short-lived named pipes.

The protocol concept is `stream`, not `socket`, so the transport binding remains platform-specific.

### Why Streams Exist

The current single-socket framed-envelope design is vulnerable to head-of-line blocking. Even chunked transfer traffic still competes with health checks, tool calls, mesh events, and other control messages on the same queue.

This architecture avoids that by separating:

- control plane traffic
- bulk and streaming data traffic

## Manifest

On startup, a plugin returns a manifest that declares what it provides to the host.

Conceptually, the manifest contains:

- plugin identity and version
- provided capabilities
- plugin configuration schemas
- host-projected web UI pages and configuration sections
- MCP contributions
- HTTP contributions
- inference contributions
- any mesh channel and event subscription declarations the plugin needs

The manifest is the source of truth for host projections.

## Plugin Author Experience

The primary design goal is very low boilerplate.

For a working starting point, clone the [example plugin](https://github.com/Mesh-LLM/example-plugin): a minimal external plugin with the `plugin.toml` manifest, a `plugin!` declaration, a loopback HTTP surface with tests, and CI plus release workflows covering Linux, macOS and Windows on x86-64 and ARM64.

The preferred DSL is surface-first:

- `provides`
- `config`
- `web_ui`
- `mesh`
- `events`
- `mcp`
- `http`
- `inference`

Lifecycle hooks stay local to the plugin definition rather than becoming manifest items:

- `startup_policy`
- `health`
- `on_initialized`
- `on_channel_message`
- `on_mesh_event`

Each section is self-contained. If a plugin contributes something to a host surface, it is declared in the section for that surface.

The `plugin!` macro is order-sensitive. Declare `metadata`, optional
`startup_policy`, `provides`, `config`, `web_ui`, `mesh`, `events`, `mcp`,
`http`, `inference`, then lifecycle hooks. Omitted sections do not need empty
placeholders.

Example:

```rust
use mesh_llm_plugin::{
    capability, plugin_server_info, PluginMetadata,
    http::{get, post},
    inference::openai_http,
    mcp::{external_stdio, prompt, resource, tool},
    PluginStartupPolicy,
};

let plugin = mesh_llm_plugin::plugin! {
    metadata: PluginMetadata::new(
        "notes",
        "1.0.0",
        plugin_server_info(
            "notes",
            "1.0.0",
            "Notes",
            "Shared notes services",
            None::<String>,
        ),
    ),

    startup_policy: PluginStartupPolicy::PrivateMeshOnly,

    provides: [
        capability("notes.v1"),
        capability("search.v1"),
    ],

    mesh: [
        mesh_llm_plugin::mesh::channel("notes.v1"),
    ],

    events: [
        mesh_llm_plugin::events::peer_up(),
    ],

    mcp: [
        tool("search")
            .description("Search notes")
            .input::<SearchArgs>()
            .handle(search),

        resource("notes://latest")
            .name("Latest Notes")
            .handle(read_latest),

        prompt("summarize_notes")
            .description("Summarize recent notes")
            .handle(summarize_notes),

        external_stdio("filesystem", "npx")
            .arg("-y")
            .arg("@modelcontextprotocol/server-filesystem"),
    ],

    http: [
        get("/search")
            .description("Search notes")
            .input::<SearchArgs>()
            .handle(search),

        post("/notes")
            .description("Create a note")
            .input::<PostArgs>()
            .handle(post_note),
    ],

    inference: [
        openai_http("local-llm", "http://127.0.0.1:8080/v1")
            .managed_by_plugin(false),
    ],

    health: |_context| {
        Box::pin(async move { Ok("ok".to_string()) })
    },

    on_initialized: |context| {
        Box::pin(async move {
            context
                .send_json_channel(
                    "notes.v1",
                    String::new(),
                    "notes",
                    &NotesMessage::SyncRequest,
                )
                .await
        })
    },

    on_channel_message: |message, context| {
        Box::pin(async move {
            handle_notes_channel(message, context).await
        })
    },

    on_mesh_event: |event, context| {
        Box::pin(async move {
            handle_notes_mesh_event(event, context).await
        })
    },
};
```

In this model:

- `mcp` contains both local MCP contributions and attached external MCP servers
- `http` contains local HTTP contributions
- `inference` contains both attached external inference endpoints and plugin-hosted inference providers. A plugin's OpenAI chat models appear in the native SDK catalog. The provider admits local and peer QUIC calls before posting to the plugin's HTTP endpoint. Its regular health probe supplies SDK lane and context observations.
- `provides` declares stable capability contracts that core product routes can depend on
- `mesh` declares which mesh channels the plugin is allowed to receive and send
- `events` declares which mesh events the host may deliver to the plugin

Event delivery is allowlist-based:

- no `mesh` declaration means no channel delivery
- no `events` declaration means no mesh events
- plugins only receive the event kinds they explicitly declare

The host doesn't wait for a plugin that is slow to take its events. It queues them, and drops them when too many wait. Once the plugin takes events again, it gets `PEER_DOWN` for each peer it had heard of that is gone, with only `peer_id` set, and then `PEER_UP` for each peer the node knows, or `PEER_UPDATED` if it declares that and not `PEER_UP`. So a plugin can get `PEER_UP` for a peer it already knows, and may never hear of one that came and went in between.

The runtime and `stapler` handle:

- schema exposure
- MCP projection
- HTTP projection
- request validation
- stream negotiation
- transport details
- host-side routing and aggregation

Plugin authors should not manually implement:

- MCP `tools/list`
- MCP `tools/call`
- MCP `resources/read`
- HTTP routing
- control-plane socket negotiation

## Internal RPC Plugins

Most plugins should use `plugin!`.

Host-private plumbing services that need raw RPC methods rather than surfaced MCP, HTTP, or inference declarations should use `InternalRpcPluginBuilder`.

This is the escape hatch for internal-only services such as blobstore. It keeps raw host RPC separate from the normal manifest-driven plugin surface.

### Streaming

Streaming is explicit in the DSL.

For HTTP bindings, the preferred modifiers are:

- `.stream_request()`
- `.stream_response()`
- `.sse()`

These declare whether the request body, response body, or response format requires side-stream transport.

## External Endpoints

Plugins may register external services without proxying all traffic through the plugin process.

This is a control-plane declaration, not a request proxying requirement.

In practice:

- attached external MCP servers are declared in the `mcp` section
- attached or plugin-hosted inference backends are declared in the `inference` section

`mesh-llm` then talks to those services directly when appropriate.

This keeps heavy data-plane traffic out of plugin IPC.

### MCP Contributions

The `mcp` section may contain both:

- local MCP-facing items implemented by the plugin
- attached external MCP servers

Preferred external forms include:

- `external_stdio(...)`
- `external_http(...)`
- `external_tcp(...)`
- `external_unix_socket(...)`

External MCP names are namespaced as:

- `plugin_name.method`

### Inference Contributions

The `inference` section may contain both:

- attached external OpenAI-compatible endpoints
- plugin-hosted inference providers

Preferred forms include:

- `openai_http(...)` for attached external endpoints
- `provider(...)` for plugin-hosted backends

### Why Endpoint Registration Exists

Some services already speak a protocol that `mesh-llm` knows how to use directly.

Examples:

- a local OpenAI-compatible inference server
- an external MCP server reachable over stdio, streamable HTTP, Unix socket, named pipe, or TCP
- a plugin-hosted inference runtime such as an MLX-backed local server

In these cases, the plugin should remain the control-plane owner for:

- discovery
- lifecycle
- readiness
- availability

But `mesh-llm` should own the data plane when possible.

### Health And Availability

Endpoint health is separate from plugin health.

If an endpoint health check fails:

- the endpoint becomes unavailable
- the endpoint is removed from routing or aggregation
- the plugin remains loaded
- the plugin is not marked disabled
- the host keeps checking health

If health returns:

- the endpoint becomes available again automatically

This is important because a plugin may be healthy while its managed or discovered service is:

- starting
- restarting
- temporarily unhealthy
- reloading a model
- intentionally stopped

The host should treat plugin liveness and endpoint liveness as separate concerns.

### Recommended State Model

Conceptually, the system should track at least:

- plugin state
- endpoint state
- model or route availability

Suggested plugin states:

- `starting`
- `running`
- `degraded`
- `disconnected`
- `failed`

Suggested endpoint states:

- `unknown`
- `starting`
- `healthy`
- `unhealthy`
- `unavailable`

Suggested routed availability states:

- `advertised`
- `routable`
- `draining`
- `unavailable`

Routing decisions should depend on endpoint health, not just plugin process health.

## MCP

MCP is implemented by the host, not by individual plugins.

The plugin author marks which services should appear in MCP:

- `tool(...)`
- `resource(...)`
- `resource_template_service(...)`
- `prompt(...)`
- `completion(...)`

The host then synthesizes:

- `tools/list`
- `tools/call`
- `resources/list`
- `resources/read`
- `prompts/list`
- `prompts/get`
- completions where applicable

External MCP endpoints may also be aggregated into the host's MCP surface via the `endpoints:` declarations described above.

### MCP Naming

By default, tool, resource, and prompt names should be plugin-namespaced.

Examples:

- tool: `blackboard.feed`
- tool: `blackboard.post`
- resource: `blackboard://snapshot`
- prompt: `blackboard.status_brief`

Friendly aliases may be added for well-known plugins, but the canonical identity should remain namespaced to avoid collisions.

### MCP Streaming

MCP-facing operations may be:

- buffered
- streaming input
- streaming output
- streaming input and output

For streaming operations, the host uses negotiated side streams internally rather than pushing large data through the control connection.

## HTTP Bindings

Plugins may declare HTTP bindings as part of the manifest.

These bindings let a plugin feel native over HTTP without requiring custom host route code for each plugin.

### Default Mounting

Plugin-defined HTTP bindings should be mounted under a plugin-owned namespace by default.

Examples:

- `/api/plugins/blackboard/feed`
- `/api/plugins/blackboard/post`
- `/api/plugins/object-store/objects`

This avoids collisions and keeps plugin-specific APIs out of the top-level product namespace unless explicitly promoted.

### Promoted Product Routes

Some routes may become stable product APIs owned by `mesh-llm`, for example:

- `/api/objects`

These routes should be backed by named capabilities, not by hard-coded plugin IDs.

Example:

- top-level route: `/api/objects`
- required capability: `object-store.v1`
- provider plugin: whichever plugin the host resolves for that capability

This keeps product APIs stable while allowing the backing plugin to change.

### Documents under `/.well-known/`

Some protocols fix a path at a node's origin, so a reader that knows only the
origin can fetch a document. A plugin declares the `well_known.v1` capability and
a buffered `GET` binding whose path is `/.well-known/<name>`, a single segment.
The host serves it at that path as well as under the plugin's namespace, passes
no arguments, and returns the plugin's JSON unchanged as `application/json`. It
is served while the plugin is running: a lookup never starts a stopped one. The
process connected to the host must be the one the host launched, so a plugin
behind a script that starts a child process answers 502 here (its namespaced
route still works). If
two plugins claim one path, neither is served and the node logs a warning. A
plugin that fails, or gives no answer in 30 seconds, answers 502 without its
error text, which goes to the node's log. A plugin cannot be told to stop, so
at most eight of these calls run at once per plugin: one that has not answered
keeps its place until it answers or the plugin disconnects, and a reader who finds none
free also gets 502.

The host advertises `well_known.v1` among its capabilities; on an older host only
the namespaced route exists.

The path is served by the management API, which listens on loopback unless
`--listen-all` is set. To publish a document on a public origin, have a reverse
proxy forward only `/.well-known/` to it. Anyone who can reach the path gets the
document, so it must hold nothing private.

External endpoints do not automatically become HTTP routes. They are service registrations that the host may use for routing or aggregation according to their endpoint kind.

### Buffered vs Streamed HTTP

HTTP bindings may be declared as:

- buffered request / buffered response
- streamed request / buffered response
- buffered request / streamed response
- streamed request / streamed response

The host decides whether to keep the invocation on the control channel or negotiate a side stream based on the binding mode and payload size.

## Streams And Large Transfers

Large payloads must not ride the main control connection.

Instead, the control session negotiates a short-lived stream for the transfer.

Conceptual flow:

1. host sends `OpenStream`
2. plugin accepts
3. host and plugin establish a short-lived local stream
4. request or response bytes flow on that stream
5. either side may cancel
6. stream is torn down and cleaned up

This design supports:

- 10 GB uploads
- large downloads
- long-lived streaming responses
- future websocket-like or SSE-style responses

without blocking health checks or other control traffic.

## Suggested Control Messages

The exact wire format is still open, but the protocol should support concepts like:

- `Initialize`
- `InitializeResponse { manifest }`
- `Health`
- `Shutdown`
- `Invoke`
- `InvokeResult`
- `Notify`
- `MeshEvent`
- `OpenStream`
- `OpenStreamResult`
- `CancelStream`
- `StreamError`

The stream protocol itself may be raw bytes or lightly framed bytes, depending on the use case.

## Capabilities

Capabilities let core depend on behavior rather than on plugin names.

Examples:

- `object-store.v1`
- `mesh-blackboard.v1`
- `artifact-cache.v1`
- `model-catalog-provider.v1`

Capabilities are used when:

- core needs a stable product contract
- multiple plugins could satisfy the same role
- the host wants to promote a route into the top-level API

Capabilities are not required for every plugin. They are mainly for shared contracts that `mesh-llm` itself depends on.

Endpoint registration is related but distinct:

- capabilities express stable contracts that core may depend on
- endpoints express concrete service instances that the host can talk to directly

An endpoint may satisfy a capability, but the two ideas should remain separate in the design.

## Mesh Channels

Plugins may declare mesh channels for plugin-specific peer-to-peer coordination.

These should use the generic plugin mesh transport rather than dedicated core stream types for individual plugins.

Core should not embed plugin-specific wire protocols in the main mesh transport when the behavior can live behind the generic plugin channel mechanism.

### Local channels

A plugin may publish on a channel to the other plugins on its own node only, by
declaring it local (`mesh_llm_plugin::mesh::local_channel(name)`, which sets
`MeshChannelManifest.local`). The host then delivers that plugin's messages on
the channel to every other loaded plugin that declares the same channel, and
sends none to a peer: a bulk transfer on it is dropped and a mesh stream on it
is refused. A name a plugin declares both ways counts as local. A plugin that
has not finished initializing (the host has no manifest for it yet) or is
shutting down has no declared channels, so its messages are dropped, never
sent to peers.

A delivery's `source_peer_id` is `plugin:<plugin id>`, the plugin the host's
connection belongs to; `metadata_json` is delivered as published. The value is
neither the empty `source_peer_id` of the host's own broadcasts nor a peer id
(a mesh frame's `source_peer_id` must equal its authenticated sender), so a
peer cannot produce it. It is only the named plugin's claim: a receiver must
decide whether that plugin may publish on the channel before treating the
message as anything more, and must not accept it as a host event. A plugin
cannot publish as another: the host takes a message's plugin from its
connection, never from the envelope. A receiver declares the channel as usual
(`mesh::channel(name)`); a plugin that declares a channel local receives no
mesh stream on it.

The host advertises the `local_channels.v1` host capability. A host without it
would read the declaration as an ordinary mesh channel and send the messages to
peers, so the plugin runtime refuses to initialize a plugin whose manifest, as
returned from `initialize`, declares a local channel on such a host.

## Plugin Keys

A plugin that signs records can have its host announce the public key it signs
with, so peers' plugins can check what it signed without operators exchanging
keys by hand. The plugin sends a `PluginKeyRequest`
(`PluginContext::announce_plugin_key`) with a 32-byte Ed25519 public key; an
empty key withdraws it, and a later request replaces it. The host announces the
key under its own name for the plugin connection, never a name the plugin
claims, so one plugin cannot set another's key. Nothing is announced for a
plugin that does not ask.

The host binds the key to itself with its node key (an Ed25519 signature over a
domain-separated encoding of the node id, the plugin name and the key; see
`PluginKey` in `node.proto`) and carries it on its own gossip entry
(`PeerAnnouncement.plugin_keys`, at most 16). A node keeps a peer's plugin keys
only from that directly-connected peer's own entry, and only when the binding
verifies against that peer's node key, and drops them when that peer leaves;
plugin keys are not relayed. `GET
/api/plugin-keys` lists this node's announced keys and its peers' verified
ones, hex-encoded, by plugin name and full 64-hex endpoint id.

An empty key also makes the host sign a withdrawal of the key it announced
(`PluginKeyWithdrawal` in `node.proto`: plugin, the withdrawn key as `key_id`,
and the node's signature) and carry it on its own gossip entry
(`PeerAnnouncement.plugin_key_withdrawals`, at most 16, one per plugin) until
the plugin announces that same key again (a rotation to a different key keeps
it). A receiver keeps a peer's verified withdrawals, one per plugin, after that
peer leaves or restarts (for at most 256 peers, the longest-unrefreshed dropped
first), until the peer announces the withdrawn key again, withdraws another key
for that plugin, or is rejected. `GET /api/plugin-keys` lists them as `withdrawn_plugin_keys`
(this node's own) and `withdrawn_peers` (by peer id, plugin name to withdrawn
key), so a plugin that polls forgets a withdrawn key at its next poll even
when the host that withdrew it is offline and no longer listed under `peers`.

A published key tells peers that this node runs that plugin. The host
advertises the `plugin_keys.v1` host capability in its `InitializeRequest`;
against a host without it, `announce_plugin_key` fails at once. The example
`mesh/crates/mesh-llm-plugin/examples/plugin_key_demo.rs` announces a key on start.

## Peer Routing Blocks

An operator can tell their own node to stop routing to a peer: `POST
/api/peer-blocks` with `{ "peer": "<64-hex id>", "length": "seven_days" |
"until_undone" }`, undone with `POST /api/peer-blocks/unblock`, listed with `GET
/api/peer-blocks`. The routes are loopback-only. A block is local to this node:
it is never gossiped or shared. While it holds, the router, the any-host
fallback, consult-peer selection and split-serving stage selection skip that
peer, so a block also keeps a peer from being picked as a split stage that
would receive the user's content; local targets are never affected. The split
readiness report lists such a peer as a `blocked` exclusion rather than a
candidate.

A plugin may request the same change with a `PeerBlockRequest`
(`PluginContext::request_peer_block`), but only if the operator has opted that
plugin in:

```toml
[[plugin]]
name = "example"
allow_peer_blocks = true
```

Without it (the default) the host refuses the request and nothing changes. The
setting is read on every request, so turning it off takes effect at once;
blocks the plugin already holds stay until they lapse or the operator lifts
them. The host records the plugin as the requester (by the name the host knows
the plugin connection by) and stores the plugin's optional `reason_json`
without reading it. A plugin can re-block or undo only a block it requested,
so it can never take over or lift the operator's block or another plugin's;
the operator can change or undo any block. An opted-in plugin can block any
peer, including all of them; blocks stay local to this node and the operator
can lift them.

### Receipt evidence

When a receipt audit fails, the node keeps the evidence of the audited turn
(see [RECEIPTS.md](../RECEIPTS.md)), and `exchange_finished` names the file by
`receipt_evidence_digest`, the SHA-256 of its bytes. A plugin may fetch that
file with `PluginContext::request_receipt_evidence(digest, &mut out)`, so a
third party can recheck what the plugin recorded. The evidence holds the
audited turn's prompt token ids and activations, so the operator must opt that
plugin in, and installing a plugin never does:

```toml
[[plugin]]
name = "example"
allow_receipt_evidence = true
```

- The plugin must see the `receipt_evidence.v1` host capability; on an older
  host the call fails before anything is sent.
- The plugin binds a side stream (`bind_side_stream`) and names it in a
  `ReceiptEvidenceRequest`. The host connects, writes the file's bytes, closes
  the stream and then answers with the byte count. The SDK hashes the bytes as
  they arrive and returns an error unless they match the digest and the count.
  A file can be up to 384 MiB: write it to a file, not to memory.
- No path leaves the host. The host reads only files its evidence store
  named, found by the digest of their bytes, answers "not found" for a
  well-formed digest that was never kept or was already pruned, and refuses a
  malformed one (anything but 64 lowercase hex characters). The side stream
  must be a local Unix socket path. On Windows the host refuses named pipes for now (it cannot yet check the account of the pipe server), so the call fails there with that reason. The
  request also needs a plugin process the host authenticated by operating
  system credentials, and a connection has at most two requests open.
- Retention does not change: the node still keeps 64 files and 1 GiB, oldest
  removed first, so fetch right after the event.
- An `exchange_finished` without `receipt_evidence_digest` has nothing to
  fetch: a node with no usable state directory, a failed write or a strike returns no
  digest. A plugin must handle an absent digest. A failed write removes its
  partial file, but if that removal also fails the partial file stays on disk
  (the evidence directory is owner-only), so the operator should treat the
  directory as sensitive either way.
- The setting is read on every request and about every quarter second while
  one runs: turning it off aborts a transfer in flight. Turning it off takes
  effect once the config is applied to the running node (an owner-control
  config apply is live) or the node restarts; editing the file alone does not
  revoke access on a node that keeps running. A request also stops
  after 10 minutes, when the plugin stops reading for 30 seconds, or when the
  plugin disconnects. A plugin has one request at a time.
- A `{"refused_receipt": ...}` file is returned as stored;
  `skippy recheck-receipt --evidence` cannot read that form.
- The grant limits what the host API hands out. Plugins run as the node's
  operating-system account, so it is not a sandbox against a plugin that
  reads the state directory itself.

The host advertises the `peer_blocks.v1` host capability in its
`InitializeRequest`. Against a host without it, `request_peer_block` fails at
once with an "unsupported by host" error instead of waiting; every request is
also bounded by its own timeout.

Blocks are saved to `peer_blocks.json` in the identity state directory. Each
save writes a temporary file, syncs it, renames it over the old one, and syncs
the directory, so a crash leaves the old store or the new one. A missing file
is an empty store. If the file cannot be read, or cannot be decoded and then
cannot be set aside as `peer_blocks.json.corrupt-<ms>`, the node starts with no
blocks and saves nothing for the rest of the run, so the file is never
overwritten; `GET /api/peer-blocks` reports why as `not_saved`.

Every change is published once, as JSON, on the local channel
`routing.choice.v1` to the plugins that declare it:

```json
{ "change": "block", "peer": "<64-hex id>", "at_ms": 0, "until_ms": 0,
  "requested_by": "operator | plugin:<id>", "reason": {} }
```

`until_ms` and `reason` are omitted when absent. The host keeps no ranking, no
history of changes, and no shared lists.

## Peer Evidence

A plugin can make a node route inference only to providers whose evidence it
accepts, such as a payment bond. It declares
`mesh_llm_plugin::peer_evidence::peer_evidence_verifier(namespace, handler)` in
its manifest (`PluginManifest.peer_evidence_verifier`), and the host asks that
handler about each provider's evidence over the operation transport. A node
runs at most one verifier; it must start eagerly from an OS-authenticated
process, and a restart must declare the same namespace and handler.

The plugin publishes this node's own evidence with the `PublishPeerEvidence`
host request: `{"evidence": ...}` puts a JSON value of at most 1,024 encoded
bytes into the node's signed record under the declared namespace, and
`{"evidence": null}` stops publishing it. A request sent before the node is
ready fails and is not queued, so a plugin sends it again until it succeeds.
Withdrawing does not revoke: a peer that has not yet received the record
without the evidence may rely on it until its verdict expires.

While a verifier is loaded, the host takes third-party peer descriptions only
from origin-signed records sent by a provider it accepts, and relays, lists
and routes inference only to providers whose evidence the verifier currently
accepts. Pure clients need no verdict to use the mesh, but the host does not
relay them to other nodes, nor forward plugin frames they address to other
peers. Any peer may give the node its first mesh ID, but only a provider whose
evidence is accepted can move it to a lower one. This applies to the node's
own mesh: additional mesh memberships do not apply the verifier. Verification
runs in the background and routing reads cached verdicts.
If the verifier never initializes, the node runs without one, so no provider
is checked; once it has initialized, the node keeps enforcing its declaration,
even while the plugin restarts.

The host advertises the `peer_evidence.v1` host capability in its
`InitializeRequest`. The request and result types, deadlines and failure
handling are in the
[plugin contract](../../crates/mesh-llm-plugin/README.md#peer-evidence-verification),
and the host's enforcement in the
[host runtime README](../../crates/mesh-llm-host-runtime/README.md#provider-evidence).

## Status Contributions

A plugin can add a snapshot of its own to the node's `GET /api/status`, so
clients see it without querying a plugin endpoint. It declares
`mesh_llm_plugin::plugin_status::plugin_status(schema_version)` in its manifest
(`PluginManifest.plugin_status`), then publishes with
`PluginContext::publish_status(&data, fresh_for)`, from `on_initialized` or any
task holding an owned context. Each publication replaces the previous one;
`withdraw_status` removes it. The host shows the latest one under the name it
knows the plugin connection by, never a name the plugin claims, so one plugin
cannot overwrite another's contribution or a core field:

```json
"plugins": {
  "powermetrics": {
    "schema_version": 1,
    "state": "ready",
    "received_at_unix_ms": 1793404800000,
    "fresh_until_unix_ms": 1793404860000,
    "data": { "source": "macmon", "idle_watts": 8.2 }
  }
}
```

`data` is the plugin's, in version `schema_version` of its own schema. The rest
is the host's:

- `state` is `ready` until `fresh_until_unix_ms`, then `stale`. A snapshot asks
  for its freshness with `fresh_for`: 0 means 60 s, and the host keeps it
  between 1 s and 1 h. When the plugin connection that published it closes or
  fails, the snapshot stays, shown as `unavailable`, until a later connection
  publishes. When the plugin is disabled, removed or shut down, it goes.
- The timestamps say when the host last heard from the plugin. They say nothing
  about how old the plugin's own readings are: a plugin that publishes an old or
  missing sensor reading says so in `data`.

The host refuses a publication from a plugin whose manifest does not declare
`plugin_status`, from a connection that is no longer the plugin's current one,
`data_json` that is not a JSON object or is larger than 16 KiB, and a snapshot
sent less than 1 s after the previous one from the same connection. Refusals
come back as an error and change nothing; a withdrawal is always accepted. A
plugin may publish from `on_initialized`: a publication that arrives before the
host has read the plugin's manifest waits for it.

Reads serve the host's copy: `/api/status` never starts, restarts or calls a
plugin, so a hung plugin cannot slow it. Every accepted publication, and every
change of state, wakes `/api/events`, which sends the new status. Without any
contribution, `plugins` is omitted and the response is unchanged. It is
local to this node, like the rest of `/api/status`: nothing is gossiped.

The host advertises the `plugin_status.v1` host capability in its
`InitializeRequest`. Against a host without it, `publish_status` fails at once;
a plugin that cannot run without it declares `.required(true)` and then refuses
to initialize there. A plugin installed by the retired bundled-default system keeps its
declaration only when its retained legacy grants allow
`Surface::StatusContributions`.

## Local Inference Observation

A plugin can follow what this node executes, to measure it (energy per token,
for example) without sitting in the request path. It declares
`mesh_llm_plugin::inference_observation::inference_observation()` in its
manifest (`PluginManifest.inference_observation`), its operator opts it in:

```toml
[[plugin]]
name = "example"
allow_inference_observation = true
```

and it calls `PluginContext::subscribe_inference_observation()`, from
`on_initialized` or any task holding an owned context. Without the declaration
or the opt-in the host refuses the subscription and sends nothing. The setting
is read when the plugin subscribes. A plugin installed by the retired
bundled-default system keeps the declaration only if its retained legacy
grants allow `Surface::InferenceObservation`.

**What it covers.** The host composes an adapter into the lifecycle observer of
each local inference frontend, so the feed has what this node executes: local
API requests, and requests that arrived from peers, which the model-aware proxy
also serves on the local frontend. A request this node only forwards to a peer
never reaches one and never appears. Listing models and counting tokens are not
executions. Not covered: split worker stages that have no frontend, and
backends a plugin serves. A split's first stage reports the whole request,
although later stages run on peers.

**What it carries.** Activity and token counts only: never prompts, completion
text, headers, admission decisions or keys. Execution ids are host counters,
not request ids.

**The feed.** The subscription answers with a snapshot: `host_generation`
(random per host start), the `next_sequence` the following events start at,
the local models whose frontends are serving, and every execution in flight
(model, operation, streaming, start time, whether compute has finished). Then
batches follow, in order, at least once a second. Each event has a sequence
number one above the previous one, the host time it happened at (Unix
nanoseconds, from a clock that is monotonic within a host generation), and an
execution id:

- `started`: a model execution began, with its model, operation and whether it
  streams;
- `first_output`: a stream produced its first output;
- `compute_finished`: the backend finished computing. A streaming backend call
  returns when the stream opens, so for a stream this comes when the stream
  ends;
- `usage`: prompt, cached and completion tokens, at most once per execution;
- `ended`: completed, failed, cancelled, or dropped (the client went away),
  exactly once and last;
- `model_ready` / `model_unloaded`: a local model's first frontend started or
  its last one stopped.

A duplicate usage or terminal report from the frontend is not repeated, so no
work is counted twice. A long stream stays in flight, and in every snapshot,
until it ends: nothing expires for its age.

**Timing.** Event times are when the frontend reported the event, not when the
plugin received it. Each batch carries a `watermark`: every event at or before
it has been delivered, so a plugin can settle an interval that ends before the
watermark. The host stamps and queues each event under one lock and reads the
watermark under the same lock, so nothing older can arrive later. A plugin on
the same machine can compare the host clock with its own sensor clock through
the snapshot's `taken_at_unix_ns`.

**Loss.** The frontend's observer never waits on a plugin: it queues the event
and returns. Each subscriber has a bounded queue of 4,096 events. When a
subscriber falls that far behind, the host drops its queue and the next batch
carries `loss` (the first lost sequence and how many were lost) and `resync`, a
fresh snapshot listing what is still running, instead of events. The SDK holds
up to 1,024 batches for a plugin that reads slowly, then reports
`InferenceObservationItem::Overflowed`, and the plugin subscribes again. A plugin
never has to read a gap as idle time. When the plugin restarts, its new
connection subscribes again and gets a snapshot. A new `host_generation` means
the host restarted, and earlier sequences and ids no longer apply.

The host advertises the `local_inference_observation.v1` host capability.
Against a host without it, `subscribe_inference_observation` fails at once; a
plugin that cannot run without it declares `.required(true)` and refuses to
initialize there.

## Exclusive GPU Handoff

An inference plugin that needs the GPU to itself (an out-of-core streaming
engine on an 8 GB board, for example) can't share it with the native models
this node keeps loaded, and it can't unload them itself. The operator opts the
plugin in:

```toml
[[plugin]]
name = "example"
exclusive_gpu = true
```

Before the host forwards an inference request to this plugin, it waits for
in-flight requests on its on-demand native models to finish, unloads the ones
that are loaded, and keeps them from loading again until the plugin's response
has ended, streamed responses included. The setting applies without a restart.

**What it covers.** Only native models configured with
`lifecycle.load = "on_demand"`. Models loaded at startup, and models an owner
loaded by command, stay loaded. Requests that arrive from peers for this node's
plugin get the same handoff, because they enter through the same ingress, so
mesh traffic to the plugin can unload this node's native models as well.

**Waiting.** While one request to an `exclusive_gpu` plugin holds the handoff,
requests to any `exclusive_gpu` plugin on this node wait for it, and native
requests wait and then reload the model. A node without on-demand native models
has nothing to hand off, so its plugin requests don't wait for each other. The
handoff itself waits for native requests already running, a live transcription
session included, up to the 300-second limit: a plugin request still waiting
then gets HTTP 503 with the code `plugin_gpu_handoff_failed`. A native request
whose model was loaded when it arrived waits as long as the plugin response
runs; one that has to load the model gives up its local load after 300 seconds,
like any native load that times out, and is then routed like any other failed
load. A request the plugin's admission policy denies never starts a handoff.

**Disconnects.** A plugin request whose client resets the connection while it
waits is dropped without unloading anything. A client that closes the
connection normally can't be told apart from one that only closed its sending
side and still reads the answer, so that request goes ahead.

**Nested calls.** While a plugin holds a handoff, a nested
`PluginContext::infer` call that needs to load a local-only on-demand model
returns HTTP 503 with `plugin_gpu_handoff_failed`. Calls to unmanaged models
can still proceed. A nested call that needs another exclusive handoff can
wait until its timeout. A virtual model takes no handoff itself, so its nested
call into an `exclusive_gpu` plugin takes it as usual.

## What The Host Owns

The host is responsible for:

- launching plugins
- validating plugin identity
- keeping the control session alive
- stream negotiation and cleanup
- request validation
- HTTP mounting
- MCP exposure
- capability resolution
- route collision detection
- permissions and policy enforcement

## What Plugins Own

A plugin is responsible for:

- declaring its manifest
- implementing handlers
- handling its own local state
- reading and writing stream payloads when invoked
- implementing any plugin-specific business logic

## Non-Goals

The plugin system should not require each plugin to:

- run its own HTTP server
- run its own MCP server
- manually negotiate Unix socket paths in application code
- hard-code core route registration in `mesh-llm`

The plugin system should also avoid:

- top-level product APIs that are secretly bound to one plugin ID
- plugin-specific core mesh stream types when generic plugin channels are sufficient

## Open Questions

The following are intentionally left open for implementation design:

- exact control protocol message shapes
- exact stream framing format
- capability provider selection when multiple plugins implement the same capability
- whether promoted product routes are configured statically or negotiated dynamically
- how auth and policy rules are expressed for plugin-defined HTTP bindings
- how a future multi-bundle or isolated plugin UI version should be negotiated

## Architecture Baseline

- core mesh logic remains plugin-agnostic
- MCP and HTTP are first-class host projections
- product APIs depend on capabilities, not plugin IDs
- large data flows use negotiated side streams, not the control socket

## Operator-bound local operations (draft)

Hosts advertising `operation_bindings.v1` accept RPC method
`plugin/bound_operation`. The authenticated connection supplies caller identity;
RPC input cannot name another caller or choose an arbitrary provider. Manifest
inspection grants no authority. Authority comes from one of two grants:

- **Installed package.** `mesh-llm plugins install` grants a package the
  bindings its manifest declares (`operation_bindings`, naming a capability
  such as `storage.v1` rather than a provider) and the OpenAI-exchange hook it
  declares, after showing them in the install text. A capability binding
  resolves, on first use, to the single running plugin serving that
  capability; two candidates are refused until the operator names one. The
  resolved provider is pinned for the registry's lifetime and may be owned by
  only one binding (named or resolved). These package grants stand across
  owner config applies until a `[[plugin]]` entry for the caller names its
  own bindings or exchange grant (replacing them) or disables the plugin.
- **Owner config.** An explicit `[[plugin.operation_bindings]]` under the
  caller selects `name`, `provider`, `profile`, `setup_operation`,
  `setup_input_json`, and `operations`; `[plugin.openai_exchange]` grants the
  hook. Config-sourced grants are revoked when their entry is removed.

A request contains `binding`, optional `handle`, `operation`, and `input_json`.
Without a handle, operation and input must be empty: only the setup call
executes, with the operator-fixed `setup_payload`. A binding declared with
`setup_directory` is the exception: there the caller supplies an absolute base
directory, the host scopes it to `<base>/<provider>` and creates that directory
owner-only, so the caller chooses where the provider keeps its state while the
provider's identity stays hidden from it. Successful setup returns an opaque
handle tied to both runtime generations. Ordinary calls must use that handle and an allowlisted
operation; setup is excluded from the allowlist. Provider unavailability never
selects another process or starts/retries a provider. One configured binding
exclusively owns a provider process/profile. The consumer interprets the opaque
setup response and validates its domain identity before using the handle.

Responses distinguish `not_dispatched`, `responded` (including provider errors),
and `uncertain`. Once queued, missing replies are uncertain and calls are never
replayed. Queue and response share a 30-second deadline; timeout does not restart
the provider. Capacity is bounded to eight calls per connection and binding;
setup acquires exclusive capacity. Setup must be idempotent for the fixed payload
and may be re-issued after a failed or uncertain attempt. Dispatching setup
invalidates the previous handle; every successful setup mints a fresh handle.
An absent provider does not prevent startup. Explicit provider disable revokes
the binding; removing a provider entry takes effect on restart. Revocation and
enqueue are synchronized: revocation before enqueue is `not_dispatched`;
revocation after enqueue may be `uncertain`. Changed owner grants revoke old handles;
new grants require a process restart. A consumer plugin bound to a capability
provider is the composition this describes; it is not a production-readiness
claim. Exclusive provider ownership is the v1 binding behaviour; shared or
read-only providers are not part of this contract.

### Approving bound operations

An operator can require a plugin's approval before a bound operation is
dispatched, for example before a wallet pays an invoice:

```toml
[[plugin]]
name = "spending-rules"
approve_operations = ["wallet_pay", "wallet_pay_onchain"]
```

Before it dispatches a listed operation, whichever plugin asked for it, the
host calls the operation `approve_operation` on every plugin that lists it:

```json
{ "caller": "pay-lightning", "operation": "wallet_pay",
  "input_json": "<the input, as the provider would receive it>",
  "request_id": null, "exchange_id": null }
```

Each must reply `{"allow": true}`. Anything else refuses the call:
`{"allow": false, "reason": "…"}`, an error, an unreadable reply, no reply
within 10 seconds, or an approver that is crashed, failed to start, disabled or
not installed. The caller gets `not_dispatched` with a reason that starts
`approval refused: `, and the provider receives nothing. An approver is asked
once: a crash while it decides is a refusal. With no
`approve_operations` entry nothing changes. A name added by an owner-control
config apply applies at once, and disabling an approver that way refuses at
once; removing a name, or enabling the approver again, applies when the node
restarts. Editing `config.toml` by hand changes nothing on a running node, so
payments stay unchecked until it restarts.

List every operation that can pay: naming only `wallet_pay` leaves on-chain
payments unchecked. A name must be one that a configured `operation_bindings`
entry or an installed plugin's manifest lists, so set up the paying plugin's
binding before the rule. Otherwise the node does not start, or refuses the
config change, with an error that shows the name and the allowed ones: correct
the name or remove the entry, for example after uninstalling the paying plugin.
If the installed plugins can't be read, a name that no configured binding lists
is refused too, since it cannot be looked up. A config change that keeps a rule the node
already holds is not refused for that rule. The next start still needs the lookup, so
repair the install before restarting.

A listed name that no enabled binding sends checks nothing right now; the node
says so in its log, at start and after a config change, and in the approver's
plugin status.

`wallet_pay` carries the most the payment may cost. `wallet_pay_onchain` carries
only the amount sent, and the network fee is added on top, so an approver cannot
cap an on-chain payment's full cost.

The host checks bound operations only. It does not check the operator's own
calls to a plugin's tools, or a plugin that pays with a wallet of its own.

A caller names the request an operation belongs to with
`plugin/bound_operation_v2`, available when the host lists
`operation_approval.v1`:

```json
{ "request": { "binding": "wallet", "handle": "…", "operation": "wallet_pay",
               "input_json": "…" },
  "request_id": "…", "exchange_id": "…" }
```

Both ids are optional and are what the caller says; the host passes them to the
approvers and not to the provider. An approving plugin also declares the
manifest capability `operation_approval.v1`, so that a host which would not ask
it disables it instead of running it unasked.
