# Mesh Setup Installer

This spec defines the v1 install and setup boundary for Mesh LLM.

## User Flow

The public install flow is two-stage:

```sh
curl -fsSL https://meshllm.cloud/install.sh | bash
mesh-llm setup
```

On Windows:

```powershell
irm https://meshllm.cloud/install.ps1 | iex
mesh-llm.exe setup
```

The bootstrap scripts may run setup automatically when attached to an
interactive terminal. In non-interactive contexts they print the exact setup
command instead.

## Bootstrap Scripts

`install.sh` and `install.ps1` own only first-stage product installation:

- parse minimal bootstrap flags
- detect the host platform and architecture
- download the matching release archive
- verify checksum sidecars when available
- warn and continue when a `.sha256` checksum sidecar is missing by default;
  fail closed only when `MESH_LLM_REQUIRE_CHECKSUM=1` is set
- require the product-v2 manifest and selected `native-runtimes/` tree
- install the `mesh-llm` executable, product manifests, and adjacent runtime
  tree into the selected product directory
- update or print PATH guidance
- run or print `mesh-llm setup`

They select the published archive flavor for the detected platform, but must
not reimplement runtime candidate scoring, copy backend libraries beside the
host, install the bundled runtime into the user cache, prune cached runtimes,
own service setup, interpret doctor/readiness, or mutate GitHub accounts.

Legacy script service/runtime flags may emit compatibility warnings or forward
direct setup flags, but they must not reintroduce shell or PowerShell-owned
runtime or service policy.

## Setup Command

`mesh-llm setup` owns machine setup after the executable exists. CLI parsing
lives in `mesh/crates/mesh-llm-cli`, binary dispatch in `mesh/crates/mesh-llm`, and setup
orchestration in `mesh/crates/mesh-llm-commands`.

Supported flags:

- `--yes`: accept recommended core setup defaults without prompting. This
  accepts the core defaults only: it does not opt in to optional plugins.
- `--no-interactive`: never prompt; use non-interactive defaults.
- `--plugin-set NAME`: explicitly install this catalog plugin set, skipping
  the recommendation prompt. Conflicts with `--skip-plugin-install`.
- `--skip-plugin-install`: skip optional plugin installation and its prompt.
  `--no-default-plugins` is kept as a deprecated alias, and the legacy
  `MESH_LLM_NO_DEFAULT_PLUGINS=1` setting is honored as an installation-skip
  default.
- `--service`: request background service setup where supported.
- `--no-service`: skip background service setup.
- `--skip-runtime`: skip native-runtime install and prune.
- `--skip-plugin-install`: skip installing the default plugins.
- `--verbose`: print detailed setup paths, commands, log locations, and
  status. Default setup output is concise and formatted for interactive use.

### Installed-plugin check

Bootstrap replaces the host before setup runs, so setup owes installed plugins
the same compatibility check and repairs `mesh-llm update` runs, against the
host now installed. It runs after the core steps and before the optional
plugin phase, on every setup, whatever the plugin flags. Because the host is
already replaced, a refusal warns and shows the retry command
(`mesh-llm update`) and never fails core setup.

### Optional plugin set offer

After the core steps succeed, and only when prompts are visible, setup offers
the catalog's `recommended` plugin set, defaulting to No. The offer shows the
set's members and their resolvable versions and is skipped without a prompt
when the set is absent or empty. An accepted or explicitly selected
installation is best-effort: it never fails core setup — a failure warns,
shows the retry command (`mesh-llm plugins sets install recommended`), and
reports the installation as incomplete in the summary. Bootstrap reaches this
flow exactly once, with no duplicate prompt.

Unsupported in v1:

- `--skip-doctor`
- setup-owned doctor/readiness flow
- a machine-level Windows service (the Windows service is per-user)
- startup model, public/private mesh, or telemetry prompts
- a separate installer binary

## Runtime Setup

Unless `--skip-runtime` is passed, setup installs the recommended or configured
native runtime and then prunes inactive runtime artifacts.

Runtime selection must reuse `skippy-runtime-install` and the existing
`runtime_native` resolver/config-selection plumbing. Setup and scripts must not
duplicate native runtime candidate scoring or hardware detection.

Runtime install failure is a core setup failure. Runtime prune failure after a
successful install is reported as a warning because the installed runtime is
usable.

## Plugin Setup

Unless `--skip-plugin-install` is passed, setup offers the default plugins,
today `capsules` and `openai-endpoint`, and installs the ones the operator
keeps. Setup introduces mesh-llm and runs the runtime steps first, then offers
the plugins, then asks about the background service; the service answer selects
the store the plugins install into, so the offer only collects a selection and
the install runs after that question. Before it reads the plugin catalog setup
prints which plugins it is about to install and how to skip them. An interactive
terminal shows one check-list where space toggles a plugin, Enter installs the
checked ones and Esc keeps none; checked rows install in disclosure order.
`--yes`, `--no-interactive` and a run with no usable terminal install the full
list after the same disclosure, and a terminal that cannot run the check-list
says so instead of reporting a skip. `--skip-plugin-install` omits only this
step and leaves the service question as it is. The list is compiled into
mesh-llm together with the GitHub repository each plugin comes from
(`Mesh-LLM/capsules`, `Mesh-LLM/openai-endpoint-plugin`). The plugin catalog
supplies only each plugin's pinned release version and checksums; a catalog
entry that points a default plugin at another repository is refused, so write
access to the catalog does not decide which code setup installs.

Each default plugin is offered once per plugin store (recorded in that store,
`MESH_LLM_PLUGIN_DIR` or by default `~/.mesh-llm/plugins`, as
`offered-plugins.json`). A plugin counts as offered once it is installed,
already present, or has no release for this platform. A plugin that failed, and
a catalog that could not be read, are not recorded and are tried again by the
next setup run. Setup runs after the runtime and before the service, so a node
the service starts finds the plugins. A plugin the operator removed is not
reinstalled by later setup runs; a plugin a later release adds to the list is
offered once. The offer is decided across the stores this run might install
into, the invoking store and, when a service may be installed, the service's
store: a plugin one store already recorded is still offered while the other has
not seen it, and a plugin both already recorded stays out, so a removal is never
taken back.

When setup also installs the service on Linux or macOS, the store is the one
that service reads: `MESH_LLM_PLUGIN_DIR` from its `service.env` (a relative
value under the home directory, where the service starts), otherwise the
default store, not the invoking shell's. systemd reads `$`
literally while the macOS runner's bash expands it, so a value with variables,
a leading `~`, backslashes, mixed quoting or other shell syntax is reported as
a plugin warning rather than guessed, and the retry command names the
service's store with `MESH_LLM_PLUGIN_DIR=`.

A plugin someone else installs while setup downloads it is kept as they
installed it: every plugin store write (install, enable, disable, delete and
the offer record) takes the store's write lock, and a default plugin is placed
only if it is still missing and not yet offered under that lock. The offer is
recorded in the same lock hold as the install, so a plugin that landed before a
timeout stays recorded and is not reinstalled after the operator removes it.
Concurrent setup runs merge their offer records, so neither takes back what the
other recorded. A record that cannot be parsed counts as none, so the next setup offers
the plugins again; one that cannot be read at all ends the plugin step with a
warning.

Each default plugin carries the oldest release setup installs (`capsules`:
v0.1.26, `openai-endpoint`: v0.3.0). Capsules v0.1.24 and v0.1.25 send signed
checkpoints to Action State's hosted witness unless the operator turns that off,
and setup installs without asking, so capsules' warning states that reason; a
plugin with nothing plugin-specific to say states its floor alone, so one
plugin's reason is never lent to another. A catalog that pins an older release
(or a version that is not plain dotted numbers) installs nothing: setup warns
that the plugin was not installed, does not record it as offered, and installs
it on a later run once the catalog pins a newer release. Setup never edits the
plugin's settings. A direct `plugins install capsules` keeps the plugin's own
default.

Plugin install is optional and never fails setup: an unreachable or slow
catalog (reads are bounded), a plugin the catalog does not list or points at
another repository, or one that fails to install prints a warning and setup
finishes. A failure that a retry can fix also prints the retry command
`mesh-llm plugins install <name>`; a catalog entry setup refused (it points at
another repository) is fixed in the catalog and setup rerun, never by an
explicit install, which would trust the same entry; a plugin
with no release for this platform prints a warning only. A plugin that is already
installed is left alone, including a disabled one. Each installed package's
granted access is disclosed as it lands, as for `plugins install`.

## Service Setup

Service setup is supported for:

- Linux systemd user units
- macOS launchd agents
- Windows per-user scheduled tasks

On Windows, setup registers a scheduled task named `mesh-llm` for the current
user: a logon trigger, an interactive token, least privilege, and no elevation.
The task runs `conhost.exe --headless` from the binary's directory with the
hidden `mesh-llm service-host` subcommand, so no console window shows, at task
priority 4, which gives the node the CPU, I/O and memory priority of a `serve`
started from a terminal (the default, 7, would run it below normal). The
service host runs `mesh-llm serve` with its output copied into
`%LOCALAPPDATA%\mesh-llm\logs\service.log`, restarts it after a failure,
including a start that fails, with an exponential backoff (5 seconds, doubling,
five restarts in a row, counted afresh after ten minutes of running), and stops
it when the task ends. The log moves to `service.previous.log` at each start
and once it would pass 10 MiB, so the two stay under 20 MiB. Ending a
task only ends its own process, so the service host watches that console host
and holds the node in a kill-on-close job. The node reads its TOML config and
`invite.token` beside it; Windows has no `service.env`. When the user has no
desktop session, as when setup runs over SSH, the task cannot start until the
next logon; setup reads the task's last result and reports that, instead of
reporting a start that did not happen.

Interactive setup prompts for service installation and defaults to Yes.
`--yes` accepts service setup unless `--no-service` is also present.
Non-interactive setup prints service opt-in guidance unless `--service` is
explicitly supplied.

When service setup is requested or accepted, service installation, enablement,
and startup failures are core setup failures. Setup must not silently escalate
privileges; it writes per-user service files and surfaces permission or command
failures.

## GitHub Star Prompt

After successful core setup, an interactive setup may offer to star
`Mesh-LLM/mesh-llm` using the already-authenticated GitHub CLI account.

Eligibility:

- `gh` is on PATH
- `gh api --hostname github.com /user --silent` succeeds using the account selected by `gh`
- the authenticated viewer has not already starred the repo
- a visible interactive prompt is shown

The prompt defaults to Yes:

```text
Star Mesh-LLM/mesh-llm on GitHub? [Y/n]
```

`--yes`, `--no-interactive`, hidden prompts, missing `gh`, unauthenticated
`gh`, eligibility-check failures, already-starred state, and star-request
failures must not fail core setup. No hidden account mutation is allowed:
starring only happens after the visible prompt is accepted.

## Final Summary

Default setup output must provide a concise formatted completion summary. The
summary must separate:

- runtime installed, skipped, or installed-with-prune-warning
- service installed, skipped, guidance-only, or failed
- GitHub star completed, already present, or non-fatally failed when those
  outcomes occur

Detailed paths, generated service commands, log commands, and follow-up
diagnostic status, including exact GitHub skip reasons, belong behind
`--verbose`.

`mesh-llm doctor` remains a separate troubleshooting command and is not part of
normal setup.

## Uninstall Command

`mesh-llm uninstall` owns automated cleanup after the executable has been
installed. It is intentionally implemented in Rust, not in the bootstrap
scripts, so it can reuse the same platform path decisions as setup and remove
the running binary last.

Supported flags:

- `--yes`: run without confirmation.
- `--dry-run`: print the planned cleanup without changing the machine.
- `--json`: print dry-run plans and outcomes as JSON.
- `--verbose`: print detailed cleanup steps and removed paths. Default text
  output is concise and formatted for interactive use.
- `--keep-cache`: preserve downloaded native runtimes.
- `--keep-service-files`: preserve setup-owned service helper files.
- `--purge-config`: remove `~/.mesh-llm` configuration and identity data.
- `--keep-config`: explicitly preserve configuration and identity data.
  `--purge-config` and `--keep-config` are mutually exclusive; CLI parsing must
  reject invocations that provide both flags.
- `--binary-path <PATH>`: remove a specific executable path.

Default uninstall behavior stops tracked `mesh-llm` processes, disables and
removes the per-user Linux systemd unit or macOS launchd agent when present,
removes setup-owned service helper files, removes the native-runtime cache, and
then removes the executable. On Windows it first ends and deletes the per-user
scheduled task, so its service host does not restart the node being stopped,
then removes the task definition and the service logs. It preserves `~/.mesh-llm` by default so keys,
identity, and user configuration are not deleted accidentally.

The command removes only known setup-owned service files. If the setup service
configuration directory contains unrelated files, uninstall leaves that
directory in place and reports a warning instead of recursively deleting it.
