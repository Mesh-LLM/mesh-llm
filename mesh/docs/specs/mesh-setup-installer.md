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
- verify the unpacked `mesh-llm` executable can run (`--version`) before
  replacing an existing install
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
  accepts the core defaults, and because nobody is there to answer the plugin
  picker, setup installs the recommended plugin set (see below);
  `--skip-plugin-install` keeps it off.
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

After the core steps succeed and unless `--skip-plugin-install` is passed,
setup resolves one catalog snapshot's plugin set — `recommended` by default,
or the set named by `--plugin-set NAME` — against this platform and the host
version now installed. The offer is skipped without a prompt when the set is
absent, empty, or has no member installable here.

Setup prints a disclosure of the installable members — one line each, name and
description — and then:

- on a terminal with a usable picker, shows one check-list with every member
  kept, where space toggles a member and Enter installs the kept subset;
- on a terminal without one, says so and installs the set if the offer record is empty, then
  follows the offer record like an unattended run, because a terminal's limits
  are not a decline.

A run that is not attended — `--yes`, `--no-interactive`, or no terminal on
stdin and stderr — has nobody to ask, so it prints the same disclosure
(whose header names `--skip-plugin-install`) and installs the recommended set
without a picker. This is the case agents and scripts that follow `install.md`
are in. `--plugin-set` still selects another set, and `--skip-plugin-install`
or the legacy `MESH_LLM_NO_DEFAULT_PLUGINS` setting still installs nothing.
Setup and `mesh-llm update` record every offer in the plugin
store (`offered-plugins.json`). An attended run offers the set every time; Esc counts as the offer, but never changes a plugin already on record. An
unattended run installs every available member when a plugin
store has had no earlier offer or set install (the store is per user); afterwards it only retries a member whose install failed,
and announces a member the set gained later (or that gained a build for this
platform) with the command to install it. A plugin that was installed, already
present or unchecked is done, so an unattended run never puts back one the
operator removed (`--plugin-set` and `mesh-llm plugins sets install <name>` do,
and are recorded too). A terminal that cannot run the picker follows the same
record. Writers take an advisory lock beside the record, so overlapping setup or update runs do not lose each other's entries. A record that cannot be read stops the unattended install with a warning rather than
guessing, and is left as it is.
`mesh-llm update` is different: an unattended update installs nothing new.

An install is best-effort: it never fails core setup — a failure warns, shows
the retry command (`mesh-llm plugins sets install <name>`), and reports the
installation as incomplete in the summary. Installed members are left alone,
including disabled ones; the set installs only missing members. Bootstrap
reaches this flow exactly once, with no duplicate prompt.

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

Unless `--skip-plugin-install` is passed, setup offers a catalog plugin set,
`recommended` by default, and installs the members the operator keeps. Setup
introduces mesh-llm and runs the runtime steps first, then offers the plugins,
then asks about the background service; the service answer selects the store
the plugins install into, so the offer only collects a selection and the
install runs after that question. Before it reads the plugin catalog setup
prints which plugins it is about to install and how to skip them. An
interactive terminal shows one check-list where space toggles a plugin, Enter
installs the kept subset and Esc keeps none; a terminal that cannot run the
check-list says so and installs the set (when the offer record is empty; afterwards it follows
the offer record) rather than reporting a skip. A
run that is not attended (`--yes`, `--no-interactive`, or no terminal) prints
the same list and installs the available members when the offer record is empty (that plugin store has had no earlier offer or set install), then only
retries failures and announces new members; `--plugin-set` names a different
set. `--skip-plugin-install` omits only this step and leaves the
service question as it is.

The catalog, not the host, owns both the set membership and each plugin's
repository: membership changes need no mesh-llm release, and setup installs
whatever the catalog's `recommended` set names today. Each install takes the
release and archive the catalog entry pins, verifying the digest for this
platform before extracting it, so bytes the catalog has not pinned are never
installed.

A member the catalog lists no build for on this platform, or whose
`compatibility` bounds exclude this host, is unavailable: setup leaves it out
of the disclosure and warns that it was not installed. Recording does not
change what an attended run offers; an unattended run handles only what the
record allows. An already installed member is reported as installed and
skipped.

Plugin install is optional and never fails setup: an unreachable or slow
catalog (reads are bounded), a set or member the catalog no longer lists, or a
member that fails to install prints a warning and setup finishes. A failure a
retry can fix also prints the retry command `mesh-llm plugins sets install
<name>`. Each installed package's granted access is disclosed as it lands, as
for `plugins install`.

## Service Setup

Service setup is supported for:

- Linux systemd user units
- macOS launchd agents
- Windows per-user scheduled tasks

On Linux, the generated systemd user unit retries a failed `serve` after
5 seconds. If the CPU lacks a required feature, `serve` exits with code 78
by default and `RestartPreventExitStatus=78` stops retries. With
`--auto-update`, `serve` exits with code 1 for the same failure and systemd
retries. A missing library or an unreachable release catalog normally
leads to exit code 1 as well.

A newer release may support the CPU. Use the package manager for packaged
installs and `mesh-llm update` for release bundles. A nonblank build-time
`MESH_LLM_UPDATE_HINT` disables self-updates even with `--auto-update`.
Change or remove any incompatible `runtime.native_runtime.selection` pin
before restarting the service. An update preserves the pin.

Setup overwrites the unit with a plain `serve` command and immediately
restarts the service. This drops flags added directly to the unit, including
`--auto-update`.

- For a customized unit, add `RestartPreventExitStatus=78` under `[Service]`
  in the existing unit. Run `systemctl --user daemon-reload`, then
  `systemctl --user restart mesh-llm.service`.
- For an unmodified unit, run `mesh-llm setup --service --skip-runtime`.
  Without `--skip-runtime`, installation can fail before the service step
  if no runtime fits the CPU.

On macOS, launchd keeps restarting the node after exit 78.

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
and holds the node in a kill-on-close job. Each start of `serve` has a job of its
own as well, so nothing it left behind runs beside the next one. When `serve`
exits to update itself, the service host stays up for the update script, which
replaces the binary and runs the new version. The service host itself stays on the old version until the
task starts again. The node reads its TOML config and `invite.token` beside it.
Setup creates `%APPDATA%\mesh-llm\service.env`
owner-only, as on Linux and macOS, and the service host reads it when it
starts, resolving it as setup does: when `%APPDATA%` cannot be resolved, the
home `.config` directory, and the fallback is logged. Its `KEY=value` lines
go into the environment of `serve`, and `MESH_LLM_SERVE_ARGS` adds flags to
`serve`, since flags such as `--auto` have no variable. Values are literal:
no `%VAR%` expansion, no escapes, a `%NAME%` run refused and a stray `%`
passed through; a value that starts with a quote keeps what sits inside its
matching close, quotes of the other kind included. `MESH_LLM_SERVE_ARGS` is
split at whitespace outside quotes: a run in double or single quotes stays in
one argument without its quotes (`--model "C:\Program Files\m.gguf"`), `""`
is an empty argument, and backslashes are literal, so `"C:\models\"` ends at
its second quote. Quotes around the whole value are removed first when it
holds no other quote. A file that cannot be read, a line that is not an
assignment, or a quote left open in a value or in `MESH_LLM_SERVE_ARGS` stops
the service with the line number in the log, without quoting the line. When the user has no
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
removes setup-owned service helper files, removes the native-runtime cache,
removes the composed bundle files placed beside the executable
(`product-manifest.json`, `host-imports.json`, and `native-runtimes/`) while
leaving the install directory and unrelated files in place, and
then removes the executable. On Windows it first ends and deletes the per-user
scheduled task, so its service host does not restart the node being stopped,
then removes the task definition and the service logs. It preserves `~/.mesh-llm` by default so keys,
identity, and user configuration are not deleted accidentally.

The command removes only known setup-owned service files. If the setup service
configuration directory contains unrelated files, uninstall leaves that
directory in place and reports a warning instead of recursively deleting it.
