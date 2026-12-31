# React plugin UI starter

Build a React page and a Configuration → Plugins section using the
[same example plugin](../README.md). In your own project, start with the files
in this directory and copy the public [host declarations](../bundle/host-contract.d.ts)
alongside them. Adjust their import path and match the registration keys to the
IDs in your plugin manifest.

## Build and install

From the MeshLLM checkout root, with Node.js 24 or newer and pnpm 10 or newer:

```bash
EXEMPLAR=mesh/docs/plugins/exemplars/web-ui
pnpm --dir "$EXEMPLAR/react" install --frozen-lockfile
pnpm --dir "$EXEMPLAR/react" build
PLUGIN_UI_ENTRY="$EXEMPLAR/react/dist/register-mesh-plugin-ui.js"
```

The build produces a browser ES module with React and React DOM included. In
the same shell, follow the [archive install steps](../README.md#build-package-and-install-locally)
to package `PLUGIN_UI_ENTRY` as `bundle/register-mesh-plugin-ui.js`. Open **Exemplar Notes**,
add a sample note, and [change the retention setting](../README.md#persisted-setting-reproduction).
Disable the projection and confirm the [MCP tool still responds](../README.md#run-and-verify).
To switch back to the plain JavaScript example, unset `PLUGIN_UI_ENTRY`,
repackage and reinstall the archive, and restart the example node.

## Extend the example

- **Page and settings section.** Export `registerMeshPluginUi`, then map the
  manifest IDs `overview` and `page-actions` to mount functions. Each mount gets
  its own React root and calls `root.unmount()` when the host removes it.
- **Theme and settings.** The sample styles its own elements with
  `host.appearance.tokens` and reads `host.config.visible.settings`. Use the
  [plugin settings API](../README.md#persisted-setting-reproduction) to save `retention_days`.
- **A request-inspector contribution.** Declare a `logs_request` contribution
  in your manifest and register a mount under the same ID in `contributions`.
  The host passes `requestId` and, when available, `exchangeId`. For a shipped
  example, see [how Capsules registers and mounts its Evidence link](https://github.com/Mesh-LLM/capsules-plugin/blob/v0.1.4/web-ui/src/register-mesh-plugin-ui.tsx)
  and [how it looks up the record](https://github.com/Mesh-LLM/capsules-plugin/blob/v0.1.4/web-ui/src/features/capsules/contributions/EvidenceChip.tsx).

MeshLLM imports the finished bundle into the console origin. Install bundles
from publishers you trust. When adding styles, scope them to the elements you
mount so they do not affect the console or other plugins.
