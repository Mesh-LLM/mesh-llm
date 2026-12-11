# Managed provider models

Select a plugin that implements managed models under `[[models]]` to configure
its models alongside built-in models. Mesh sends each plugin only the selections
naming that provider, skips those entries during native Skippy startup, and
supplies an asset service that uses the host's Hugging Face credentials and
shared cache.

This schema example is for provider implementers. `example-ocr` represents a
provider that implements managed models and defines the options shown below;
it is not an ONNX installation recipe. Use the model IDs, variants and options
documented by the provider you install.

```toml
[[plugin]]
name = "example-ocr"
command = "/absolute/path/to/example-ocr"

[[models]]
model = "example-org/document-ocr@v1"
provider = "example-ocr"
variant = "fp32"

[models.options]
threads = 4
math = false

[models.request_defaults]
dpi = 200
max_pages = 100

[models.lifecycle]
load = "on_demand"
idle_timeout_secs = 300
prefetch = true
```

The provider validates `variant`, `options` and `request_defaults` against its
implemented adapters. Built-in hardware, context and speculative-decoding
controls are rejected on provider entries. Native model defaults do not flow
into provider configuration. A missing or disabled provider fails resolution
instead of silently loading the model through Skippy.

## Asset acquisition

The Rust SDK exposes the typed selections through
`mesh_llm_plugin::models::configured_models_from_env()`. The host sets
`MESH_LLM_PLUGIN_MODELS` on the plugin process; operators configure `[[models]]`
rather than setting that environment variable themselves.

A provider declares an `AssetPlan` containing the model ID, repository,
revision and exact relative file list, then calls
`context.prepare_model_assets(&plan).await`. The SDK checks the optional
`model_assets.v1` host capability before sending the request. The host verifies
that the model belongs to that plugin and that the requested repository and
revision match its configured source. It rejects empty, duplicate or unsafe
asset paths.

The host downloads only the named files. It resolves the first file to an
immutable snapshot and uses that revision for the rest of the bundle, keeping
ONNX graphs beside external tensor data. `HF_HUB_OFFLINE=1` permits cached files
only; a missing asset is an error.

An operator can instead provide a complete local bundle:

```toml
[models.source]
local_dir = "models/ocr"
```

Relative paths resolve beside the Mesh configuration file. Local bundles must
contain every planned file and cannot escape their directory through symlinks.
`local_dir` cannot be combined with remote `repo` or `revision` overrides.
Remote source overrides select compatible assets; they do not change the
adapter selected by the configured model ID.

## Loading and discovery

Mesh passes the typed lifecycle policy to the provider. The provider implements
session loading, request leases and idle eviction; the host supplies configuration,
assets and routing, rather than holding the inference engine itself.

For a provider implementing this policy, `load = "startup"` requests eager
loading and `load = "on_demand"` requests loading on the first request.
`prefetch = true` requests asset preparation ahead of an on-demand load. An
`idle_timeout_secs` of zero disables idle eviction; a positive timeout releases
an idle engine while retaining its cached assets. The provider must keep queued
and active requests leased to prevent eviction. These behaviors require a
provider implementation; passing the settings does not create session management
inside a plugin.

The provider's `GET /v1/models` inventory includes `workload_class` and
`availability` per model, and may state `parameter_count_b` (total parameters in
billions), which Mesh advertises as the model's size. `loadable`, `ready` and `busy` entries remain eligible
for routing, partitioned by each registered task protocol. Unloaded therefore
does not mean undiscoverable. Mesh's public `/v1/models` remains a chat-compatible
listing and excludes these task-only entries.

See [the task contracts](document-ocr.md) for protocol labels and HTTP paths.
Register a separate endpoint binding for each supported protocol; matching a
model ID alone never grants another task's capabilities.

## ONNX OCR configuration

The [ONNX OCR provider](https://github.com/Mesh-LLM/onnx-plugin) currently accepts
a local Indra model directory through `--model-dir` and loads its sessions at
startup. It does not consume `[[models]]`, use Mesh's asset service or implement
the managed lifecycle above. For a locally built, host-compatible executable,
configure its inputs directly:

```toml
[[plugin]]
name = "onnx-ocr"
command = "/absolute/path/to/mesh-onnx-ocr"
args = ["--model-dir", "/absolute/path/to/indra-ocr-v1.1.0"]
```

The provider's README specifies the Indra files and native runtime dependencies.
Image input needs no Pdfium; PDF input also requires a matching platform library
passed with `--pdfium-library`. Verify that the provider revision implements the
[current OCR HTTP contract](document-ocr.md) before using it with Mesh. This
configuration does not imply a published binary is available.
