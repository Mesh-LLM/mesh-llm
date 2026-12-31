# Testing mesh-llm

## Local inspection

### Process-environment mutation contract

Rust 2024 makes `std::env::set_var` and `std::env::remove_var` unsafe on
platforms where another thread could read the process environment. Tests that
need an environment override therefore follow one contract across the
workspace:

- mark the owning test `#[serial]` (from `serial_test`);
- snapshot and restore each key with a semantically owned guard/helper in that
  crate; and
- keep a `// SAFETY:` comment beside every mutation explaining the serialized
  scope.

Keep the guard in the crate that owns the test. Review the guard, the
serialization boundary and the safety comment together. Build scripts run
in their own processes.

### 0. Inspect local GPUs

```bash
mesh-llm gpus
mesh-llm gpus --json | jq .
mesh-llm gpus detect --json | jq .
```

- Prints local runtime-selectable GPU entries with stable IDs, backend devices, VRAM, unified-memory status, and cached bandwidth when a fingerprint is available
- In the shipped Skippy-enabled binary, platform tools alone are not enough: if the embedded backend does not enumerate a GPU, the node should report CPU-only rather than advertising probe-visible GPU capacity
- `--json` emits machine-readable inventory and benchmark payloads suitable for automation

### 0-sim. Synthetic runtime and virtual hardware personas (no Skippy / weights required)

On macOS or Linux, use the synthetic runtime for fast local verification of hardware tiers, capacity budgets, multi-node QUIC routing, OpenAI tool-calling/streaming, and fault injection without compiling a Skippy native runtime or downloading model weights:

```bash
just build-sim
just test-sim
```

- Hardware personas (`MESH_LLM_SIM_HARDWARE`): `cpu-only-16gb`, `8gb-rtx4060`, `24gb-rtx4090`, `2x24gb-3090`, `mac-64gb-unified`, `mac-128gb-unified`, `rocm-gfx1151`, `mi300x-192gb`, inline JSON, or `@path.json`.
- Virtual models (`--model sim://...`): `sim://small-1b`, `sim://qwen3-8b`, `sim://vision-7b`, `sim://coder-32b`, `sim://llama-70b`, `sim://moe-120b`, `sim://embed-small`, or parameterized `sim://name?size_gb=12&ctx=16384&vision=true&reasoning=true`.
- Interactive isolated clusters: `just sim-cluster --preset hetero-2node --hold` (presets: `single`, `host-client`, `hetero-2node`, `failover-2host`, or custom `--node name=...,role=serve|client,persona=...,model=sim://...,join=...`).
- Live fault injection (loopback management API, `Content-Type: application/json`):
  - `GET http://127.0.0.1:<console>/api/sim/state`
  - `POST http://127.0.0.1:<console>/api/sim/fault` (`fail_load_error`, `fail_next_requests`, `fail_error_kind`, `fail_mid_stream_after_tokens`, `stall_after_tokens`, `stall_ms`, `ttft_ms`, `token_delay_ms`, `override_reply`, `force_tool_call`, `reset`).
- Safety guardrails: compiled only under `--features synthetic-runtime` (never in default or release builds) and hard-refuses `--publish`, `--auto`, and `--discover`.

### 0a. Startup config smoke

Use a fresh test profile so the checks below leave your usual configuration
alone. In `~/.mesh-llm/config.toml`, substitute the actual paths to a vision
model and its matching projector.

```toml
version = 1

[gpu]
assignment = "auto"

[[models]]
model = "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"

[[models]]
model = "/absolute/path/to/qwen2.5-vl.gguf"

[models.multimodal]
mmproj = "/absolute/path/to/mmproj.gguf"

[models.model_fit]
ctx_size = 8192
```

Then start:

```bash
mesh-llm serve
```

- Both configured startup models should be considered for launch
- With no startup models or peers, `mesh-llm serve` should stay running and idle.
  Check `/api/status` on port 3131 and `/v1/models` on port 9337. An empty
  model list is valid.
- Explicit `--model` or `--gguf` replaces the startup list. Applicable
  `[defaults]` settings still apply. See the [configuration reference](https://meshllm.cloud/docs/configuration/config-reference/).

- Explicit `--ctx-size` should override configured `ctx_size`
- Explicit `--device` should override persisted device selectors under pinned
  or automatic assignment. Backend names resolve to a detected device, `CPU`
  bypasses GPU-only preflight, and `auto` retains the inherited selector.
- `mesh-llm benchmark tune` is the measured local model-serving tuning companion for these startup configs. It only accepts already-downloaded targets, rejects remote-only or not-downloaded refs without fetching them, and runs isolated throughput trials. For speculative decoding changes, run a small sweep that includes the disabled baseline plus `mtp`, `mtp-ngram`, or draft candidates as applicable, then inspect trial logs/telemetry for native MTP or draft acceptance statistics in addition to decode tok/s.

### 0b. Pinned startup smoke

First inspect the valid local IDs:

```bash
mesh-llm gpus
mesh-llm gpus --json | jq .
```

Then create `~/.mesh-llm/config.toml` with a real pinnable stable ID from that output (for example `pci:*`, `uuid:*`, or `metal:*`, not fallback IDs like `index:*` or backend-device names):

```toml
version = 1

[gpu]
assignment = "pinned"

[[models]]
model = "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"

[models.hardware]
device = "pci:0000:65:00.0"
```

Start the node:

```bash
mesh-llm serve
```

- Startup should succeed only when `hardware.device` matches a valid local pinnable stable ID from `mesh-llm gpus`
- If the pinned ID is missing, ambiguous, unsupported, or stale, startup should fail closed before local launch
- Check `--model` with one exact configured match. Mesh should resolve that
  entry's pinned GPU to the local backend device. Duplicate matches are
  ambiguous. Unmatched refs and `--gguf` can inherit `defaults.hardware.device`.
  Explicit `--ctx-size` and `--mmproj` still take precedence.

- Do not use GPU indexes, `index:*`, or backend-device names like `CUDA0` / `HIP0` / `MTL0` as `hardware.device`
- Backend-device names are accepted only through the explicit CLI `--device`
  override. Persisted `hardware.device` values remain stable IDs.

### 0c. Requirement-aware mesh smoke

Create an unrestricted mesh:

```bash
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M
```

To test public discovery with admission requirements, use builds signed by
your trusted release signer. Replace the example public key in both examples
and use your test owner keystore. The `--publish` command advertises this
mesh publicly.

```bash
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --publish \
  --require-release-attestation \
  --release-signer-key ed25519:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef \
  --owner-key ~/.mesh-llm/owner-keystore.json \
  --owner-required \
  --trust-policy require-owned \
  --node-label lab-a
```

The release-attestation flags are creation-time mesh requirements. The owner and
trust-policy flags exercise local owner-identity behavior and must not change
the mesh requirements hash.

Or with config-backed creation requirements:

```toml
[mesh_requirements]
require_release_attestation = true
release_signer_keys = ["ed25519:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]
```

Save the signed bootstrap token in `invite.txt` on the joining machine.

```bash
mesh-llm serve --join-file invite.txt
```

- `mesh-llm runtime bootstrap --port 3131` should show the local owner-control
  bootstrap policy used by the node.
- `curl -s http://localhost:3131/api/runtime/control-bootstrap | jq .` should
  report the same local bootstrap policy in JSON form.
- Admission failures for nodes that miss the certified-build gate should be
  deterministic. In human-facing prose this is "certified build required";
  the machine reason codes surfaced by logs, status, and evidence are
  `certified_binary_required`, `build_proof_invalid`, and
  `release_signer_untrusted`.
- Legacy unrestricted meshes still accept the older unsigned invite-token path,
  while requirement-aware meshes require signed bootstrap tokens.

- For release smoke, always inspect the packaged `mesh-llm` executable with `cargo run -p mesh-llm-release-attestation -- inspect --binary /tmp/test-bundle/mesh-llm --public-key-file /tmp/mesh-release-key.pub`, never the raw `target/release/mesh-llm` path. Packaged release archives can report `valid`, unstamped local or dev builds report `missing`, and a binary mutated after download reports `invalid`, but default startup still allows it because this is provenance and admission hardening, not runtime integrity proof. Bare `inspect --binary ...` is only sufficient for unstamped binaries that should classify as `missing`; stamped release binaries require `--public-key-file` and otherwise report `invalid` with an explicit error.
- Smoke and release evidence should come from the packaged archive contents, not raw release output, because the release pipeline now sources publishable binaries from extracted packaged archives.

### 0d. Terminal dashboard smoke

The pretty dashboard uses raw mode and the alternate screen when both stdin and stderr are interactive TTYs and `TERM` supports a real terminal. It should leave native terminal text selection available and fall back to line-oriented pretty output when stdin is not a TTY, stderr is not a TTY, or `TERM` is empty / `dumb`.

Run these manual checks after changes to `runtime/interactive.rs` or `cli/output/mod.rs`:

| Shell | Setup | Expected result |
|---|---|---|
| Plain terminal | `mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M` | Dashboard renders, resizes cleanly, `Tab`/`Shift-Tab` focus panels, `Enter` or `z` opens the focused panel full screen, `Esc` or `z` returns to the multi-panel view, terminal text selection works, `h`/`i`/`q` work, and exit restores the prompt. |
| Piped stdin | `true | mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M` | No line reader is spawned; pretty output stays line-oriented. |
| Unsupported terminal | `TERM=dumb mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M` | Dashboard is disabled and pretty output uses fallback lines. |
| tmux, mouse off | `tmux new 'mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M'` | Dashboard renders and exits cleanly; keyboard navigation works. |
| tmux, mouse on | Inside tmux: `set -g mouse on`, then run mesh-llm | Dashboard renders and exits cleanly; terminal/tmux text selection remains usable. |
| GNU screen default | `screen mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M` | If the alternate screen is unavailable, fallback behavior or clean restoration is acceptable. |
| GNU screen altscreen | In `~/.screenrc`: `altscreen on`, then run mesh-llm | Dashboard enters/leaves the alternate screen cleanly. |

For terminal restoration QA:

- Resize during startup, after embedded runtime readiness, and while the dashboard has focus on different panels.
- Open the mesh events/log panel full screen and verify long log lines wrap within the panel.
- Detach and reattach tmux/screen while the dashboard is active.
- Select visible dashboard text with the terminal mouse selection gesture and verify it can be copied.
- Press `q` and `Ctrl+C`; the cursor should be visible and the shell prompt should not remain in raw mode.
- A `SIGKILL` (`kill -9`) cannot run in-process cleanup. If a terminal is left corrupted after a hard kill, recover with `reset` or by closing the terminal pane.

### 0e. Agent tool-call reliability

On macOS or Linux, run `just test-sim` for the two-node synthetic routing,
streaming, tool-call and fault checks. For a live model, start a
[tool-capable model](https://meshllm.cloud/docs/integrations/agents/) and test
the following cases with an agent or OpenAI-compatible client.

1. Ask the model to call a function with a known argument. Verify that the
   response contains a structured `tool_calls` entry and valid arguments.
2. Return a deterministic result with the matching call ID. Verify the next
   assistant message uses that result.
3. Repeat with streaming enabled. Reassemble each call's argument fragments
   before parsing the JSON.
4. Repeat several turns with a shared prefix. Check the runtime logs for
   decode failures, stalled requests and cache reuse. Record the model,
   runtime, context size and number of turns so the run can be repeated.

The former nightly and KV loop commands were retired with the in-tree
runtime. The synthetic tests cover the host's handling of tool calls.
They do not measure a real model's reliability or KV cache performance.

### 0f. Logging workflow certification

Use the request logging checks after changing the trusted-local logging service,
the Logs console, logging configuration, terminal projection, or its privacy
boundary. Run the UI gates serially from the UI crate:

```bash
pnpm run lint
pnpm run typecheck
pnpm run test
pnpm run build
pnpm run test:e2e
```

Run the E2E suite with no local `mesh-llm` process serving a console: the Vite
dev server proxies any `/api` call a spec does not route-mock to the local
console (default `127.0.0.1:3131`), so a live node leaks real mesh state into
those specs and fails the logs-area ones en masse.

The browser suite must use the embedded console routes and exercise the real
typed logging client paths. Its deterministic contract fixture covers an active
request reaching a terminal outcome, immediate details, stream filtering,
replay-gap recovery with a `null` cursor, bounded polling fallback, explicit
download of a redacted artifact, missing artifacts, metadata-only export,
previewed cleanup with an audit receipt, validated manual webhook retry input,
and an older host that reports the logs API as unsupported and stays inert. The
dedicated stream repeats the backend-supported ledger filters `from`, `to`,
`model`, `provider`, `engine`, `route`, and `outcome`; `source` stays REST-only
and is never serialized as an SSE filter. The focused hook/schema/component
tests additionally cover ledger-filter reopen with the last cursor, both
omitted and `null` recovery cursors, and success-only maintenance refresh: only
`completed` or `partial` cleanup/delete receipts refetch the active ledger. A
partial receipt with failed artifact deletion work retries with its frozen
operation ID and audit reason, while previews and failed mutations do not
refresh. Dead-letter retry requires a manually entered, validated delivery ID;
it must not claim a request-details delivery context. It must not use the
existing status or runtime SSE stream as a substitute.

For a live-host certification, run the matching workflow against an isolated
trusted-local host after the normal build succeeds:

```bash
just build
```

Verify that an active request reaches exactly one terminal outcome, detail is
available immediately, and the dedicated stream reconnects. Then force a
replay gap and an unavailable stream, confirm the authoritative ledger refresh
and bounded polling indication, review redacted/missing artifact states, and
perform a metadata-only export plus a preview-and-confirm cleanup using a
meaningful audit reason. Verify that only a returned `completed` or `partial`
maintenance receipt refreshes the active ledger and that a partial artifact
deletion result retries with the same operation ID and audit reason. Test a
host without the logs API separately and expect the console's accessible
unsupported state. Do not place prompts, completions, credentials, artifact
bodies, raw identifiers, local paths, or URL query data in certification
evidence.

Visual and accessibility certification covers the Logs list and details pages
at 375, 768, and 1280 CSS pixels in light and dark themes. Check no horizontal
overflow or clipped controls, keyboard-only list-to-details and modal focus
return, reduced-motion behavior, and an axe scan. The dedicated Logs axe suite
also runs all 14 theme/accent combinations (two themes × seven accent modes),
including active and terminal status badges. A clean certification has no
serious or critical violations. If a shared UI finding is already present,
preserve the exact axe output, identify the affected shared token or primitive,
and record the result as prerequisite-limited; do not disable the rule or
represent the run as clean. Browser screenshots assist visual review but do not
replace the functional assertions above.

Report the two results separately: a functional E2E pass establishes the
lifecycle, recovery, operations, and unsupported-host contract only; it is not
a waiver for a serious or critical accessibility finding. Until the shared
finding is fixed, record the functional result as passed and the visual and
accessibility result as prerequisite-limited, including the exact affected
route, theme, viewport, selector, and axe rule in the certification evidence.

## Single-model permutations

For examples with two machines, save the first node's invite token in
`invite.txt` on the joining machine. Run one foreground node per terminal.
Stop the previous example before reusing its ports.

### 1. Solo (single node)

```bash
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --console 3131
```

- API on `:9337`, console on `:3131`
- Console: `host=true, peers=0`
- Embedded runtime reports one local serving route for the model

### 1a. Headless mode (API-only, no embedded UI)

```bash
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --headless --console 3131
```

- API on `:9337`, management API on `:3131`
- `GET /api/status` returns 200 with normal JSON
- `GET /` returns 404 (web console routes are disabled)
- `GET /dashboard`, `GET /chat`, and `/assets/*` also return 404
- The management API (`/api/*`) remains fully accessible

This mode is intended for headless server deployments where the embedded web UI is not needed.

### 2. Two GPU nodes, model fits on host

```bash
# node A (more VRAM, becomes host)
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --bind-port 7842
# node B (joins)
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --join-file invite.txt
```

- Both nodes run solo (no split) — each is its own host
- API works from both nodes on `:9337`

### 3. Two GPU nodes, forced split

```bash
# node A (coordinator)
mesh-llm serve \
  --model meshllm/Llama-3.2-1B-Instruct-Q4_K_M-layers@0d6f65863c57efa6fdd59d827eedd4f50e22cb27 \
  --split \
  --max-vram 3 \
  --bind-port 7842 \
  --port 9447 \
  --console 3232

# node B (worker)
mesh-llm serve \
  --model meshllm/Llama-3.2-1B-Instruct-Q4_K_M-layers@0d6f65863c57efa6fdd59d827eedd4f50e22cb27 \
  --split \
  --max-vram 3 \
  --join-file invite.txt \
  --bind-port 7843 \
  --port 9447 \
  --console 3232
```

- `--split` forces staged execution even when the model fits on the host
- Use a published layer package (`*-layers`) so each node downloads only the
  shared artifacts and layer files assigned to its stage. This one is public
  and pinned to a revision, so neither node needs Hugging Face credentials.
- Embedded runtime assigns participating stage routes
- Check each stage against its memory cap. With valid rates on all nodes,
  the default optimises single-request decode time across feasible placements.
- With two parallel requests and three available hosts, compare the selected
  cut with both legal two-host and three-host alternatives. Hold the strategy,
  final-stage batching, draft settings and prompts fixed across locked runs.
  Record first-token latency, single-stream decode, aggregate throughput,
  per-stage busy counters and memory peaks for each device. A lock suppresses
  live rebalancing, so repeat with automatic placement as well.
- On a worker with multiple GPUs, check that a layer fits the card it lands
  on. Repeat with a CPU prefix and a device pin. With `--no-enumerate-host`,
  check the coordinator's stage replies for device details, including errors.
- If `--max-vram` is too low, the coordinator keeps retrying and logs
  `split_capacity_shortfall` with the memory estimate. In lab testing (both
  nodes on one 12 GB GPU), `2` GB per node was too low for this package at the
  65536-token minimum context (about 3.3 GB in total), while `3` GB per node
  reached readiness.
- Wait for `/api/status` on the coordinator to show `node_state="serving"`,
  `llama_ready=true`, a ready runtime stage, and one peer.
- Check that both nodes own a stage: the coordinator's topology should list
  two distinct node ids.

  ```bash
  curl -s http://localhost:3232/api/runtime/stages \
    | jq '[.topologies[].stages[].node_id] | unique | length'   # 2
  ```

- `GET /v1/models` should list the full layer-package model id.
- A short `/v1/chat/completions` request should return an OpenAI-shaped
  response from the layer-package model.

> **CI coverage:** the `Inference smoke (CPU)` job in `.github/workflows/ci.yml`
> runs this split with `scripts/ci-two-node-split-smoke.py` (#3261): a seed
> with `--split` and a worker that joins it, on CPU, in throwaway homes with
> separate persistent test keys. It passes only when the coordinator places stages on two
> distinct nodes and a chat completion to this layer package comes back. GPU
> backends and splits over more than two nodes are not covered; run the steps
> above by hand before trusting a change there. The steps above start and
> check exactly two stage owners, so they work as a GPU starting point; for a
> larger split, add workers and, before sending the request, check that the
> topology lists the expected number of distinct stage owners and that every
> stage of that topology reports `"state": "ready"` in `statuses`: a topology
> is listed as soon as it is recorded, while its stages may still be starting.
>
> Use real flags only: `--split`, `--max-vram`, `--join`, `--bind-port`,
> `--port`, `--console`. There is no `--layer-range` flag — layer placement
> is normally decided by the runtime from advertised VRAM. Maintainer runs that
> require exact placement can supply a complete topology manifest with
> `--split-topology-lock <path>`; see [SKIPPY_SPLITS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/SKIPPY_SPLITS.md).

#### Multi-interface Docker/Linux bind-IP validation

For host-network Docker or multi-NIC Linux hosts, validate the selected
host-to-host interface explicitly:

```bash
# seed on the routable management IP
mesh-llm serve --model meshllm/gemma-4-E4B-it-Q4_K_M-layers --split --bind-ip 10.1.2.3 --bind-port 7842

# worker joins the printed token
mesh-llm serve --model meshllm/gemma-4-E4B-it-Q4_K_M-layers --split --join-file invite.txt
```

- Decode the invite token and confirm Docker/CNI bridge addresses such as
  `172.17.0.1` or `172.23.0.1` are absent when `--bind-ip` is set.
- The seed sees the worker in `/api/status`; it must not stay at
  `Waiting for peers...`.
- `/v1/models` becomes non-empty after split startup and inference works.
- `--listen-all` is not a substitute for this test; it only affects local
  HTTP API/console listeners.

#### Split-package preflight diagnostics

Before starting a package-backed split run, verify the local package against
its independent source and then certify the immutable published ref:

```bash
skippy-package-builder verify-package-v2 ./skippy-model-package --source ./model.gguf
mesh-llm models certify hf://namespace/repo@revision --package-only --report-out target/skippy-preflight/cert.json
```

Clean packages should pass with a machine-readable report. Deliberately broken
packages or refs should fail before the model is advertised through `/v1/models`
and should name the blocked manifest field, missing artifact, size/SHA mismatch,
sidecar, or stage part.

### 4. Two GPU nodes, model too big for one

Start the same supported layer package on both serving nodes without
`--split`. If it exceeds one node's capacity, check that the nodes have
enough combined memory and the topology reports two ready stages. The
default startup policy can wait for peers. With `fail_fast` enabled, the
first node may exit before a peer joins. See [Running large models](https://meshllm.cloud/docs/running-models/running-large-models/).

### 5. Lite client (no GPU)

```bash
mesh-llm client --join-file invite.txt --port 9555
```

- Uses ephemeral key (unique identity, works on same machine as GPU node)
- `/v1/models` lists available LLMs. Use `/mesh/v1/models` for all workloads.
- API tunneled to correct host per model via QUIC
- VRAM total excludes client

## Multi-model permutations

### 6. Two nodes, different models

```bash
# Machine A
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M
# Machine B
mesh-llm serve --join-file invite.txt --model unsloth/Qwen3-1.7B-GGUF:Q4_K_M
```

- Check `/v1/models` on both machines for both IDs.
- Send a chat request to each machine naming the other machine's model.
  Verify that the remote node serves it.
- Check that each node runs its own model without a split.

Historical compatibility check on 2026-04-02

- Node 1 ran `codex/model-identity-design` and node 2 ran `v0.54.0`.
- Node 1 served `Llama-3.2-1B-Instruct-Q4_K_M`; node 2 served `Qwen3-4B-Q4_K_M`.
- `/api/models` and `/v1/models` agreed on the same warm model list from both nodes.
- Chat from node 1 to node 2's model succeeded, and chat from node 2 to node 1's model succeeded.

### 7. Join with no startup model

On a fresh machine without configured models, join machine A.

```bash
mesh-llm serve --join-file invite.txt
```

Check that the joining node can reach the first node's model. Inspect the
local runtime separately with `mesh-llm status`. Joining a mesh does not
guarantee that a particular cached model will load on the new node.

### 8. Lite client with multi-model

```bash
# GPU nodes running as above
mesh-llm client --join-file invite.txt --port 9555
```

- Check that `/v1/models` lists both LLMs once they are available.
- Routes to correct host per model
- Streaming works through cross-model QUIC tunnel

### 9. Unload a model

On machine B, use `mesh-llm status` to identify the local model. Unload it
by its exact ID. Check that the node stays up and the other machine's model
still answers requests.

```bash
mesh-llm unload unsloth/Qwen3-1.7B-GGUF:Q4_K_M
```

### 9a. Local runtime load/unload and local status view

```bash
# POST and DELETE here need the token that the node writes when it starts.
mesh_curl() {
  printf 'Authorization: Bearer %s' \
    "$(cat "${MESH_LLM_OWNER_CONTROL_TOKEN_FILE:-$HOME/.mesh-llm/owner-control-token-v2}")" |
    curl -sS --noproxy localhost -H @- "$@"
}

# Running node
mesh-llm serve --model Qwen2.5-0.5B-Instruct-Q4_K_M --console 3131

# Operator surface
mesh-llm load Llama-3.2-1B-Instruct-Q4_K_M
mesh-llm status
mesh-llm unload Llama-3.2-1B-Instruct-Q4_K_M

# REST surface
curl localhost:3131/api/runtime
curl localhost:3131/api/runtime/processes
mesh_curl -X POST localhost:3131/api/runtime/models \
  -H 'Content-Type: application/json' \
  -d '{"model":"Llama-3.2-1B-Instruct-Q4_K_M"}'
mesh_curl -X DELETE localhost:3131/api/runtime/models/Llama-3.2-1B-Instruct-Q4_K_M
```

- `mesh-llm status` shows the local models currently backed by running inference processes, including PID when present
- `GET /api/runtime` and `GET /api/runtime/processes` agree with the CLI output
- Loading a small local model adds it to `/v1/models` without restarting the node
- Unloading any local model removes it cleanly without terminating the mesh-llm process

### 10. Console model picker

- Dropdown appears when >1 warm model
- Switching models highlights the serving node in topology view
- Chat routes to selected model via API proxy

### 11. Console live-state and wakeable capacity

```bash
cd mesh/crates/mesh-llm-ui/
pnpm test
pnpm run typecheck
just build
```

- Live badges show only `Client`, `Standby`, `Loading`, and `Serving`
- Wakeable capacity renders in a separate section from topology peers and live nodes
- Wakeable entries do not appear in the topology peer list
- Validation uses `pnpm test`, `pnpm run typecheck`, and `just build`
- `just build` must leave `target/debug/mesh-llm` with exactly one adjacent
  `target/debug/native-runtimes/<runtime-id>/` tree. Validate it with
  `./target/debug/mesh-llm --log-format json runtime list`; CI also starts the
  composed client noninteractively, observes either the JSON `Client ready`
  message or the structured `passive_mode`/`status=ready`/`role=client` event,
  and requires bounded graceful SIGTERM shutdown on Unix or CTRL_BREAK_EVENT
  on Windows. Interactive Ctrl-C/SIGINT behavior is tested separately because
  noninteractive background shell children may inherit SIGINT as ignored.

## Mesh Identity

### 16. Mesh ID generation (originator)

```bash
# With --mesh-name (deterministic ID)
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --mesh-name "test-mesh"
```

- Log: `📌 Mesh ID: <hex>`
- `~/.mesh-llm/last-mesh` contains the same hex
- Restart with same `--mesh-name` → same mesh ID (deterministic)
- Different `--mesh-name` → different mesh ID

### 17. Mesh ID propagation (joiner)

```bash
# Originator
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --mesh-name "test-mesh"
# Joiner
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --join-file invite.txt
```

- Joiner log: `📌 Mesh ID: <same hex as originator>`
- Joiner's `~/.mesh-llm/last-mesh` matches originator's mesh ID
- Mesh ID arrives via gossip (worker nodes) or routing table (passive clients)

### 18. Sticky mesh preference

- Join a mesh → `~/.mesh-llm/last-mesh` saved
- On next `--auto`, `score_mesh()` adds +500 for meshes with matching `mesh_id`
- If that mesh is dead (not on Nostr), scoring proceeds normally without bonus

## Bootstrap Proxy

### 19. Instant API during GPU bootstrap

```bash
# Originator (already running)
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --port 8090
# Joiner
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --join-file invite.txt --port 8091
```

- Joiner log: `⚡ API ready (bootstrap): http://localhost:8091`
- BEFORE the joiner finishes its local embedded runtime startup:
  - `curl localhost:8091/v1/models` → lists mesh models
  - a `POST /v1/chat/completions` request on port 8091 can route to the originator
- Log: `⚡ Bootstrap proxy handing off to full API proxy`
- After handoff, API continues working (now served locally or via election)

### 20. Bootstrap proxy not started for originator

```bash
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M
```

- No `⚡ API ready (bootstrap)` message (only joiners get bootstrap proxy)
- API port opens only after election resolves

## No-Arg Behavior & Management API

### 21. No-arg help

```bash
mesh-llm
```

- Prints the compact usage summary (the same text as `mesh-llm -h`); the full help is `mesh-llm --help`
- No ports are bound
- `curl localhost:3131/api/status` fails to connect


### 22. Join and observe via console

```bash
mesh-llm client --join-file invite.txt
```

Open `http://localhost:3131` to check connectivity. Once the serving node
advertises a model, verify that the client can route a chat request without
running that model locally. To test public discovery instead, use
`mesh-llm client --auto` with a prompt suitable for a public provider.

### 23. Management API while serving

Define `mesh_curl` as in section 9a in the second terminal before sending
the POST. The event stream normally stays open, so the sample stops after
five seconds.

```bash
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M
# In a second terminal after startup:
curl localhost:3131/api/status   # JSON: node, peers, routing, mesh_id, mesh_name
curl --max-time 5 localhost:3131/api/events   # Stop sampling SSE after 5 seconds
curl 'localhost:3131/api/search?q=qwen&catalog=true&artifact=gguf&limit=5' # JSON search results
mesh_curl -X POST localhost:3131/api/model-interests \
  -H 'Content-Type: application/json' \
  -d '{"model_ref":"Qwen3-Coder-Next-Q4_K_M","source":"ui"}'
curl localhost:3131/api/model-interests
curl localhost:3131/api/model-targets
curl localhost:3131/api/discover # Nostr meshes (current mesh marked by mesh_id)
```

- `/api/status` includes `mesh_id` and `mesh_name`
- SSE events push every 2s and on topology changes
- `/api/search` returns 200 JSON with canonical model refs for matching results
- `/api/model-interests` stores and returns local explicit-interest entries keyed by canonical model refs
- `/api/model-targets` returns ranked targets with explicit-interest counts, request counts, serving-node counts, `wanted` for targets not currently served, and derived `capacity_advice` without changing ranking or routing behavior
- If `[runtime] reconcile_model_targets = true` is enabled, unserved local explicit interests that are already present on disk and fit the current node may be runtime-loaded automatically. If `reconcile_model_target_demand_upgrades = true` is also enabled, an already-serving host may replace a lower-demand local model with a locally present, higher-demand unserved target whose active demand is still within `model_target_demand_upgrade_max_age_secs`. Leave these unset for read-only advisory checks.
- Discover results can be matched to current mesh by `mesh_id`
- In `--mesh-discovery-mode mdns`, `/api/discover` must show LAN advertisements without raw invite tokens; token fingerprints are expected, while proof challenges and `/api/discovery/lan-details` should appear only when the publishing node's management API is LAN-reachable, such as with `--listen-all`.
- POST `/api/discovery/lan-details` must reject missing or wrong-token proof and must return local detail without echoing the raw invite token.

### 24. HTTP proxy single-request connection contract

- Send a routed inference request, then pipeline or reuse the same TCP
  connection for a second request.
- Verify only the first request reaches the selected upstream.
- Verify the proxy closes the routed connection after the first response.
- Verify the upstream-observed request includes `Connection: close`.

### 24a. Responses WebSocket ingress contract

- Upgrade `GET /v1/responses` on the full local Mesh API and run the seven
  official cases: basic, sequential, same-socket `store:false` continuation,
  reconnect recovery, missing previous response, failed-continuation eviction,
  and a compacted new chain.
- Send the first masked frame in the same write as the HTTP upgrade and verify
  it is processed.
- Change the target snapshot between two turns and verify the second turn uses
  the refreshed route while the connection-local continuation remains at the
  original ingress.
- Close the client during active work and verify the existing downstream
  disconnect path cancels local or remote generation.
- Through a real authenticated peer QUIC HTTP tunnel, verify the same upgrade
  is rejected rather than forwarded or re-routed.
- The deterministic crate fixture uses loopback listeners and a fake model
  backend; it requires no external network or model download.

### 25. OpenAI guardrail smoke

Start a local Skippy-backed model with guardrail metrics enabled.

```bash
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --mesh-guardrails metrics
```

For an already running node, use `mesh-llm runtime guardrails --mode metrics
--port 3131`. Check the runtime mode and send a request from another terminal.

```bash
curl -fsS http://127.0.0.1:3131/api/status | jq '.runtime.openai_guardrails'
curl -fsS http://127.0.0.1:9337/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"unsloth/Qwen3-0.6B-GGUF:Q4_K_M","messages":[{"role":"user","content":"Say hello."}]}' \
  | jq '.choices[0].message'
```

Check that the mode is `metrics` and the request completes. Test streaming,
tool calls and structured output separately before drawing conclusions
about enforcement. Restore the original mode after the test.

## Resilience

### 11. Dead peer cleanup

- Kill a node with `kill -9`
- Cleanup happens in ~41s via the reconnect-gossip-probe mechanism:
  1. QUIC detects connection drop (~5-30s depending on idle timeout and relay state)
  2. Reconnect attempt with 10s gossip probe timeout
  3. Gossip probe fails → `remove_peer` called immediately
- Heartbeat also detects dead peers (60s interval, 2 consecutive failures) as a fallback
- On-use detection: tunnel failure → immediate death broadcast via stream 0x06
- Dead model goes cold, peer removed from list, death broadcast to mesh
- Dead peer won't be re-added by gossip (dead_peers set)
- Console updates automatically

### 12. Node rejoin

- Kill a node, restart it with `--join-file invite.txt`
- Rejoin loop (60s) reconnects to bootstrap if connection drops
- Inbound reconnection clears dead_peers entry
- The first connection back after losing all of them, in either direction, clears
  every dead_peers entry, so a node that was itself offline finds the whole mesh again
- Model goes warm again, cross-model routing resumes

### 13. Gossip stability

- Regossip after becoming host should NOT cause restart loops
- Log should show "still host, no restart needed" on re-check
- The embedded runtime starts exactly once per election (not 5-9 times)
- Heartbeat gossip doesn't re-discover dead peers (discover_peers=false)

## Control-Plane Protocol (Protobuf v1)

The control plane uses QUIC ALPN `mesh-llm/1` with the `meshllm.node.v1` protobuf schema. Scoped control-plane streams use 4-byte LE framing followed by protobuf bytes. Skippy control/artifact streams are advertised through gossip subprotocol features and run through mesh `STREAM_SUBPROTOCOL` (0x0d); activation transport stays on `skippy-stage/2`.

| Stream | Type | Format |
|--------|------|--------|
| 0x01 | GOSSIP | protobuf `GossipFrame` |
| 0x03 | TUNNEL_MAP | protobuf `TunnelMap` |
| 0x05 | ROUTE_REQUEST | protobuf `RouteTableRequest` / `RouteTable` |
| 0x06 | PEER_DOWN | protobuf `PeerDown` |
| 0x07 | PEER_LEAVING | protobuf `PeerLeaving` |
| 0x0b | CONFIG_SUBSCRIBE | reserved legacy mesh-plane config stream ID; do not reuse |
| 0x0c | CONFIG_PUSH | reserved legacy mesh-plane config stream ID; do not reuse |
| 0x0d | STREAM_SUBPROTOCOL | protobuf `MeshSubprotocolOpen`, then subprotocol-owned bytes |

Config and inventory mutation must use `mesh-llm-control/2`; `mesh-llm/1` no longer dispatches request/response handlers for the reserved 0x0b/0x0c config stream IDs. Raw TCP relay streams (0x02 RPC, 0x04 HTTP) are unchanged.


### Verifying protobuf gossip in logs

After two serving nodes connect, check that each sees the other and that an
advertised model reaches the peer. Logs can help diagnose failed admission or
decoding. To verify framing, compare the exchanged messages with the
[wire protocol](message_protocol.md). A quiet log alone cannot prove which
encoding the peers used.

### Verifying Skippy peer artifact transfer

For a layer-package split where the coordinator already has the HF package
cached and a worker does not:

- Current/current mesh: the worker may use mesh `STREAM_SUBPROTOCOL` (0x0d)
  to open `skippy-stage/2`, then Skippy artifact-transfer stream 0x03, to
  fetch only its assigned package files before the normal HF fallback path.
- Current/released mixed mesh: a coordinator without the complete
  `stage-generation-18` control/status/content-identity/admission bundle must not
  be selected for a generation-18 split topology. Missing `artifact-transfer`
  only prevents peer cache
  sourcing; the worker may still participate when local/HF package resolution
  provides an independent source.
- Default public-mesh safety: with `MESH_LLM_ARTIFACT_TRANSFER` unset, the node
  must advertise no `artifact-transfer` feature, reject inbound artifact
  transfer requests, and continue through local/HF fallback resolution.
- Trusted-owner opt-in: with `MESH_LLM_ARTIFACT_TRANSFER=trusted`, artifact
  transfer is eligible only for same-owner or explicitly trusted-owner peers.
- Explicit lab opt-in: with `MESH_LLM_ARTIFACT_TRANSFER=open`, the node may
  advertise and serve artifact transfer to any peer that is authorized by the
  active split topology.
- Privacy check: gossip/status output must not include local package inventory,
  cache roots, or artifact file lists; only subprotocol feature support is
  advertised.
- Integrity check: corrupt or same-sized cached artifacts must be refetched or
  rejected by SHA-256 verification before stage load.

### 13. Mixed-version owner-control coexistence

Use separate test profiles, node identities and ports. Record the versions
of both binaries. First run the released binary as the host and the current
one as the joiner, then reverse their roles. In each direction, check
`/api/status`, list the host's model through `/v1/models` on the joiner and
send a chat request through it. Test public discovery separately if needed.

For owner control, use two current nodes signed by the same owner. Confirm
that the target's bootstrap output reports `enabled=true` and
`requires_explicit_remote_endpoint=true`. If owner control is disabled,
configure a signed owner keystore before testing remote operations. Run
bootstrap on the target, then use its endpoint on the requester. Replace
`<control-endpoint>` below and adjust the local console ports as needed.

```bash
# POST and DELETE here need the token that the node writes when it starts.
mesh_curl() {
  printf 'Authorization: Bearer %s' \
    "$(cat "${MESH_LLM_OWNER_CONTROL_TOKEN_FILE:-$HOME/.mesh-llm/owner-control-token-v2}")" |
    curl -sS --noproxy localhost -H @- "$@"
}

mesh-llm runtime bootstrap --port 3131 --json
mesh-llm runtime get-config --port 3131 --endpoint '<control-endpoint>' --json
mesh-llm runtime scan-refresh --port 3131 --endpoint '<control-endpoint>' --json
curl -s localhost:3131/api/runtime/control-bootstrap | jq .
mesh_curl -X POST localhost:3131/api/runtime/control/get-config \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>"}' | jq .
mesh_curl -X POST localhost:3131/api/runtime/control/scan-refresh \
  -H 'Content-Type: application/json' \
  -d '{"endpoint":"<control-endpoint>"}' | jq .
```

For a manual current/current scan-refresh check:

1. Start two current nodes with owner-control enabled and signed by the same
   owner. Obtain the target's endpoint from the target node's loopback
   `runtime bootstrap --json` output and transfer it to the requester out of
   band. Do not derive it from public status or a peer ID.
2. From the requester, run `runtime scan-refresh --endpoint <token> --json`.
   Assert `target_node_id` is the target, `disposition` is `executed` or
   `coalesced`, inventory entries are strictly sorted by
   `canonical_model_ref`, sizes are present, and any compact metadata remains
   attached to the matching entry.
3. Start two concurrent scans. Assert one may report `executed` and the joined
   caller reports `coalesced`, both payloads contain the same entries, and the
   target performs only one loader scan.
4. Retry from a requester signed by a different owner and with a request bound
   to the wrong target ID. Assert structured `unauthorized` and
   `target_node_mismatch` failures respectively, with no inventory mutation.
5. Exercise the hidden `runtime refresh-inventory` or
   `POST /api/runtime/control/refresh-inventory` compatibility alias and assert
   its snapshot-only response shape is unchanged. Separately decode a frozen
   snapshot-only wire response with the new client and assert success with
   `inventory = null` / no disposition.
6. Force a scan loader error and assert all joined callers fail while the last
   good runtime inventory and model advertisement remain unchanged.
7. Inspect logs, `/api/status`, peer state, and public gossip evidence. Endpoint
   tokens and raw inventory command results must not appear there; only the
   existing successful available-model projection may change.

Transport-focused evidence must also cover rejection of outbound and inbound
frames over 8 MiB, 2-second open/handshake/write deadlines, 5-second unary and
watch-accept deadlines, the 30-second scan deadline, non-zero request IDs after
wraparound, and the 32-worker per-connection ceiling. An accepted watch must
remain open rather than inherit a unary timeout.

Failure interpretation:

- `control_endpoint_required`: you did not use the explicit bootstrap endpoint.
- `control_unsupported`: the target does not negotiate `mesh-llm-control/2`; this should not silently downgrade.
- `control_unavailable`: listener, token, network path, or local owner-key loading failed.
- `unauthorized`: same-owner authentication failed.
- `revision_conflict`: the apply CAS revision is stale; re-read before retrying.
- `legacy_json_unsupported`: a legacy mesh-plane frame was sent to the owner-control ALPN.

Check that a client can still read a legacy snapshot-only refresh response.
Record missing inventory metadata as unsupported by that peer. Mesh-plane
stream IDs `0x0b` and `0x0c` remain reserved.

## Daemon lifecycle certification

Start with the host's lifecycle tests. Run the following command from the
repository root.

```bash
cargo test --locked -p mesh-llm-host-runtime --lib --no-default-features --features dynamic-native-runtime model_lifecycle
```

For live checks, use an isolated test profile, free ports and a small local
model. See [local runtime control](../USAGE.md#local-runtime-control) for
the commands and [runtime lifecycle](https://meshllm.cloud/docs/configuration/runtime-lifecycle/)
for the settings.

| Exercise | What to verify |
| --- | --- |
| Start `mesh-llm serve --headless` without startup models | The management API stays up and `GET /v1/models` can return an empty list. |
| Set `lifecycle.load = "on_demand"` for a model | The first request loads it. With an idle timeout configured, it can unload again. |
| Try an unavailable model | Compare `best_effort` and `fail_fast`. Record whether the process stays up and the startup error it reports. |
| Load and unload a local model | Check the local model list and send a request after loading. The node should remain running after unload. |
| Set and clear an activity override | Check `GET /api/runtime/activity` before and after. Confirm only coarse activity state is exposed. |
| Stop the test node | Check the child process and its listeners have exited. |

## Mixed-version lifecycle certification

Use the [owner-control commands](../USAGE.md#operator-commands) with the
target's explicit bootstrap endpoint. Exercise `load-model`, `ensure-model`,
`drain-model` and `unload-model` on a current target. Check both acceptance
and the eventual runtime state. Acknowledging an intent does not prove that a
model has loaded.

Repeat against a released target. Check which commands its version supports.
For older targets missing a command, distinguish a structured unsupported
response from a missing HTTP route or a failed connection. Record the
versions and outcome separately from the routed chat check.

## Single-machine testing with ephemeral keys

For manual tests, `MESH_LLM_EPHEMERAL_KEY=1` gives a serving process a separate
identity. Give each process its own API, console and QUIC ports. The automated
tests below use independent temporary homes and keep each node's test key
across restarts.

### 14. Forced split on one machine

On Linux, the [two-node smoke](../../../scripts/ci-two-node-split-smoke.py)
runs a coordinator and worker with a pinned layer package. It checks for two
distinct stage owners and a successful chat response. Run from the repository
root with the test ports free. Both nodes share the download cache.

```bash
just build backend=cpu
export MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR="$PWD/target/debug/native-runtimes"
SPLIT_MODEL=meshllm/Llama-3.2-1B-Instruct-Q4_K_M-layers@0d6f65863c57efa6fdd59d827eedd4f50e22cb27
python3 scripts/ci-two-node-split-smoke.py target/debug/mesh-llm "$SPLIT_MODEL" \
  --device CPU --hf-home "$PWD/target/split-hf"
```

#### Split startup + worker-loss recovery certification

In the same shell, run the [stage-loss smoke](../../../scripts/ci-split-stage-loss-smoke.py)
with the recovery deadline used in [CI](../../../.github/workflows/ci.yml).

```bash
python3 scripts/ci-split-stage-loss-smoke.py target/debug/mesh-llm "$SPLIT_MODEL" \
  --device CPU --hf-home "$PWD/target/split-hf" --recover-within 50
```

The script stops a worker during streaming. It checks that the partial answer
is never reported as complete, the coordinator can answer again locally, and
a new request succeeds across both nodes after the worker returns. This
checks CPU behavior on one machine. Qualify GPU backends and physical networks
separately.

#### Comparing split placements

1. Build the base and candidate with the same profile and native runtime.
   Record both SHAs, model SHA-256, device identities, ordered bandwidth
   measurements, context, lanes, memory caps, speculation and network RTTs.
   Keep these fixed across runs. Force a split and verify the same coordinator.
2. Start with a slow, high-capacity coordinator and a faster, smaller worker.
   Add a slower worker with more memory to exercise node selection. Capture
   the ordered node IDs, half-open layer ranges and fallback reason at startup.
   Verify every layer is covered once and each stage fits its own budget.
3. Warm up, then alternate builds for at least five matched samples per
   workload. Use identical prompts and generated token counts. Record time
   to first token, decode tokens per second after the first token, and
   per-stage busy time divided by steps over the same window. Report prefill
   separately when the counters allow it. Repeat with concurrent streams
   under `--strategy throughput` and measure aggregate output per wall second.
4. Remove the measurement from an unused worker, then from the coordinator.
   Check that the first run keeps the measured cut at the same workload and
   network target, and the second reports a capacity fallback. Match
   `missing_speed_nodes` to the short IDs of the selected owners without
   rates in `stages`. Check that the spare is absent. Repeat with a restrictive
   `--max-vram` and an explicit cut. Check the override log. Report
   variance, failures and actual selected cuts. Multiple processes sharing
   one GPU only test integration and cannot validate heterogeneous scaling.

### 15. Passive client on one machine

```bash
# Terminal 1
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M --port 9337 --console 3131

# Terminal 2, after saving the host's invite in invite.txt
mesh-llm client --join-file invite.txt --port 9338 --console 3132
```

List models at `http://localhost:9338/v1/models` and send a chat request
through the client on port 9338. Verify that the host answers and the
client does not load the model locally.

### 16. Release host/runtime/product boundary

For release, installer, SDK, or packaging changes, validate the three layers
without relying on a pre-existing user runtime:

```bash
just release-host-build
# Put a Skippy runtime bundle for this platform in dist/native-runtimes;
# runtimes are built in the Skippy repository.
product_out="$(mktemp -d)"
just release-bundle "v$(./target/release/mesh-llm --version | awk '{print $NF}')" "$product_out"
```

Required evidence:

- `scripts/check-host-imports.sh` reports no rejected backend imports for
  `target/release/mesh-llm`.
- Extracting the product archive yields one host, one runtime tree,
  `product-manifest.json`, and `host-imports.json`; all recorded digests match.
- With isolated `HOME`, XDG cache, and
  `MESH_LLM_NATIVE_RUNTIME_CACHE_DIR`, the extracted host passes `--version`,
  `--help`, and `runtime list`. The adjacent runtime is listed and the isolated
  cache remains empty.
- A product with an incompatible MeshLLM version or Skippy ABI is rejected
  before loading.
- `client --auto --log-format json --no-console` starts without a native
  runtime or GPU driver, emits a real ready event, and the noninteractive
  service probe stops cleanly on SIGTERM (Unix) or CTRL_BREAK_EVENT (Windows).

Run the command-surface smoke on every product platform without device
passthrough. Separately qualify backend loading and a minimal operation on
suitable CUDA, ROCm, Vulkan, or Metal hardware. Preserve unique temp paths and
ports and verify process/listener cleanup.

## Native model hot loading

The opt-in [live hot-loading test](../../crates/mesh-llm/tests/native_hot_load_live.rs)
starts the shipped Mesh binary with isolated user/runtime directories and temporary
loopback ports. It requires a real local causal GGUF and a compatible packaged
native runtime; it does not mock model loading or use an external model server.
It expects the 144,811,072-byte SmolLM2-135M-Instruct Q8_0 fixture pinned
in [CI](../../../.github/workflows/ci.yml). From the repository root on Linux,
download it to the build directory and check the digest before running the test.

```bash
just build backend=cpu
export MESH_LLM_HOT_LOAD_TEST_GGUF="$PWD/target/SmolLM2-135M-Instruct-Q8_0.gguf"
curl -fL https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/9e6855bc4be717fca1ef21360a1db4b29d5c559a/SmolLM2-135M-Instruct-Q8_0.gguf \
  -o "$MESH_LLM_HOT_LOAD_TEST_GGUF"
printf '%s  %s\n' c4a3dd037301b6ecea31d6da37f5cd793ead920dd5ddfe6d589294628d6ce66a \
  "$MESH_LLM_HOT_LOAD_TEST_GGUF" | sha256sum --check - &&
MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR="$PWD/target/debug/native-runtimes" \
  cargo test --locked -p mesh-llm --test native_hot_load_live -- --ignored --nocapture
```

If the fixture is already available, set `MESH_LLM_HOT_LOAD_TEST_GGUF` to
its absolute path and skip the download. The default location is
`$HOME/.models/SmolLM2-135M-Instruct-Q8_0.gguf`. The test checks the size
and GGUF header. The checksum command above verifies the contents.

The test selects CPU execution, disables relays, and uses strict local model resolution with
prefetch disabled. It verifies an initially empty runtime, token generation on
the first HTTP request, idle removal of the native instance, closure of its
backend port, preservation of the disk weights, and generation through a new
instance on the second request while the original Mesh process remains alive.

Ordinary package tests compile this test but leave it ignored because runtime
and weight assets are external prerequisites. Explicit execution fails if the
GGUF, runtime, generation or lifecycle checks are unavailable or incorrect;
missing prerequisites never count as a live pass. Startup/state waits and
inference requests have deadlines, and the child process is reaped on success
or failure. Child logs are included in startup, state and generation failures.

## Deploy to remote node

On macOS or Linux, `just bundle` prepares a portable host and runtime for
the build platform. Follow the deployment guide for the target machine
([macOS](../../../.agents/skills/deploy-macos/SKILL.md),
[Linux GPU](../../../.agents/skills/deploy-linux-gpu/SKILL.md) or
[Windows](../../../.agents/skills/deploy-windows/SKILL.md)).

## Cleanup

Stop each foreground node with Ctrl+C and check that its test ports are free.
Use `mesh-llm stop` only when you intend to stop all tracked instances in the
selected runtime root.
