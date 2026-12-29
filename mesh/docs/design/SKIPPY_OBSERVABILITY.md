# Skippy observability through the SDK

**Proposal.** An embedded SDK node can retain recent Skippy metrics and traces for a UI, export them to an operator-selected OpenTelemetry collector, or do both. Standalone Skippy and embedded Mesh use the same Skippy capture path. Each host owns its destinations and lifecycle.

## Local runtime metrics

The first implementation exposes `runtime_metrics(serving_id)` on embedded SDK nodes. Each result describes one live local serving instance. The SDK reads the latest observation from the host's runtime data collector in process. Reads do not depend on an HTTP console or an inference request.

Skippy observes the native attention pool under the runtime lock and retains the capture timestamp when the lock is busy. The pool observation requires a single unified attention cache with measurable capacity. Older native bundles or runtimes without such a pool yield an absent gauge. Occupancy includes retained resident cells and counts shared cells once. Prompt reuse is a separate per-request measurement.

The frontend supplies active generation-admission permits and the depth of its generation admission queue. Aggregate decode rate measures tokens entering the text output collector, including accepted speculative tokens, over the latest wall-clock sampling interval. A measured idle interval has a rate of zero. An interval that has yet to be measured has no rate. Each loaded instance owns its counters and samples. Unload removes its snapshot.

This local path passes typed observations directly from serving. It adds no OTLP exporter or trace sink to the pinned Max runtime. The broader destinations and history below remain proposed.

### Validate an embedded build locally

Build and package the native library from the matching Skippy checkout.

```sh
LLAMA_STAGE_BACKEND=metal LLAMA_STAGE_LINK_MODE=dynamic just llama-build
SKIPPY_NATIVE_RUNTIME_ARCHIVE=0 scripts/package-native-runtime.sh \
  --backend metal --no-model-package-tool --out "$PWD/target/local-metal-bundle"
```

Use Mesh's `scripts/skippy-source.sh /path/to/skippy` to select those Rust
sources in a local checkout. Point `MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR` at the
directory passed to `--out`. The opt-in Rust SDK integration test uses a local
causal GGUF with a single native attention pool.

```sh
MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR=/path/to/skippy/target/local-metal-bundle \
MESH_LLM_NO_RUNTIME_DOWNLOAD=1 \
MESH_SDK_METRICS_GGUF=/path/to/model.gguf \
MESH_SDK_METRICS_STATE="$(mktemp -d)" \
cargo test -p mesh-llm-sdk --test runtime_metrics_live -- --ignored
```

## Where to attach

Skippy main added `TraceOptions::with_sink` and `TraceSink` in [the distributed tracing change](https://github.com/Mesh-LLM/skippy/commit/57cb69a6). A sink can receive completed spans, their events and links, and metric points. Mesh currently pins [an earlier Skippy revision](../../../Cargo.lock) and passes the legacy endpoint and level through [its Skippy adapter](../../crates/mesh-llm-skippy-adapter/src/load_options.rs) and [runtime options](../../crates/mesh-llm-host-runtime/src/runtime/run_auto.rs). Even on Skippy main, [`ModelLoadRequest::load_inner`](https://github.com/Mesh-LLM/skippy/blob/a3053685d580a03b72a508441d56280d97e1fc1a/crates/skippy-api/src/serving/lifecycle.rs) constructs telemetry with the legacy constructor. Route `TraceOptions` through that path as well as the embedded stage paths before updating the Mesh pin. The existing OTLP/HTTP sink exports spans. The new path needs explicit delivery for metrics as well.

```mermaid
flowchart LR
    SDK["SDK startup options"] --> Capture["Host-owned capture"]
    Skippy["Skippy model and stage instrumentation"] --> Sink["Skippy TraceSink adapter"]
    Sink --> Queue["Bounded ingress"]
    Queue --> Capture
    Capture --> Local["In-memory history"]
    Capture --> Export["OTLP/HTTP exporter"]
    Local --> UI["Built-in UI and native SDK reads"]
    Export --> Collector["Operator's collector"]
```

Add a Skippy-owned adapter for `TraceSink` bound to each producer's resource context when the host loads a model or stage. Its hot-path work is a nonblocking admission attempt for a bounded span or metric record. A worker applies the field policy and uses Skippy's existing encoding to build standard OTLP trace and metric batches. Preserve resource and instrumentation scope, timestamps, span IDs and parentage, events, links, and the metric point's type, units, temporality, and monotonicity. The SDK bindings carry configuration, query results, and status. They require no OpenTelemetry library or callback in the application's language.

Pass the capture handle through the standalone serving options and Mesh's embedded startup, model load and reload, and local stage creation paths. Keep the handle on the owning node or server so reloading a model keeps the same capture session. Skippy's native hooks, process span, and resource sampler currently have process-global state. Scope the producers used by this adapter to their owner before offering node-scoped capture across embeds or restarts. Process-wide instruments can be included only with explicit process scope when the owner can be identified without ambiguity. A shared process sample must never appear as a per-model or per-node measurement.

## SDK and UI contract

Add an optional `skippy_observability` section to embedded startup options. This shape is illustrative and applies to Rust, Node.js, Python, Swift, and Kotlin through one native implementation.

```json
{
  "skippy_observability": {
    "signals": ["metrics", "traces"],
    "local": { "enabled": true },
    "otlp": { "endpoint": "https://collector.example.com" }
  }
}
```

Omission disables the SDK capture. Local and OTLP destinations are independently opt-in. V1 uses a base OTLP/HTTP protobuf endpoint and appends `/v1/metrics` or `/v1/traces`. Optional credential headers are supplied at startup, require TLS, and are omitted from status and logs. Use the existing exporter dependencies and follow OTLP retry and partial-success rules. Queue or time limits can discard telemetry. Delivery may contain duplicates after a retry. [OTLP specification](https://opentelemetry.io/docs/specs/otlp/) · [OTLP exporter configuration](https://opentelemetry.io/docs/specs/otel/protocol/exporter/)

The first-party UI reads a bounded local history from its management API under owner authorization. A host application's UI can use the same read model through the native SDK. Expose these reads on the owning handle.

| Operation | Result |
| --- | --- |
| `observability_status()` | Enabled signals and destinations, capture and export health, last successful export, and drop counters by signal and destination. Capture disabled and unsupported are distinct states. |
| `recent_traces(cursor, limit)` | Summaries ordered by capture sequence with a bounded page size and an explicit expired cursor. |
| `trace(trace_id)` | A trace waterfall keyed by trace and span IDs. |
| `metric_series(query)` | Bounded recent metric samples selected by time range and supported series keys. |

The local UI can poll these reads in v1. Trace summaries show model, outcome, total time, and time to first token when instrumented. Detail shows parent and child spans as they arrive. Missing or late spans are possible because of sampling, retention, remote stages, or drops. The local history aggregates only metric types whose semantics it supports and preserves gaps, resets, and interval boundaries. External export carries the approved OTLP points without converting them to UI DTOs. Console and SDK reads have the same scope and retention semantics.

## Correlation and privacy

- Use Skippy's W3C trace-context parser and stage propagation. Preserve trace and parent IDs across the SDK or HTTP ingress, backend dispatch, and Skippy stage hops that carry them. Verify Mesh forwarding separately. A request routed to another node only yields that node's spans if the peer independently captures and exports them. Show incomplete local traces as partial. Keep trace IDs out of metric dimensions. [W3C Trace Context](https://www.w3.org/TR/trace-context/)
- Start with summary-level request spans and existing decode, scheduler, and KV occupancy metrics once their ownership is established. Decouple ordinary metric collection from debug tracing so selecting metrics does not turn on GPU command, per-token, or native debug spans. Use one capture decision for the supported spans of a request and enforce a local rate budget even when a caller marks a trace sampled.
- An explicit Skippy sink handles both local capture and export. The [Mesh `[telemetry]` metrics exporter](../plugins/telemetry.md) retains its metrics-only policy. Keep the new sink out of that exporter, routing inputs, and mesh gossip. The SDK capture reads its own configuration and does not inherit standalone debug sinks, collector settings, or arbitrary OTel environment attributes.
- Review and allowlist span, event, resource, and datapoint attributes before UI retention or export. Skippy's current default resource includes `machine.id` derived from the hostname and can merge arbitrary `OTEL_RESOURCE_ATTRIBUTES`. Use a fresh runtime instance ID and approved resource fields for this pipeline. Admit validated model, backend, and outcome labels. Omit prompt and completion content, token contents, tool payloads, prompt hashes, arbitrary error text, paths, endpoint URLs, stable hardware or node identifiers, and standalone log records. Apply the same policy to names, status messages, and nested values. [Skippy resource construction](https://github.com/Mesh-LLM/skippy/blob/a3053685d580a03b72a508441d56280d97e1fc1a/crates/skippy-serving/src/telemetry/resource_attrs.rs)

## Delivery and lifecycle

- Bound ingress by record count and bytes per signal. Bound local history by age and bytes, and cap trace and series cardinality. Evict expired or oldest local entries. Use an independent bounded exporter queue and a retry deadline so an unreachable collector cannot starve local capture or delay inference. Report rejected, dropped, and evicted data through status.
- Configure the worker before model loading so startup telemetry can reach it. Invalid explicit settings return a configuration error. Collector availability has no bearing on node readiness. Streaming inference, model unload, and cancellation must work when telemetry is off, slow, or full.
- On node shutdown, stop producers, drain admitted work within a deadline, then report delivered and dropped counts or a timeout. The capture owner closes the workers and clears the in-memory history. Existing CLI exporter options retain their compatibility behavior during migration.

## Delivery order and acceptance

1. **Skippy.** Wire the existing hook through public serving and stage creation, close the lifecycle constructor gap, and provide scoped summary spans and metrics. Exercise the adapter with an in-process sink and keep the standalone exporter behavior covered.
2. **Mesh and the native SDK.** Update the Skippy pin, wire the capture owner into embedded startup, and expose destination options, reads, and status. Cover local, external, both, and off with the same fixture. Test a real streaming request and split-stage parentage, slow and unavailable collectors, partial success, queue overflow, model reload, and embed shutdown and restart. Decode actual outbound protobuf and inspect the local read model for private-field exclusion. Prove a collector outage does not affect inference latency or local UI updates under load.
3. **First-party UI and SDK parity.** Bind the management routes to the same read model and deny access to callers outside the owner boundary. In all five SDKs, exercise the same native API revision and maintain examples for local capture, OTLP export, and shutdown. Cover remote requests and older runtimes so the UI represents missing data accurately.
