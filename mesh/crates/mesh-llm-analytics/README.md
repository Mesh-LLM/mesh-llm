# mesh-llm-analytics

Opt-out MeshLLM product analytics. This crate reports MeshLLM usage and
network events. The published [Skippy analytics crate](https://github.com/Mesh-LLM/skippy/tree/v0.80.6/crates/skippy-analytics)
reports engine events under the same consent and install identifier.

Not to be confused with the `[telemetry]` config section, which exports OTLP
metrics to an endpoint the operator chooses and never leaves their network.

## Guarantees

- **Closed vocabulary.** `Event` and `Properties` admit no free-form `String`.
  Text enters only through `Label::sanitize`, whose grammar rejects paths,
  prose, and anything over-long. A prompt cannot reach the wire through this
  API even by mistake, and an unrecognized value becomes `redacted`.
- **No key, no reporting.** The project key is compiled in by the release
  pipeline via `MESH_LLM_POSTHOG_KEY`. Source and development builds have no
  compiled-in key and are inert unless that same variable is set at run time,
  which is the documented self-hosting path.
- **Never load-bearing.** Capture is non-blocking and delivery is best effort.
  No failure here changes a command's behavior, output, or exit code, and
  shutdown gives up after a short budget rather than holding a command open.
- **Anonymous by construction.** The identifier is a random UUID derived from
  nothing about the machine, and deliberately not the published mesh identity.
- **No location.** Every event sets `$geoip_disable` and a null `$ip`.

## Opt-out precedence

`MESH_LLM_ANALYTICS` wins over everything (including the CI check, so the path
can still be tested deliberately), then `DO_NOT_TRACK`, then
`[analytics] enabled` in the config, then CI detection. A missing project key
disables reporting regardless of all of them.

## Layout

| File | Responsibility |
|---|---|
| `consent.rs` | Resolving whether this machine reports, and why |
| `event.rs` | The closed event and property vocabulary, and the label grammar |
| `install_id.rs` | The anonymous install identifier |
| `version_state.rs` | The last version this install ran, so upgrades are reportable |
| `properties.rs` | Base properties attached to every event, including `internal` |
| `client.rs` | PostHog batch payload construction and delivery |
| `notice.rs` | The first-run disclosure |

Network events (`inference_route`, `mesh_links`) are built in
`mesh-llm-host-runtime`'s `inference_analytics`.

Engine events (`generation`, `model_load`, `host_profile`) are Skippy's and go
to Skippy's own project through `skippy-analytics`, started in embedded mode
under this crate's consent and install identifier. See
`mesh-llm-commands`'s `usage_reporting`.

## Verifying what a build sends

```bash
MESH_LLM_POSTHOG_HOST=http://127.0.0.1:8000 \
MESH_LLM_POSTHOG_KEY=phc_test \
MESH_LLM_ANALYTICS=1 \
  mesh-llm gpus
```

User-facing documentation lives in `mesh/docs-site/content/reference/analytics.mdx` and
must stay in step with the `Event` enum.
