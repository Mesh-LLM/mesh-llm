# Documentation

Use this hub to find project guides that are not owned by a single Rust crate.

## Start here

| Need | Doc |
|---|---|
| Field-by-field `config.toml` reference | [Canonical configuration reference](https://meshllm.cloud/docs/configuration/config-reference/) |
| PR8 host-integration source/sink evidence | [CONFIGURATION_PR8_CLOSEOUT_AUDIT.md](CONFIGURATION_PR8_CLOSEOUT_AUDIT.md) |
| Install, run, service mode, model storage | [USAGE.md](USAGE.md) |
| Windows CUDA, WSL2, and LAN troubleshooting | [Windows and WSL2](WINDOWS.md) |
| Test a local GGUF without mesh networking | [Local development](USAGE.md#serve-a-local-gguf-for-development) |
| Serve chat, speech, and embeddings together | [Multi-model example](USAGE.md#serve-chat-speech-and-embeddings-together) |
| Private meshes, published meshes, public joining | [MESHES.md](MESHES.md#ownership-and-admission-control) |
| Local routing reputation and target cooldowns | [NODE_REP.md](NODE_REP.md) |
| Pin an API request to a provider, inspect prices, or exclude peers | [PROVIDER_SELECTION.md](PROVIDER_SELECTION.md) |
| SDK usage, examples, errors, lifecycle, platform support | [SDK.md](SDK.md) |
| Language-specific SDK examples | [Rust](sdk/rust.md), [Node.js](sdk/node.md), [Python](sdk/python.md), [Swift](sdk/swift.md), [Kotlin/Android](sdk/kotlin.md) |
| Run big models with Skippy layer splits | [SKIPPY_SPLITS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/SKIPPY_SPLITS.md) |
| Embedding, rerank, encoder-decoder, OCR, and audio models | [NON_CHAT_MODELS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/NON_CHAT_MODELS.md) |
| Contribute or publish layer package repositories | [LAYER_PACKAGE_REPOS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/LAYER_PACKAGE_REPOS.md) |
| Goose, Claude Code, OpenCode, Pi, curl, blackboard | [AGENTS.md](AGENTS.md) |
| Command-by-command CLI reference | [CLI user guide](https://meshllm.cloud/docs/reference/cli/) |
| Local request ledger, retention, artifacts, and maintenance | [LOGGING.md](LOGGING.md) |
| Automatic model selection and committees | [Virtual models](plugins/virtual-models.md) · [Mixture of Agents](design/MOA_GATEWAY.md) |
| Additional inference backends | [DwarfStar](plugins/dwarfstar.md) · [Flash-MoE](plugins/flash-moe.md) |
| Exo comparison | [EXO_COMPARISON.md](EXO_COMPARISON.md) |

## Skippy and skippy-model-package docs

| Doc | What it covers |
|---|---|
| [skippy/FAMILY_STATUS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/FAMILY_STATUS.md) | Certified family and split status |
| [skippy/NEW_MODEL_ONBOARDING.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/NEW_MODEL_ONBOARDING.md) | New-model split/certification intake checklist |
| [skippy/FAMILY_QUALIFICATION.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/FAMILY_QUALIFICATION.md) | Family qualification workflow |
| [skippy/TOPOLOGY_PLANNER.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/TOPOLOGY_PLANNER.md) | Stage topology planning behavior |
| [skippy/CONFIGURATION.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/CONFIGURATION.md) | Authoritative operator matrix for Skippy config keys and rejection boundaries |
| [skippy/PROMPT_CACHE.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/PROMPT_CACHE.md) | OpenAI prompt-prefix cache behavior, defaults, telemetry, and benchmark flow |
| [RECEIPTS.md](RECEIPTS.md) | Experimental inference receipts on a Mesh node: turn them on, name a model so that the node can audit it, read the verdicts, lift a block. Serving and auditing with Skippy, the four outcomes, the HTTP API and troubleshooting are in the [Skippy guide](https://github.com/Mesh-LLM/skippy/blob/main/docs/RECEIPTS.md) |
| [skippy/PIPELINED_VERIFY_WINDOW.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/PIPELINED_VERIFY_WINDOW.md) | Native MTP, anchored N-gram extension, VerifyWindow protocol, pipeline behavior, and telemetry |
| [skippy/SUFFIX_NGRAM_PROPOSER.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/SUFFIX_NGRAM_PROPOSER.md) | Long exact-suffix proposer design, invariants, telemetry, and benchmark contract |
| [skippy/DATA_FLOW.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/DATA_FLOW.md) | Stage data flow and transport details |
| [skippy/LLAMA_PARITY.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/LLAMA_PARITY.md) | Remaining llama.cpp parity queue |
| [specs/layer-package-repos.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/LAYER_PACKAGE_REPOS.md) | Manifest schema and package artifact rules |
| [specs/mesh-setup-installer.md](specs/mesh-setup-installer.md) | Bootstrap installer and `mesh-llm setup` ownership boundary |
| [specs/private-routing.md](specs/private-routing.md) | `@private`/`@incognito` requests that stay on your own nodes, and how to list them |
| [specs/request-tiers.md](specs/request-tiers.md) | Serving local and owned requests before mesh requests: tiers, admission order, KV eviction and cache isolation |
| [Skippy README](https://github.com/Mesh-LLM/skippy/blob/main/README.md) | Runtime ownership, build, and release entry point |

Use [SKIPPY_SPLITS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/SKIPPY_SPLITS.md) for Skippy split-serving workflows.

## Other references

| Doc or directory | What belongs there |
|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | Historical benchmark numbers from before the engine moved to Skippy |
| [SWARM_CAPTURE.md](SWARM_CAPTURE.md) | Opt-in local debug capture for mesh membership and connection diagnostics |
| [design/](design/) | Architecture notes, protocol design, testing playbooks, carried llama.cpp patch documentation |
| [design/NATIVE_RUNTIMES.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/NATIVE_RUNTIMES.md) | Native runtime artifact packaging, exact version matching, resolver behavior, and SDK/autoupdater ownership |
| [design/NODE_OWNER_IDENTITY.md](design/NODE_OWNER_IDENTITY.md) | Owner identity, trust policy, and how owner trust stays separate from release attestation |
| [design/RECEIPTS.md](design/RECEIPTS.md) | Inference receipts in Mesh: which turns a node audits, what it holds a peer to, and what a verdict costs a peer. The protocol, what a pass proves, the threat model and the measurements are in the [Skippy design](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/RECEIPTS.md) |
| [design/TRUST_TIERS.md](design/TRUST_TIERS.md) | Request trust policy and tiers. Only `any` and `receipts` are built |
| [design/EMITTER_HOOKS.md](design/EMITTER_HOOKS.md) | Inventory of hook, callback, and emitter surfaces plus readiness ownership. |
| [plugins/](plugins/) | Plugin architecture, web UI projection contract, exemplars, and implementation planning |
| [plugins/inference-evidence.md](plugins/inference-evidence.md) | What the host's inference facts and receipt audits do and do not show. The plugin's half is [evidence guarantees](https://github.com/Mesh-LLM/capsules-plugin/blob/main/docs/EVIDENCE-GUARANTEES.md) |
| [plans/](plans/) | Narrow implementation plans that are not yet general design docs |
| [specs/](specs/) | Focused behavior specs for individual features |
| [specs/inference-audit-conformance.md](specs/inference-audit-conformance.md) | Draft bar for re-checkable behavioural audits: reference identity, scoring setup, thresholds, verdicts, audit corpus, records |
| [design/OPENAI_GUARDRAILS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/OPENAI_GUARDRAILS.md) | OpenAI guardrail rollout defaults, v1 limits, telemetry privacy, and evidence scaffolding |

Per-crate docs stay with their crates. The main binary crate overview lives at
[../crates/mesh-llm/README.md](../crates/mesh-llm/README.md), and the web
console/embedded asset crate overview lives at
[../crates/mesh-llm-ui/README.md](../crates/mesh-llm-ui/README.md).
Shared protocol-facing model/type ownership lives at
[../crates/mesh-llm-types/README.md](../crates/mesh-llm-types/README.md).
Shared owner identity and envelope crypto lives at
[../crates/mesh-llm-identity/README.md](../crates/mesh-llm-identity/README.md).
Shared wire protocol ownership lives at
[../crates/mesh-llm-protocol/README.md](../crates/mesh-llm-protocol/README.md).
Shared routing target ownership lives at
[../crates/mesh-llm-routing/README.md](../crates/mesh-llm-routing/README.md).

Developers migrating from backend-linked release commands should use the
host/runtime/product commands in
[design/NATIVE_RUNTIMES.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/NATIVE_RUNTIMES.md#build-and-release).
Installed and portable products keep their selected runtime beside the neutral
host or in the documented package-owned directory, with the user cache only as
a fallback.
