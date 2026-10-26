# Pinned reference adapter options, 2026-10-26

## Decision

The inspected NInfer interfaces cannot supply both the exact raw prompt-ID input
and the existing `raw-ids-call-return-v2` clocks to a Rust-only adapter without a
new boundary into the C++ Engine. The public C++ API supports raw input and raw
generated output, but no Engine C ABI was found. The existing HTTP server and
benchmark do not expose the missing input vector or the required public-return
clock. Existing logging and NVTX instrumentation do not close either gap.

This is a source-backed blocker, not a completed adapter or a proposal to weaken
the contract. No C++ wrapper is authorized by this finding. A timed-out question
does not authorize one, and ordinary/MTP exact identity remains required. The
reported reference divergence at output index 44 remains a separate unresolved
identity observation in `reference-self-consistency.md`.

## Evidence identity and limits

Parent supplied a read-only copy of `include/`, `src/`, and `bench/` from
`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b` and reported actual HEAD
`2c94555b8a74c3feff25df8a50b767c22961e559`. Inspection began after the parent
reported copy completion with exit 0. The local root is
`/tmp/ninfer-parity-ulw.eusdSw/ninfer-pinned-interface/`. All NInfer file:line
references below are relative to that root; Rust references are repository paths.

The following complete copied files were independently hashed in this audit and
match the existing `reference-contract.json` source digests:

| NInfer file | SHA-256 |
| --- | --- |
| `include/ninfer/engine.h` | `6f7f0553cae4b54399d4728295f6585441efc2ee0e34c9df3ccff9931d98aab8` |
| `src/runtime/engine/engine_requests.inl` | `1d3cba51a8ec0d98a6f0bcc66fdb646d2f39e629585c5cdb442260ba3faf3f7d` |
| `src/serve/request_log.cpp` | `316f25874134187691e26e999fbaefddba47165b9a3d76a671991cc9e4fc8c1e` |
| `bench/inference/ninfer_bench.cpp` | `482dbe8d83034e228ffb4768e449dedbf242bb2c7be94e06b9a6cbf7de9b4603` |

Also read the current three requested ledger entries, `request-clock-contract.md`,
`reference-contract.json`, the cached `reference-interface.md` and
`reference-implementation.md` under the temporary evidence root, and the Rust
baseline and receipt validation code. Historical timing findings at the older
`d44ab584` pin were context only; the conclusions below use the copied current
pin. No binary symbol table, build configuration, debug information, or active
trace was inspected. Source presence alone does not prove a particular binary
contains usable profiling hooks. Parent owns binary qualification and integration.

## Required observations

The frozen contract requires actual prompt IDs, not text equivalence or a token
count. It times entry before raw preparation or session acquisition through
synchronous complete-result return, excluding serialization. Warmup and measured
requests share a monotonic origin and process.

The actual collector checks vector equality, SHA-256 equality, and prepared count
in `tools/xtask/src/specialize/parity_contract/collect.rs:52-57`. It checks positive
call-return timestamps and exact subtraction at `collect.rs:67-74`, and the
same-process warmup join and ordering at `collect.rs:99-113`. Receipt fields are
defined at `tools/xtask/src/specialize/parity_contract/model.rs:120-150`.
The local raw importer additionally checks retained-output counts and ordered
first/last accepted-output clocks at
`tools/xtask/src/specialize/parity_contract/raw.rs:149-166`. Its timing requirements
must not be silently replaced by client-visible SSE timestamps.

## Interface findings

### Public Engine supports the data, but only as C++

`include/ninfer/engine.h:73-78` declares:

```cpp
PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                              bool allow_prefix_identity = true) const;
std::vector<TokenId> tokenize_text(std::string_view text) const;
```

`TokenId` is `std::int32_t`, `include/ninfer/types.h:22`. Checked conversion is
required before using the collector's nonnegative u32 little-endian hash format.
`src/models/common/qwen/frontend/frontend.cpp:846-866` validates each raw token
against the checkpoint vocabulary, moves the supplied vector into prepared data,
assigns positions, and applies the prefix-identity argument. It does not template
or retokenize this vector. `engine.cpp:250-266` wraps that operation and enforces
the logical context limit. Raw preparation selects `SamplingMode::Thinking`;
it is not a raw-input chat-template thinking-off switch.

`PreparedPrompt::summary()` exposes only `PromptSummary`, whose fields are
`starts_in_reasoning`, `prompt_tokens`, and `has_media`,
`include/ninfer/types.h:572-576`. There is no public prepared-vector getter.
`tokenize_text` returns artifact-tokenizer raw-text IDs without a chat template,
as documented at `engine.h:77-78`; it is not proof of the IDs from a separate
chat-preparation call. A caller using `prepare_tokens` can retain the actual
submitted vector, but an HTTP caller cannot read it through these methods.

`Engine::generate` is declared at `engine.h:100-102`. Its implementation at
`src/runtime/engine/engine.cpp:388-394` selects Aggregate or Streaming and calls
`submit(..., {}).wait(...)`. `GenerationHandle::wait`, `engine.h:49` and
`engine.cpp:136-140`, returns a `GenerationResult` synchronously.
`include/ninfer/types.h:764-777` exposes `generated_token_ids`, finish reason,
prompt summary, content/reasoning, and request statistics. A supported native
caller could stamp entry before `prepare_tokens` and return immediately after
the complete result comes back, before reporting. Those external stamps are not
already fields of the result.

The owners are move-only C++ classes with private `std::unique_ptr` or
`std::shared_ptr` implementation storage, `engine.h:12-56,59-68,112-114`.
Their calls pass STL containers and return nontrivial C++ objects. The runtime
target is explicitly `add_library(ninfer_engine STATIC ...)`,
`src/runtime/CMakeLists.txt:15-32`. Shared `ninfer_core`, `ninfer_cpu`, and
`ninfer_ops` targets do exist, but they are not a public Engine C ABI. See
`src/core/CMakeLists.txt:1-14` and `src/ops/CMakeLists.txt:2`.

A search across copied include/src/bench for C linkage/export markers found no
Engine C API. The two `extern "C"` blocks found are foreign decoder-header
includes in `src/media/decode/decode.cpp:4-12` and
`src/media/decode/jpeg.cpp:6-9`, not exported inference entry points. Loading a
shared dependency or hand-declaring mangled Engine methods as Rust `extern "C"`
would not supply a supported calling, ownership, exception, or result ABI.

### Internal clocks are useful, but do not timestamp public return

`include/ninfer/types.h:649-653` exposes cumulative live timing observations with
generated count, prompt elapsed ns, and generation elapsed ns. They are C++
`OutputSink` virtual callbacks, `types.h:655-662`. Live timing requires Streaming;
observation controls and first-token/scheduling callbacks are at
`types.h:699-721`. Scheduling observations include `steady_ns`,
`types.h:685-696`, but represent named lifecycle transitions, not caller entry
and result-return stamps.

`src/runtime/engine/engine_requests.inl:100-137` captures first/last accepted
commit times and generates those relative observations. `:362-398` moves raw
output IDs into the result, records execution-kind phase sums, and freezes total
as preparation duration plus time since submission. Then `:399-415` resets
sequence/lane/residency/budget owners, publishes the result, and notifies the
consumer. The total therefore stops before these steps and before the consumer's
public `wait()` return. Adding it to an inferred entry stamp cannot recover the
missing return boundary. Execution phase sums cannot recover it either.

### Existing server exports generated IDs, not prepared prompt IDs

`src/serve/generation_service.cpp:391-443` acquires request lifetime, handles
service preparation, invokes `engine_->prepare(PromptInput, control)`, and
submits. This is chat/message preparation, not `prepare_tokens`.
At `:502-517`, it waits for the result, moves generated IDs into the outcome, and
retains separate service-preparation duration.

The existing JSONL `request_done` includes `result.generated_token_ids`, prompt
and completion counts, reuse statistics, and finish reason at
`src/serve/request_log.cpp:641-663`. Its timings at `:664-670` are prepare, TTFT,
vision, prefill, decode, and total, with service preparation added where shown.
There is no actual prepared prompt-ID vector or external result-return timestamp.
The general log timestamp is Unix milliseconds, `request_log.cpp:147-153`, not
the required shared-origin monotonic call-return clock.

The optional `request_scheduling` JSONL does export `steady_ns` and `elapsed_ns`,
`request_log.cpp:599-620`, enabled by
`src/serve/http_server.cpp:255-262`. These remain scheduling-transition clocks.
`request_start` is emitted after `service_->prepare` returns, as shown in
`src/serve/openai_chat_http.cpp:50-76`; it cannot be the before-preparation entry.

Chat responses expose `timings.prompt_ms` and `predicted_ms` from engine prompt
and generation wall durations, `src/serve/openai_chat_response.cpp:92-109`.
`predicted_n` counts generated tokens, and rate calculation uses count minus one,
`:55-72`. These are valid accepted-output wall attribution, not the missing
call-return endpoints or input-ID proof. Streaming per-token timings and prompt
progress are selected at `src/serve/openai_chat_http.cpp:44-49` and do not add
raw IDs.

The registered routes are enumerated at `src/serve/http_server.cpp:428-484`.
Neither a raw-ID generation route nor a prepared-vector export is present.
`/v1/messages/count_tokens` calls `count_prompt_tokens` and emits a count,
`src/serve/anthropic_messages_http.cpp:17-24`.
`/v1/responses/input_tokens` does the same after resolving input,
`src/serve/openai_responses_http.cpp:535-546`. Neither returns IDs. Responses
input-item retrieval is not a prepared token-vector getter.

### Existing benchmark cannot be converted by Rust postprocessing

`bench/inference/options.h:7-13` permits only Prompt or Messages input.
`options.cpp:10-13,36-39,62` accepts `--prompt` and `--messages`, not a raw-ID
corpus flag. `ninfer_bench.cpp:118-130` constructs those text/message inputs.
The benchmark prepares them at `:65-66` before its wall timer starts at `:72`.
The timer wraps submit plus wait at `:73-78`, so it excludes preparation even
though it includes synchronous result consumption. JSON reports preserve only
prompt/output counts, finish reason, internal duration fields, and content or
reasoning, `bench/inference/report.cpp:277-293`. The output vector is used only
for its size there. Warmup results are discarded at `ninfer_bench.cpp:147-150`.
No Rust report parser can restore these omitted observations. The README's older
raw-corpus claims are not implemented by these inputs and reports.

### Existing NVTX/debug paths do not close the gap

The source already contains NVTX calls. `src/core/nvtx.h:232-244` gives events a
single unsigned u64 payload and a registered name; `:247-284` defines scoped and
ownership-lifetime ranges. `Engine::prepare_tokens` uses `FrontendPrepare` with
the vector length as payload, `src/runtime/engine/engine.cpp:250-253`. Ordinary
`Engine::prepare` uses the range without an ID payload, `:235-236`. Neither
records the contents of the vector.

The `generate` async range is a `RequestRecord` ownership range carrying request
identity, `src/runtime/engine/request_record.h:138-148,178-179`. It starts when
the request record is constructed after frontend preparation, and follows object
ownership across worker and consumer threads. It is not an explicit range from
before raw preparation through the public return. A profiler can report range
times, but cannot turn this ownership interval into the required call boundary.
The existing benchmark's `--profile-measured` capture likewise excludes
preparation, `bench/inference/ninfer_bench.cpp:65-78`.

Searching runtime debug/trace/dump calls found no token-vector dump or public
return-clock log. Product logging supports trace/debug levels, but the relevant
debug calls describe startup/context costs, not prompt IDs,
`src/product/logging/startup_log.cpp:211-217,253,293-300`. Raising verbosity
cannot produce values that these paths never serialize. No already-compiled
trace was examined, and debugger memory scraping or ABI interposition is not an
established interface or a qualified Rust-only alternative.

## Rust baseline and smallest implementation path

The existing Rust HTTP adapter at `tools/xtask/src/specialize/baseline.rs:67-80`
starts a client `Instant` before `execute_request`. At `:287-320` it posts JSON
to `/chat/completions`; at `:324-338` it timestamps SSE receipt and waits for
`[DONE]`. `tools/xtask/src/specialize/observations.rs:12-37,42-82` retains JSON
events, usage, server timing fields, visible-delta time, and total client time.
These clocks include HTTP request serialization, transport, service work, and
response consumption. They do not witness the Engine call's return. The adapter
has no engine-local vector or return-clock channel to parse.

No qualified Rust-only reference producer is established by the inspected
interfaces. This is a finding about the copied interfaces, not a proof that Rust
cannot interoperate with C++ through some other boundary. No such boundary is
present or authorized here. The smallest useful Rust-only work
would be a diagnostic importer for existing JSONL generated IDs and server/SSE
timing attribution, with an explicit INCOMPLETE verdict for absent prompt IDs and
call-return stamps. That would preserve self-consistency evidence only; it would
not unblock parity. No such importer is implemented here.

To unblock the primary comparison while retaining this contract, the reference
needs an authorized supported boundary that accepts or exposes the actual raw
vector and records entry before preparation and return after complete typed
result consumption. The public C++ `prepare_tokens` plus `generate` calls contain
the necessary mechanism, but reaching them requires a new native boundary or an
upstream interface change. Both are outside this task. Alternatively, the parent
can supply evidence of an already-existing qualified interface not present in
this copied source. No relaxation of input identity or timing follows from its
current absence.

## Validation and stop

The original audit read source and cached evidence, checked four complete source hashes,
and traced API producers through the existing Rust consumers and receipt checks.
It ran no Cargo, C++ compiler, GPU workload, SSH, service operation, or performance
test. No wrapper, parser, engine code, or existing evidence file changed. This
Markdown note is the sole authored artifact. Binary exports and live adapter
qualification remain unverified and parent-owned. The decision is complete at
the interface blocker; performance testing would not repair missing observations.

## Bounded continuation verification, 2026-10-26

The continuation read this note completely and verified the decisive claims
against the local copied `include/`, `src/`, and `bench/` at the root above. All
four SHA-256 values in the table were recomputed and match both the table and
`reference-contract.json:35-38`. That manifest records actual pin
`2c94555b8a74c3feff25df8a50b767c22961e559` at line 5. The copy's association
with that commit remains supplied provenance, corroborated by these four file
digests, not an independent verification of every copied file or of repository
HEAD. No git operation was used.

The blockers remain:

- No public Engine C ABI was found. Searching the copied trees for C linkage
  and export markers returned only the two foreign decoder-header blocks named
  above. The public declarations use move-only C++ owners and STL arguments
  and results, `include/ninfer/engine.h:12-114`; the Engine target is static,
  `src/runtime/CMakeLists.txt:15-32`. Static linkage alone is not proof of a
  missing C ABI; the declaration inspection and bounded search support that
  finding. Binary exports were not inspected.
- Raw input IDs are accepted unchanged by the C++ preparation path,
  `src/models/common/qwen/frontend/frontend.cpp:846-866`, but the HTTP service
  calls message preparation, `src/serve/generation_service.cpp:391-443`.
  Registered routes provide no raw-ID generation or prepared-ID export,
  `src/serve/http_server.cpp:428-484`. The JSONL generated IDs at
  `src/serve/request_log.cpp:641-663` prove output identity only.
- Internal total duration freezes at
  `src/runtime/engine/engine_requests.inl:396-398`, before resource resets,
  result publication, and notification at `:399-415`. The consumer processes
  pending observations before moving the result at `:94`, then runs its
  `ConsumerGuard` cleanup declared at `:9-14`.
  `GenerationHandle::wait` also owns a local implementation object until its
  return, `src/runtime/engine/engine.cpp:136-140`. Thus even result publication
  is earlier than public return. Neither internal total nor a scheduling
  transition timestamps that return.

Two scope corrections matter. First, the benchmark wall clock is one aggregate
interval over all submissions and waits in a repetition,
`bench/inference/ninfer_bench.cpp:72-78`, not individual request call-return
endpoints. Preparation precedes it at `:65-66`; warmup repetitions are discarded
at `:147-150`, and JSON retains counts instead of ID vectors at
`bench/inference/report.cpp:277-293`. Second, the Rust-only conclusion is limited
to these inspected interfaces. An uninspected binary or another interface is
unverified, not demonstrated absent everywhere.

The existing NVTX ranges do not change this conclusion. Raw preparation carries
only vector length, `src/runtime/engine/engine.cpp:250-253`; the generation range
follows request ownership, `src/runtime/engine/request_record.h:138-148,178-179`,
with lifetime-based range end in `src/core/nvtx.h:267-284`.

Only this note was edited. The continuation ran no SSH, Cargo, GPU workload,
service operation, compiler, or git command, and authorized no wrapper or
contract change. Historical Rust-consumer and divergence claims elsewhere in
this note were retained as prior evidence, not re-audited. The source-backed
conclusion is complete: these interfaces do not supply the required raw-input
proof and public-return clocks to the existing Rust adapter. The separate
reported output-index-44 divergence remains unresolved and was not retested.
