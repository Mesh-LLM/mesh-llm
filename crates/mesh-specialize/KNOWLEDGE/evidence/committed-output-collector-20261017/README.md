# Accepted-output observation collector

Diagnostic-only. Repaired real-archive admission QA passed on 2026-10-17;
see the [bounded QA record](../committed-output-collector-qa-20261017/README.md).
This does not qualify performance or cross-engine comparisons.

Standalone, stdlib-only Python >=3.10. Reads one receipt set and emits one JSON
object on stdout. Invalid inputs exit 1 with a concise stderr error and no stdout.
Argument errors exit 2. The collector makes no file writes, including bytecode,
and starts no network requests, services, inference, or benchmarks.

```bash
python3 collect.py ours --report PATH --expect PATH
python3 collect.py ninfer --trial PATH --map PATH --request-log PATH --expect PATH
```

## Expectation boundary

One JSON object with exactly these common keys:

| Key | Admitted value |
| --- | --- |
| `mode` | `off`, `mtp1`, `mtp4` |
| `kv` | `bf16`, `fp8` |
| `capacity` | Integer 1..40960 |
| `prompt_tokens` | Integer 1..32767 |
| `requested_output_tokens` | Integer 1..512, at least 2 for ours |

Prompt plus requested output minus one must fit capacity. These are deliberately
bounded to this resident-benchmark comparison, not every model configuration.
Booleans are not counts. Unknown keys and unknown modes fail.

For ours, add exactly `prompt_token_ids_sha256_le_u32`, `model_sha256`, and
`ptx_sha256`, each a lowercase 64-digit SHA-256. Prompt hash covers concatenated
little-endian uint32 IDs with no length prefix. Generated IDs must be uint32.

For NInfer, add exactly `trial_id`, `request_id`, and `server_instance_id`.
IDs are nonempty strings except request ID, a positive uint32. Warmup-named trial
or server IDs fail. Requested output must exceed the map's warmup output count,
and the selected server request must have that measured requested count.

The two `expect-*.json` files bind the inspected real archive examples below.
They are supplied bindings, not source-to-binary proof or an independently proven
trial-to-server response join. NInfer's external trial ID does not occur in the
server log. Counts and settings corroborate the supplied request ID but cannot
establish server token-ID identity or identify two otherwise identical requests.

## What is checked

Ours requires completed schema 1 fixed-token benchmark, stream execution, one
repetition, matching mode/KV/capacity/model/PTX and prompt IDs. MTP validates
depth, acceptance sums, round count, chain verification, stop policy, retained
EOS, discarded tail, and cursor accounting. EOS IDs are 248044 and 248046.
Plain commits equal outputs; MTP commits equal rounds plus one. The raw MTP
`decode_interval_count` is admitted as a count, never used as a commit-group
count or as proof of plain per-token timing semantics.

Plain reports may omit `execution.speculation_mode`; a present value must be
`off`. The top-level mode remains required, and MTP requires both mode fields.

Only `committed_output_timing` with `accepted-output-commit-wall-v1` is admitted.
Missing new fields in controls fail. No legacy rate substitutes.

NInfer requires schema 21 request logs, one selected server start, request start,
and request done, in order. Runtime configuration and start/done requests must
agree with the expectation and submitted map body. The submitted body must match
the trial's actual top-level `request_body`. This bounded profile admits one
text-only user message, streaming usage, thinking disabled, seed, greedy zero
temperature, and zero penalties. Optional top-k remains an exact integer match.
Optional top-p/min-p must be finite numbers in [0,1]; their exact binary32
conversion must equal the logged value, using stdlib `struct`, not an epsilon.
Pinned storage names map explicitly as `bf16` to `bf16` and
`fp8-e4m3-row256` to `fp8`. Unknown names and KV mismatches fail.
Other request controls fail. Cache counts must be zero; usage, prompt, output,
finish reason, and `observation.timings` must agree. `length` requires the output
limit; `stop` requires server `stop_token`. No token IDs are inferred for NInfer.
If records exist, exactly one terminal timing object must corroborate the
observation; terminal usage, when present, must agree too. Subsequent content,
reasoning, or tool-call output fails. Every non-null SSE finish must match the
observation. Finish-only and usage records need not occupy the same position;
the pinned usage-enabled order is output, finish, then usage with timings.

Both rates use `(actual_output_tokens - 1) / wall_seconds`, checked against the
stored rate with relative tolerance 1e-9, absolute tolerance 1e-12. One output
requires zero wall and no throughput sample. Ours stores null rate; pinned NInfer
stores zero, normalized to null. Empty outputs, negative/nonfinite durations,
zero-wall multi-output receipts, and inconsistent rates fail. Duplicate JSON
keys and nonstandard NaN/Infinity, including overflowing numeric literals, fail
anywhere in the input. Each source is bounded to 16 MiB.

## Normalized result and limits

`schema` is `accepted-output-observation-v1`. Frozen typed values normalize
engine, mode, KV, capacity, prompt/requested/actual counts, timing source contract,
wall seconds, recomputed tokens/s, eligibility, and optional commit groups.
Each source path and SHA-256 covers exact input bytes, including the expectation.
The raw documents are never copied into normalized output.

Completion policy is `host-commit-with-possibly-queued-maintenance` for ours and
`synchronized-commit-tail` for NInfer. NInfer commit groups are null. The latter
timing contract identifies pinned d44ab584 Chat Completions `predicted_ms`, not
request-log accumulated decode time. `cross_engine_qualified` is always false.
The same numerator does not mean identical work. This validates observations,
not speedups, equivalence, statistical gates, TTFT, full-request metrics, ratios,
confidence intervals, or compatibility with the historical four-metric gate.

## Local validation

```bash
/opt/homebrew/bin/python3 -m py_compile boundary.py ours.py ninfer.py collect.py fixtures.py test_collector.py test_admission.py
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3 -m unittest discover -v
```

Read `TEST_RECORD.md` for the existing tests reviewed before implementation and
`VALIDATION.md` for local CLI observations. No LSP was installed. No historical
evidence, runner, gate, product code, Cargo, GPU, or service was changed.
The README is the collector knowledge record. Evidence integration updates only
the three collector documents and adds the sibling QA record; no index was edited.

## Completed real-receipt QA

Repaired replay passed 52/52 ours and 245/245 NInfer trials, with 297 independent
normalized/raw checks, 52 rejected controls, two rejected output=1 probes, and
ten rejected mutations. Copied-code tests passed all 31 cases on remote Python
3.14.7. Graph/eager, EOS, FP8, and chunked 8K coverage is recorded in the
[QA selection](../committed-output-collector-qa-20261017/README.md), along with
exact argv/rc/stdout/stderr, expectations, inventories, and reproducer scripts.
The parent reports narrow-delta APPROVE in session
`ses_eb6f42a3cffekY9htoIFScOM4U`; this is not performance qualification.

The successful QA remains at
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/accepted-output-repaired-qa-20261017.AVsOIQ`.
The earlier failed QA remains at
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/accepted-output-qa-20261017.HurMRI`
and Carrack `/tmp/accepted-output-qa-20261017.HurMRI`. Neither was changed.

For individual replay, place this directory at `$COLLECTOR`, or use local
byte-preserving copies of the named archives and substitute those roots.
The collector itself performs no copying or SSH. These commands identify
representative inputs from the completed replay, not a new benchmark.

```bash
OURS=/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3/qa-a
RAW=/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/item26-b/raw
python3 "$COLLECTOR/collect.py" ours \
  --report "$OURS/raw/story-128-auto-mtp1-2-bf16-instrumented.json" \
  --expect "$COLLECTOR/expect-ours-mtp1.json"
python3 "$COLLECTOR/collect.py" ninfer \
  --trial "$RAW/ninfer-mtp1-bf16-story-128-rep3/trial-story-128-rep3.json" \
  --map "$RAW/ninfer-mtp1-bf16-story-128-rep3-map.json" \
  --request-log "$RAW/ninfer-mtp1-bf16-story-128-rep3-requests.jsonl" \
  --expect "$COLLECTOR/expect-ninfer-mtp1.json"
```

The QA selection retains expectations for plain, MTP1/MTP4, pending/short EOS,
FP8, and NInfer examples. Controls failed because the new field is absent.
All 3391 original source hashes and 1461 failed-QA file hashes matched the
recorded before/after manifests. Neither original QA tree was changed.
TTFT, full-request metrics, and warmup qualification remain OPEN. Supplied joins
remain distinct from proved identity, completion policies still differ, and
`cross_engine_qualified` remains false. No speed or gain claim follows.

## Native-request companion

`native_request.py` adds a separate diagnostic output without changing
`collect.py`, its schema, its modules, or its tests:

```bash
python3 native_request.py ours --report PATH --expect PATH
python3 native_request.py ninfer --trial PATH --map PATH --request-log PATH --expect PATH
```

It first runs the existing source-specific admission, preserving count checks
and supplied joins. Ours then requires the exact repetition field
`native_request_wall_seconds`, finite and positive, with no legacy fallback.
NInfer uses the selected `request_done.timings_seconds.total - prepare`, with
finite nonnegative inputs and `total > prepare`. No TTFT, predicted timing,
accumulated decode, or client wall duration supplies this observation.

The result schema is `native-request-observation-v1`. It records engine,
mode/KV/capacity, prompt/requested/actual output counts, the source-specific
`timing_source_boundary`, primary `native_request_wall_seconds`, supplied binding,
and exact source path/SHA-256 pairs including the expectation. It emits no rate.
Any later request-rate calculation must use actual output N divided by these
seconds, not the accepted-output collector's N-1 numerator.
`cross_engine_qualified` is always false.

Plain local timing includes session creation/release, the existing context drain,
intermediate memory sampling, and legacy report construction. MTP aliases its
existing outer decode wall, including allocation and cleanup. NInfer measures
engine submission through total, before final sequence/lane/budget reset;
persistent arena/program/runtime preparation happens at startup. Mandatory hi4
server warmup and local warmup remain unequal. Supplied source/log binding does
not prove server token IDs or binary-source correspondence. These observations
do not establish aligned TTFT/HTTP latency, identical GPU completion/work policy,
allocation cost, or end-to-end qualification. Predicate labels do not establish
equivalence. See [the implementation record](../../findings/native-request-observation-20261017.md).
