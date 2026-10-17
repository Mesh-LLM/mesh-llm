# Repaired collector archive QA: PASS

Remote evidence: `carrack.patio51.com:/tmp/accepted-output-repaired-qa-20261017.AVsOIQ`.
Fresh byte-preserving copy of the current local collector, 19 files. No collector
or product edits. The complete previous failed HurMRI replay remains untouched;
historical-before.json and historical-after.json match across its 1461 files.

| Check | Observed |
| --- | --- |
| Successful instrumented ours | 52/52 rc0 |
| Measured NInfer | 245/245 rc0, 245 warmup trials excluded |
| Normalized independent checks | 297/297 |
| Controls | 52/52 rc1, empty stdout, missing committed_output_timing |
| Intentional output=1 probes | 2/2 rc1, empty stdout, ours requested output >=2 |
| Malformed task-owned copies | 10/10 rc1, empty stdout |
| Copied-code unit tests | 31 passed, 0.138 seconds |
| CLI help | rc0 |
| Original archives | All 3391 file hashes unchanged |
| Replay and independent audit | Both rc0 |

No unexpected failures occurred. The historical two archive admission failures
are resolved for this copied collector. Plain omissions now admit; nested MTP
mode is still checked. Real startup `fp8-e4m3-row256` maps to semantic `fp8` with
no relabeling of BF16/FP8 receipts or expectation changes to bypass failures.

## Coverage

Ours retains graph/eager, plain/MTP1/MTP4 tails 2..6 and 256, eight chunked
8192-token prompts with observed max_rows 2048, four pending-EOS singleton
receipts, four short-EOS receipts retaining two tokens, and two MTP4 FP8 cases.
Observed decode graph modes are 26 on and 26 off. All four singletons have zero
wall, null rate, and throughput_eligible=false. The other 293 normalized outputs
are throughput eligible. MTP decode_interval_count was not assigned plain timing
semantics.

NInfer covers seven observed profiles with 35 measured sets each: BF16 and FP8
off/MTP1/MTP4 use proposal_head full; fastest is observed MTP4 FP8 with optimized
proposal_head. Startup settings, not profile labels, bind mode/KV/capacity.
Every measured request was selected independently from actual request records
using map max_tokens=256, distinct from warmup count 6. This supplied/corroborated
association is NOT an independently proven trial/server join or token-ID identity.

The independent audit checks real SSE ordering on all 245 sets. Each has one
terminal timing record, matching finishes before timing, and no content,
reasoning, or tool output after timing. The new float32 optional sampling cases
are covered by the copied unit tests; no archive sampling mutation was needed.

## Negative mutations

All copies are task-owned and all stdout files are empty. Exact stderr below
includes a final newline. Full argv and hashes are in cli/*.json.

| Mutation | Exact stderr |
| --- | --- |
| Missing clock | `collect: invalid or inconsistent wall_seconds\n` |
| Altered stored rate | `collect: invalid or inconsistent rate\n` |
| Boolean output count | `collect: invalid or inconsistent output_tokens\n` |
| Changed request body | `collect: invalid or inconsistent request_body\n` |
| Warmup request selection | `collect: invalid or inconsistent requested_output_tokens\n` |
| Late content, reasoning, or tool output, three copies | `collect: invalid or inconsistent output after terminal SSE timing\n` |
| Contradictory finish before or after timing, two copies | `collect: invalid or inconsistent SSE finish reason\n` |

## Evidence and reproducibility

results.json and cli/*.json record exact argv arrays, rc, stdout, stderr, and all
collector input SHA-256s, including expectation files. Separate stdout/stderr
files retain exact bytes. collector-before.json hashes the copied tree;
tool-hashes.json hashes Python, curl, and systemctl. verified-artifacts.json
hashes the actual model/PTX against archived pins. Originals and historical
before/after manifests retain full path/hash bindings. raw-manifest.json hashes
all retained task files except itself.

Independent verification imports no collector logic. It checks normalized
settings/counts, actual source clocks, rate arithmetic, source hashes,
eligibility, singleton rates, and commit groups. Both engines retain
cross_engine_qualified=false. The SSE positions and observed settings are in
sse-audit.json and coverage.json. Expectations derive ours settings from plan,
prompt bytes, and pinned artifacts, and NInfer settings from map/startup/request
records. All raw receipts remain in their original archive locations.

Reproduction uses a new task-owned directory with collector/, replay.py, and
audit.py copied from this run, then:

```bash
python3 -B NEW/replay.py NEW > NEW/replay.stdout 2> NEW/replay.stderr
python3 -B NEW/audit.py NEW > NEW/audit.stdout 2> NEW/audit.stderr
```

replay.py is 231 pure LOC, in the 200..250 warning band; split added future
coverage into a separate audit rather than growing it. audit.py is 75 pure LOC.
Their responsibilities are bounded archive replay and independent raw audit.
They use stdlib and real CLI subprocesses. No collector validation is imported.
These are QA scripts, not a new product framework. LSP was unavailable because
basedpyright installation was previously declined; no type-check pass is claimed.

## State and limits

Health GET :1235/health returned HTTP 200 with {"status":"ok"} before and after.
Read-only unit queries stayed identical: ninfer-qwen38.service active/running,
MainPID 3024035; battlecity-comfy.service inactive/dead, MainPID 0. All owned
processes ran synchronously and were reaped. No GPU lock, GPU work, inference,
benchmark, Cargo, service control, dependency install, git write, commit, or
repository evidence copy occurred.

Completion policies remain different: ours host-commit-with-possibly-queued-maintenance;
NInfer synchronized-commit-tail. This QA makes no qualification, speedup,
cross-engine equivalence, source-to-binary equivalence, or token-ID identity claim.
