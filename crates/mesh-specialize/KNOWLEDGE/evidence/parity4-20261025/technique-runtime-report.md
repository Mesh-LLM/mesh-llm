# Technique runtime producer

Implemented `xtask specialize technique-runtime-report --row ID --ours JSON
--ninfer JSON --oracle JSON --output NEW_JSON`. CPU only. Patch baseline is
`82a63baadc66d4f1e63afed984abce42afdb115c`. No index operations or commits.
Build copy is Carrack's `helper-techrt`, target directory is `tmp/target-techrt`.

## Checker contract

The output is `ninfer-technique-runtime-v1` with literal mechanism, pinned
`reference_head` and model SHA256, `completed:true`, `exit_code:0`, derived
`result`, complete `implementation`, `oracle`, `runs`, `checks`,
`parity_report_sha256`, and `parity_inputs`. The pin is
`2c94555b8a74c3feff25df8a50b767c22961e559`; the model digest is
`74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`.

File references contain `path` and lowercase 64-character `sha256` of actual
bytes. The oracle and both raw inputs receive absolute canonical paths and
digests. All implementation sources and all four parity files are verified
against their declared hashes. Implementation symbols must be nonempty.
Implementation bindings and the entire parity reference object are preserved
exactly for equality with the top-level evidence bundle. Relative references
resolve against the oracle's absolute `evidence_root`, which MUST be the ROOT
later passed to verify-techniques.sh. Use absolute paths to relocate the bundle.

There are exactly two runs, ours and ninfer. Their retained raw bytes and
process identities must differ. Completion, exit code, positive integer
dispatch count, and positive integer observed-case count are read from raw JSON,
not command flags or configured counts. Both raw SHA256 values must also match
the oracle's retained bindings. The oracle's digest must differ from every
implementation digest. These checks establish integrity, not provenance.
Independent review must establish that measurements are live and that the
expected outputs, domains, tolerances, selectors, and procedures are independent
and were declared before adjudication. No digest can prove that history.

Each row has exactly the check inventory in technique-evidence-contract.md.
For each check the producer counts actual numeric observations, computes the
maximum absolute deviation of BOTH sides from independent expected values, and
takes the worst case cost ratio. Cost ratio is ours/ninfer for cost or
ninfer/ours for throughput. Every measured cost must be finite and positive.
Every check must have error <= predeclared bound and ratio <= 1. Any failure
makes the result inferior; otherwise any strict cost improvement makes it
superior, and equality makes it matched. Inferior reports are saved and the
command exits nonzero. Missing inputs/counters/checks or bad hashes error before
writing. Existing output files are never overwritten.

The shell additionally requires a complete passing final-engine-parity report
with all 175 unique gating metrics and the matching seven-pair pinned manifest.
This assembler binds those files but leaves their adjudication to the existing
checker. It cannot turn the current partial parity bundle into a passing one.

## Independent comparison input

The checker intentionally leaves raw runtime formats unspecified. The producer
therefore uses a strict `ninfer-technique-comparison-v1` oracle document to map
JSON pointers into unmodified ours and NInfer bench JSON. It does not consume
precomputed pass/result flags. Raw text bench output must first be retained as
numeric JSON by its measurement harness. Missing lifetime, scheduler, or other
observations still need real harnesses; they cannot be supplied as flags here.

Required oracle keys:

```json
{
  "schema": "ninfer-technique-comparison-v1",
  "mechanism": "Draft FC",
  "reference_head": "2c94555b8a74c3feff25df8a50b767c22961e559",
  "model_sha256": "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82",
  "evidence_root": "/absolute/path/to/evidence-root",
  "parity_inputs": {
    "report": {"path": "/absolute/parity.json", "sha256": "ACTUAL_SHA256"},
    "manifest": {"path": "/absolute/manifest.json", "sha256": "ACTUAL_SHA256"},
    "samples": {"path": "/absolute/samples.json", "sha256": "ACTUAL_SHA256"},
    "quality": {"path": "/absolute/quality.json", "sha256": "ACTUAL_SHA256"}
  },
  "implementation": [
    {"path": "/absolute/owner.rs", "sha256": "ACTUAL_SHA256", "symbol": "actual_dispatch_owner"}
  ],
  "runs": {
    "ours": {
      "raw_sha256": "ACTUAL_OURS_SHA256",
      "process_id": "/process_id",
      "completed": "/completed",
      "exit_code": "/exit_code",
      "dispatch_count": "/observed/dispatch_count",
      "observed_cases": "/observed/case_count"
    },
    "ninfer": {
      "raw_sha256": "ACTUAL_NINFER_SHA256",
      "process_id": "/process_id",
      "completed": "/completed",
      "exit_code": "/exit_code",
      "dispatch_count": "/observed/dispatch_count",
      "observed_cases": "/observed/case_count"
    }
  },
  "checks": {
    "operator": {
      "domain": "exact retained shapes, data types and input identity",
      "procedure": "absolute error against independently computed outputs",
      "error_bound": 0.001,
      "direction": "cost",
      "cases": [
        {"ours": "/cases/0/output", "ninfer": "/results/0/output",
         "expected": [1.0, 2.0], "ours_cost": "/cases/0/event_ms",
         "ninfer_cost": "/results/0/event_ms"}
      ]
    }
  }
}
```

This is a schema example, not evidence. Replace the example paths, expected
numbers, and bounds with independent measurements and predeclared tolerances.
Draft FC also requires `resources` and `throughput` check plans. Every other
row needs its complete literal inventory. Each case pointer selects a scalar
or nonempty numeric array, with the same length as `expected`. Cost pointers
select positive scalars in matching units. Add one case per actual shape or
semantic observation. Semantic checks can use measured counters such as
unexpected-retained-owner counts against expected zero and observed unit cost.
Do not manufacture a cost or observation absent from the raw report.

## Commands after GPU measurements

Use the validated binary and a new output directory. Place each row's actual
raw reports and independent comparison plan in the paths below. These commands
only assemble evidence and do not touch a GPU.

```bash
X=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-techrt/debug/xtask
E=/data/parity4-evidence-20261025/technique-runtime
"$X" specialize technique-runtime-report --row draft-fc --ours "$E/draft-fc/ours.json" --ninfer "$E/draft-fc/ninfer.json" --oracle "$E/draft-fc/oracle.json" --output "$E/draft-fc/runtime.json"
"$X" specialize technique-runtime-report --row prompt-attention --ours "$E/prompt-attention/ours.json" --ninfer "$E/prompt-attention/ninfer.json" --oracle "$E/prompt-attention/oracle.json" --output "$E/prompt-attention/runtime.json"
"$X" specialize technique-runtime-report --row quantization --ours "$E/quantization/ours.json" --ninfer "$E/quantization/ninfer.json" --oracle "$E/quantization/oracle.json" --output "$E/quantization/runtime.json"
"$X" specialize technique-runtime-report --row prefill-normalization --ours "$E/prefill-normalization/ours.json" --ninfer "$E/prefill-normalization/ninfer.json" --oracle "$E/prefill-normalization/oracle.json" --output "$E/prefill-normalization/runtime.json"
"$X" specialize technique-runtime-report --row gdn-normalization-gating --ours "$E/gdn-normalization-gating/ours.json" --ninfer "$E/gdn-normalization-gating/ninfer.json" --oracle "$E/gdn-normalization-gating/oracle.json" --output "$E/gdn-normalization-gating/runtime.json"
"$X" specialize technique-runtime-report --row gdn-convolution-precision --ours "$E/gdn-convolution-precision/ours.json" --ninfer "$E/gdn-convolution-precision/ninfer.json" --oracle "$E/gdn-convolution-precision/oracle.json" --output "$E/gdn-convolution-precision/runtime.json"
"$X" specialize technique-runtime-report --row gdn-recurrence-recovery --ours "$E/gdn-recurrence-recovery/ours.json" --ninfer "$E/gdn-recurrence-recovery/ninfer.json" --oracle "$E/gdn-recurrence-recovery/oracle.json" --output "$E/gdn-recurrence-recovery/runtime.json"
"$X" specialize technique-runtime-report --row verify-projections --ours "$E/verify-projections/ours.json" --ninfer "$E/verify-projections/ninfer.json" --oracle "$E/verify-projections/oracle.json" --output "$E/verify-projections/runtime.json"
"$X" specialize technique-runtime-report --row graph-device-control --ours "$E/graph-device-control/ours.json" --ninfer "$E/graph-device-control/ninfer.json" --oracle "$E/graph-device-control/oracle.json" --output "$E/graph-device-control/runtime.json"
"$X" specialize technique-runtime-report --row session-initialization-reuse --ours "$E/session-initialization-reuse/ours.json" --ninfer "$E/session-initialization-reuse/ninfer.json" --oracle "$E/session-initialization-reuse/oracle.json" --output "$E/session-initialization-reuse/runtime.json"
"$X" specialize technique-runtime-report --row scheduler-executor --ours "$E/scheduler-executor/ours.json" --ninfer "$E/scheduler-executor/ninfer.json" --oracle "$E/scheduler-executor/oracle.json" --output "$E/scheduler-executor/runtime.json"
"$X" specialize technique-runtime-report --row context-cache-ownership --ours "$E/context-cache-ownership/ours.json" --ninfer "$E/context-cache-ownership/ninfer.json" --oracle "$E/context-cache-ownership/oracle.json" --output "$E/context-cache-ownership/runtime.json"
"$X" specialize technique-runtime-report --row prefix-reuse --ours "$E/prefix-reuse/ours.json" --ninfer "$E/prefix-reuse/ninfer.json" --oracle "$E/prefix-reuse/oracle.json" --output "$E/prefix-reuse/runtime.json"
"$X" specialize technique-runtime-report --row sampling --ours "$E/sampling/ours.json" --ninfer "$E/sampling/ninfer.json" --oracle "$E/sampling/oracle.json" --output "$E/sampling/runtime.json"
"$X" specialize technique-runtime-report --row benchmark-semantics --ours "$E/benchmark-semantics/ours.json" --ninfer "$E/benchmark-semantics/ninfer.json" --oracle "$E/benchmark-semantics/oracle.json" --output "$E/benchmark-semantics/runtime.json"
```

`cargo test` produces a test executable, not necessarily the plain `$X` binary.
To produce that binary after applying the patch, use the same tree, toolchain,
target directory, build lock, and `just with-lld cargo build -p xtask --bin xtask`.
No measurements were run and no live row is claimed qualified by this change.

## Gates

On Carrack in the HEAD archive, all requested gates exited zero:
`cargo fmt --all --check`, `just with-lld cargo test -p xtask --bins technique_runtime`
with 10 passing tests, `just with-lld cargo clippy -p xtask --all-targets -- -D warnings`,
and unchanged `bash test-techniques.sh` with 53 passing checker tests.
Cargo ran serially under `flock /tmp/mesh-specialize-build.lock` with the assigned
target directory. The local formatter initially reordered two imports for an
older edition; Carrack's repository toolchain corrected them before the passing
format/clippy gates. Existing manifest warnings and the linker probe's unavailable
mold notice remain in logs; there were no compiler or Clippy diagnostics on the
new code. Logs are adjacent `technique-runtime-{test,fmt,clippy,checker}.log`.
The patch contains four xtask files only; checker fixtures remain unchanged.
`patch --dry-run -p1` accepted all four files against a fresh local HEAD archive.
The local working tree also contains the implementation edits; apply the patch
to a HEAD-based integration tree, not on top of those same edits.
kb: none in tracked knowledge files, because this scoped implementation note
records the contract, schema, evidence, and parent commands requested here.

## Harness pieces N1/N3/N4 (2026-11-07)

Three CPU-buildable xtask additions from the C3 harness plan. Nothing here has
run on a GPU, against a real NInfer bench, or against a real C2 ROOT; only the
unit tests below have run.

- **N1, raw-run envelope.** `run_probe` (every `xtask specialize *-check` probe)
  and `qwen-model-bench` now add `process_id` (this process),
  `exit_code` (0 on success, 1 on failure), and `completed` (the probe's
  `all_passed`; the model bench's success). When the report has a `cases`
  array they also add `dispatch_count` and `observed_cases` equal to its
  length. Keys the report already carries are never replaced, and no counter is
  written without `cases`.
- **N3, `xtask specialize ninfer-op-probe --bench ABS_PATH --csv-out
  ABS_NEW_FILE --output ABS_NEW_JSON -- <bench args...>`.** Spawns the bench
  with the given arguments plus `--csv-out`, records the child pid and exit
  status, and parses the CSV (one header row, comma-separated, quoting
  rejected). It writes `ninfer-op-probe-v1` with `completed` (exit 0 and at
  least one row), `exit_code`, `process_id` (child pid string), `bench`, `args`,
  `dispatch_count` (sum of a `repeat` column, otherwise the row count),
  `observed_cases` (row count), `columns`, `rows` (numbers where a field parses
  as a finite f64, otherwise strings) and `rows_text` (every field as a
  string). Existing CSV or JSON paths are refused; a failed bench is saved and
  the command exits nonzero.
- **N4, `xtask specialize technique-oracle-gen --row ID --ours JSON --ninfer
  JSON --plan PLAN.json --parity-root DIR --output NEW_JSON`.** Writes the
  `ninfer-technique-comparison-v1` oracle that `technique-runtime-report`
  reads. The plan is `ninfer-technique-oracle-plan-v1`:
  `{schema, row, implementation:[{repo_path, symbol}], runs:{ours, ninfer},
  checks}`, where each run maps the five raw keys (`process_id`, `completed`,
  `exit_code`, `dispatch_count`, `observed_cases`) to JSON pointers and
  `checks` is copied verbatim. The generator hashes both raw files, hashes
  `parity.json`, `manifest.json`, `samples.json` and `quality.json` from the C2
  ROOT (`parity-run` output names) into `parity_inputs`, and hashes each
  `repo_path` from this repository into `implementation`. `evidence_root` is
  the parity root; every reference is an absolute canonical path. It fails
  closed on a missing file, a check outside or missing from the row's
  inventory, a run pointer the raw report lacks, a non-plain `repo_path`, or an
  implementation whose bytes equal the plan or the oracle.

Tests: `cargo test -p xtask -- ninfer_op_probe technique_oracle probe
model_bench` passed 20 tests on macOS. One test runs every generated oracle
for all 15 rows through `technique-runtime-report` on a synthetic fixture.
Another checks that the inventory matches `verify-techniques.sh`.
