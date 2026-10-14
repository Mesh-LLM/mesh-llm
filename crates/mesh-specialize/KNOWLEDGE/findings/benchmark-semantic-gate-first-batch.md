# Benchmark semantic gate, first batch

Status: dependency-free semantic gate implemented for continuation items 25/26.
Synthetic CLI and regression evidence only. No GPU, quality, memory, or runtime
performance qualification. Model, device, driver, toolchain, clocks, and binary
revision are not applicable to these synthetic fixtures. Actual runtime provenance
and capacity are NOT VERIFIED.

## Defect and independent gate

The immutable `matched-runner-20261011/stats.py` returns 0 from `cmd_report` even
when its report contains FAIL cells. `run-matched.sh` propagates that process exit
code, so it cannot enforce semantic admission. Neither archived file was changed.

New files under `evidence/optimization-runner-20261013/` separate CLI handling,
immutable result contracts, JSON boundary parsing, and report/sample reconciliation.
The gate writes `matched-semantic-gate-v1` with `verdict`, `complete`, exact
`expected_cells`, `required_pairs`, per-cell reasons, and per-metric
`improvement_supported`. FAIL or incomplete evidence exits 1. Complete PASS and
complete parity exit 0; parity is a separate verdict, not a supported improvement.
CLI argument errors or an unwritable output exit 2.

The caller must explicitly supply the expected cells. Names follow the archived
`mtp{0,1,4}-{bf16,fp8},in=N` or `fastest,in=N` contract. The gate checks exactly
seven pairs by default, with repetition IDs 1..7 and one ours and one ninfer row
per repetition. `--required-pairs` can explicitly change this count, with a minimum
of two. A subset only qualifies that subset. Full-program callers must supply all
35 cells, not derive the expected set from whichever samples succeeded.

Every sample is accounted for, including failed, invalid, unsupported, and NOT RUN
rows. Duplicate keys, duplicate samples, extra/missing cells, profile/input drift,
missing metrics, non-finite or non-positive gated values, malformed confidence
intervals, incorrect counts, and contradictory report verdicts fail closed.
The gate reconciles side medians and the median of paired ours/ninfer ratios with
the samples. It requires the four original gated metrics and the v1 statistics
metadata, tolerance 0.03, 10,000 bootstrap resamples, and seed 1393.

The gate does not replace or recompute bootstrap or log-ratio Student-t intervals.
It applies the archived union-interval verdict formula to their reported values.
For throughput, both lower bounds must exceed 1 to support improvement. For
latency, both upper bounds must be below 1, equivalent to goodness lower bounds
exceeding 1. Tolerance PASS alone never implies a gain. Reconciliation checks
consistency, not authenticity or independent numerical certification of the CIs.

## Reproduction and retained receipts

Run with Python 3.10 or newer. The default Apple `python3` here is 3.9.6 and failed
the initial import/syntax attempt. Installed Python 3.12 was used without installing
anything. The archived runner also requires Python 3.10 syntax.

```sh
area=crates/mesh-specialize/KNOWLEDGE/evidence/optimization-runner-20261013
python3.12 -m unittest discover -s "$area" -p test_report_gate.py -v
python3.12 -m py_compile "$area/report_gate.py" "$area/report_gate_models.py" \
  "$area/report_gate_parse.py" "$area/report_gate_check.py" "$area/test_report_gate.py"
python3.12 "$area/test_report_gate.py" --cli-proof /absolute/new-proof-directory
```

`cli-proof-B/` retains complete synthetic samples, expected cells, actual archived
report JSON/Markdown, typed gate output, CLI commands, and `exit-codes.json`.
The slower fixture has archived report rc=0 and gate rc=1; the improved fixture
has archived report rc=0 and gate rc=0. Both have seven complete pairs.
The initial `cli-proof/` attempt is retained as failed fixture evidence: it omitted
non-gating metric keys and the archived CLI exited 1 with `KeyError` before writing
a report. The corrected fixtures include the archived null informational metrics.

LSP diagnostics were requested for every Python file. The environment reports
`basedpyright` absent and installation previously declined, so LSP verification
is unavailable. Scoped unittest and syntax checks are the executable receipts.
Final Python 3.12 run: all 16 regression tests passed in 4.252 seconds, exit 0.
Explicit `py_compile` of all five Python files exited 0. The files have
39/67/96/146/187 nonblank, noncomment lines, all below 200.
The typed boundary and frozen contracts use no `Any`, `object`, casts, type-ignore,
or broad exception handlers. Each module owns one responsibility; no archived
tests or helper code were changed.

## Parent wiring and boundary

After producing the archived report, invoke the independent gate and preserve its
exit code separately from the runner and cleanup exit codes:

```sh
python3 report_gate.py --report OUT/report.json --samples OUT/samples.jsonl \
  --expect-cells OUT/cells.txt --required-pairs 7 --out OUT/semantic-gate.json
```

Parent code must read the typed verdict when deciding between PASS, parity, and
FAIL. Require `complete=true` for usable semantic evidence, and the appropriate
metric's `improvement_supported=true` for a positive speedup claim. An unrelated
execution rc=0 cannot override FAIL. Preserve runner/cleanup failures too.

Exact G0 and actual-capacity40960 verification remain separate runner duties.
Sample `kv`/`mode` labels are checked against cell names, but these labels do not
prove dispatch, fastest-profile selection, token identity, template parity,
warmup/cache equivalence, actual allocation capacity, artifact hashes, process
isolation, or cleanup. The gate always reports capacity and provenance as NOT
VERIFIED, including when partial metadata is present. It does not fabricate
missing NInfer capacity or provenance fields. Long quality, client TTFT, actual
transfer/allocation/sync counters, transient peak memory, all35 real cells, and
combined-stack promotion gates remain open and parent-owned.

Durable rule: preserve every requested row and gate semantic JSON independently
of the report command's exit code. Complete parity and supported improvement are
different outcomes.

## Metric-name parser correction, 2026-10-13

The gate parser previously discarded unknown non-gating metric rows and accepted
duplicate informational metrics. An unknown row marked gating already failed,
but only because it reached a separate branch. This let an unrecognized report
row disappear without changing the CLI verdict. The archived contract in
`matched-runner-20261011/stats.py` lines 34-47 defines exactly twelve names.

New CLI regressions first ran against the old parser: 5 tests ran, with 2 failures.
The unknown non-gating row and duplicated informational row each returned CLI
exit 0 instead of the required exit 1. The unknown gating case, duplicate required
case, and valid fixture passed before the parser change. The corrected parser
checks all names against the frozen twelve-name set and checks uniqueness before
dropping informational rows. It rejects informational rows that claim `gating`
true. The regression suite also checks all eight nullable informational metrics
and unrelated additive metadata in a passing report.

Verification after the fix: the requested discovery command ran 21 tests and
passed (exit 0). Explicit `python3.12 -m py_compile` on
`report_gate_parse.py` and `test_report_gate_metrics.py` passed (exit 0). Both LSP
requests reported `basedpyright` unavailable; installation was not attempted.
This is parser/CLI fixture evidence only. Actual benchmark values, GPU behavior,
quality, measured capacity, provenance, and promotion or speed claims remain NOT
VERIFIED; capacity and provenance fields remain explicitly NOT VERIFIED in the
semantic result.
