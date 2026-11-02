# GDN report validation

These scripts validate the report contracts used by the GDN timing and
producer checks. They require Bash and `jq`.

Run the synthetic contract fixtures:

```bash
bash contract-tests.sh
```

Validate an existing paired timing evidence directory:

```bash
bash timing-validate.sh /path/to/timing-evidence
```

Validate an existing producer report:

```bash
bash producer-check.sh --validate-report default /path/to/report.json
```

The producer scenario must be one of `default`, `separate`, `verify_off`,
`quant_off`, `legacy_norm`, or `disabled`. The producer checker validates
reports only; it does not run a benchmark or access a GPU.
It reads the native qwen-model-bench counter at
`execution.stream_forward.fp8_prefill_sliced`, not directly under `execution`.

The fixtures use synthetic reports. Passing them checks the validators'
acceptance and rejection behavior, not GPU execution, numerical quality, or
performance. Actual GPU evidence must be collected and evaluated separately.
The parent source artifact hashes remain elsewhere; this directory does not
replace that provenance.
