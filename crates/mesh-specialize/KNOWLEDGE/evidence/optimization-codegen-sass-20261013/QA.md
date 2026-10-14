# QA record

The retained receipts report `execution_status: PASS` and task `exit_code: 0`.
The run used CUDA `ptxas` and `nvdisasm` 13.4 (`V13.4.92`) for target
`sm_120a`. It compiled and disassembled nine entries; each requested SASS
symbol was present. The individual compiler reports show zero stack frame,
spill stores, spill loads, and barriers for every entry.

The exact compilation options were `--gpu-name sm_120a --entry ENTRY
--verbose --warn-on-spills --warn-on-local-memory-usage`. No register cap was
used. Disassembly used `--print-code --print-instruction-encoding`. See
`../optimization-codegen-sass-20261013/run.tar.gz` for the archived commands,
logs, cubins, SASS, and symbol evidence. Its digest is in
`run.tar.gz.sha256`.

The run started at `2026-10-14T01:03:54Z` and finished at
`2026-10-14T01:04:00Z`. The receipts say all owned processes stopped, no GPU
was used, and no services changed. Input was frozen PTX from
`optimization-codegen-build-20261013.61mdvy/bundle/probes.ptx`, SHA-256
`08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb`.

This is `offline-ptxas-not-driver-jit` evidence. The following remain
`NOTRUN`: driver-JIT resource comparison, runtime occupancy, arithmetic
correctness, sanitizers/safety, long quality, paired model-speed measurement,
and default promotion. No speed inference follows from register counts.
