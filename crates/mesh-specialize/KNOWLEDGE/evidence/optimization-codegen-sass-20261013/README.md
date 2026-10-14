# Offline codegen and SASS evidence

This archive records offline `ptxas` compilation and `nvdisasm` inspection for
nine named entries in the frozen four-codegen build PTX. It qualifies compiler
execution only. It does not qualify driver JIT, runtime resource use, arithmetic,
quality, speed, or default selection.

## Run

Execution status was `PASS`, with task exit code `0`, from
`2026-10-14T01:03:54Z` through `2026-10-14T01:04:00Z`. The collector stopped
all owned processes. It used no GPU and changed no services.

Input PTX came from
`optimization-codegen-build-20261013.61mdvy/bundle/probes.ptx`, SHA-256
`08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb`.
The compiler and disassembler were CUDA `ptxas` and `nvdisasm`, release 13.4,
version `V13.4.92`.

For each entry, the collector ran `ptxas --gpu-name sm_120a --entry ENTRY
--verbose --warn-on-spills --warn-on-local-memory-usage probes.ptx
--output-file ENTRY.cubin`, then `nvdisasm --print-code
--print-instruction-encoding ENTRY.cubin`. No `--maxrregcount` or 64-register
cap was supplied. The SASS symbol was checked against the requested entry.

## Register and compiler report

Every entry had zero stack-frame bytes, spill stores, spill loads, and barriers.
The table gives `ptxas`'s reported register count; these are compiler results,
not measured runtime occupancy or driver-JIT resources.

| Entry | Registers |
| --- | ---: |
| `fp8_a16_linear_add_decode_k17408` | 38 |
| `fp8_a16_linear_add_decode_k17408_loads_first` | 40 |
| `fp8_a16_linear_add_decode_k6144` | 38 |
| `fp8_a16_decode_pair` | 42 |
| `fp8_a16_decode_pair_loads_first` | 44 |
| `fp8_a16_gdn_conv_decode_ninfer_silu` | 50 |
| `fp8_a16_gdn_conv_decode_ninfer_silu_loads_first` | 71 |
| `nvfp4_swiglu_a16_act_ninfer_silu` | 56 |
| `nvfp4_swiglu_a16_act_ninfer_silu_loads_first` | 56 |

The archive retains PTX, cubins, SASS, invocation records, tool logs, and
symbol checks. Its SHA-256 is recorded in [the sidecar](run.tar.gz.sha256).

## Scope boundary

Classification: `offline-ptxas-not-driver-jit`. Register counts alone do not
support a speed or occupancy inference. Arithmetic correctness, hardware
driver-JIT resource comparison, runtime occupancy, safety/sanitizers, long
quality, paired model speed, and default promotion remain `NOTRUN`. This result
does not promote a candidate or complete the broader 27-item optimization
program.
