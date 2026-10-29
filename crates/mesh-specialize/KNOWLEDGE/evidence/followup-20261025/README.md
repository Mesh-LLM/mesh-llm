# First focused follow-up checkpoint, 2026-10-25

Working diff over `621842d01c`. Three candidates were implemented serially on
OpenAI workers, then reviewed and wired by the parent. All are default off.

| Candidate | Isolated selector | Arithmetic |
| --- | --- | --- |
| Draft FC grouped staging and fragment reuse | `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=r64t128-k64` | Same order as old R64T128; CHANGED versus default window |
| Non-final target MTP chunk heads | `MESH_SPECIALIZE_MTP_PREFILL_CHUNK_HEAD=skip` | EXACT target body, cursor and hidden export |
| Standalone prefill FP8 quantization | `MESH_SPECIALIZE_PREFILL_FP8_QUANTIZE=reciprocal` | CHANGED reciprocal/multiply; exact default retained |

## Validation completed before model trials

Host and cross-Linux Cargo check/Clippy passed with warnings denied, as did
xtask check/Clippy, 993 host library tests, workspace formatting, and
`just specialize-ptx`. The separate Linux release xtask build on Carrack exited
zero. Another 21 Linux-only focused tests passed for the head selector/plan,
hidden export boundaries, FC schedules, and reciprocal oracle finite boundaries.
It used the pinned September 25 nightly available there and emitted
existing manifest warnings plus a linker fallback notice. Local PTX compilation
retained seven warnings in untouched device sources. No new warning suppression
was added.

`just no-console-print` still fails only on three historical `println!` sites in
`selected-recurrence-reference-20261017/originals/main.rs`, lines 78, 266 and 284.

The FC operator passed five token extents, including 127/128/129 tails and 2048,
using independent dense signed dyadic expectations, two output poisons, repeated
same-buffer runs, guard checks, input immutability, and old-R64T128 bit equality.
It JITs to 102 registers, zero local bytes, and 21,504 static shared bytes.
The source allocates 20,992 bytes; the check records compiler allocation rather
than assuming that exact source size is the final function attribute.

The reciprocal quantizer passed 54 cases across three widths, three row counts
and six signed-zero/subnormal/extreme/mixed patterns, with independent exact
candidate code/scale expectations. It has zero local bytes; one recorded case
uses 122 registers and 1024 static shared bytes. Resources for every case are
retained in `operators/prefill-fp8-quantize-check.json`.

These operator results are not long-window model-quality qualification.
The reciprocal oracle differs from the exact quantizer on 30 fixture codes,
with maximum decoded FP8-code difference 4 before applying the row scale.
That confirms its CHANGED classification; it is not evidence of model NLL parity.

## Model and sanitizer trials

`run-focused.sh` runs 8K pg19, FP8 target KV, MTP4, capacity 40960, 16 outputs,
one repetition per process, two reversed-order passes over the isolated arms
in `arms.txt`. The exact head arm must retain the base generated IDs and cursor.
Timing is an early paired signal; two pairs do not establish a production gain.
Changed-arithmetic arms still need existing long-quality gates before promotion.
No default is changed and no implementation commit is created at this checkpoint.

The paired model batch completed all ten process runs with exit zero. All arms
emitted the same 16 IDs as the base on both passes. Head-only skip also retained
the final target cursor. Ratios below are the median of the two per-pass
candidate/base ratios. Lower is better. Two pairs are an early signal, not a
confidence-qualified gain.

| Arm | Target prefill | Draft prefill | Decode interval | Request wall | Reading |
| --- | --- | --- | --- | --- | --- |
| Head skip | 0.9969 | 1.0015 | 0.9988 | 0.9975 | Small consistent prefill gain; same four rounds |
| FC K64 | 1.0000 | 1.3758 | 0.9971 | 1.0140 | Negative; default window is faster |
| Reciprocal quantizer | 0.9973 | 1.0007 | 1.2215 | 1.0169 | Small prefill gain, acceptance shifts four rounds to five |
| Combined | 0.9939 | 1.3720 | 1.2199 | 1.0287 | Negative request result; do not recommend combined stack |

Base target prefill was 608.93/609.02 ms; head skip was 606.79/607.36 ms.
Base draft prefill was 29.58/29.48 ms; FC K64 was 40.63/40.62 ms. Reducing
barriers in the tiled FC did not overcome its other costs. Reciprocal quantization
changed prefill arithmetic sufficiently to alter draft acceptance despite identical
short output IDs: base/head/FC accepted `[4,4,2,1]`, while quant/combined accepted
`[4,4,2,0,0]`. Its longer decode interval is not a measured slowdown of the
decode/verify quantizer, which the selector does not replace. The changed arms'
draft cursor was 8206 versus base 8207 because of their different final round.

`run-sanitizers.sh` follows the model batch's explicit PID. It exercises both
operator checks under memcheck, synccheck and racecheck, not a whole-model
sanitizer sweep. Memcheck and synccheck passed for both operators with zero
errors. FC racecheck was intentionally terminated at the early checkpoint
while instrumenting the large fixture; exit 143 and its empty JSON/header-only
log are retained. Quantizer racecheck did not run because the fail-fast script
stopped there. Neither racecheck is a PASS.

Carrack run root: `/home/ndizazzo/dev/mesh/worktrees/followup-20261025`.
`bundle-hashes.txt` binds xtask/PTX. The service NInfer build is untouched.
User instruction: stop `comfyui-mcp` and leave it off for now. It was stopped
before GPU work and remains off at handoff. Both user services remain inactive.
GPU0 has no compute process and the GPU lock is free. `closeout.txt` records the
final observation; no runtime/service rebuild or broad process kill occurred.

The remaining attention, norm, GDN, verify-GEMM and serving-parity work stays
unchecked in `../../optimization-followup-20261025.md`. The batch ends at this
validation checkpoint rather than adding unmeasured candidates.
