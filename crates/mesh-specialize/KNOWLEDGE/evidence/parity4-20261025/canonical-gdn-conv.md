# Inactive canonical GDN convolution, 2026-10-25

Status: IMPLEMENTED, SOURCE AUDITED, ALL EXECUTION UNRUN. This is an operator
deliverable, not evidence of ordinary/MTP runtime identity or throughput.
The worker had no Cargo slot, build, GPU, SSH, services, registrations, or commits.
Only the five assigned new repository files and the assigned temporary receipt
were created. Existing dispatch and selectors were not edited.

## Arithmetic and ownership

Authority inspected: `kernels/nvptx/fp8_a16_gdn_conv.rs`,
`Channel::convolve::<true>`, reached by
`fp8_a16_gdn_conv_decode_ninfer_silu`. The canonical operator uses
`fp8_a16_decode::{fma_rn,bf16_rn}` and `silu::silu_ninfer` directly.
For each channel and row it evaluates exactly four ordered weight-first FP32
FMAs, starting at positive zero. Taps 0..2 read BF16 history, including each
older in-window projection's BF16 roundtrip. Tap 3 reads current raw FP32.
SiLU receives the unrounded FP32 convolution. Output is BF16 RNE of SiLU.
Records are BF16 RNE of raw projection. The three final history rows preserve
BF16 bits, including signed zero. Initial history is copied bitwise to prehistory.

One thread owns a channel throughout T1..5. History is loaded before that thread
writes it, and no other thread reads its channel. There is no cross-CTA history
race and no temporal serialization of full-target forwards. Parent must enforce
same-stream producer/consumer ordering and disjoint allocations.

The existing `gdn_verify_fp32_window.rs` is a different contract. Its `s2` retains
raw FP32 between rows. The new lowbits fixture sets only tap 2 to one, so row 1
distinguishes raw `0x3f800001` from its BF16 roundtrip `0x3f800000`. T1 cannot
distinguish these contracts because no older in-window projection exists.

## Exact API and ABI

Host `src/kernels/canonical_gdn_conv.rs` exposes `KERNEL = "gdn_canonical_conv"`,
`BLOCK = 64`, and `grid(rows: usize, channels: usize) -> anyhow::Result<u32>`.
It rejects rows outside 1..5 and channels outside 1..32768; partial channel blocks
are supported. It includes the independent reference only for tests or Linux.
There is no environment selector or registration.

Device entry `gdn_canonical_conv`, positional ABI:

| Position | Type | Region |
| --- | --- | --- |
| 0 | `*const f32` | raw projection `[T,C]` |
| 1 | `*const u16` | BF16 tap-major weights `[4,C]` |
| 2 | `*mut u16` | BF16 time-major history `[3,C]`, updated in place |
| 3 | `*mut u16` | copied initial BF16 prehistory `[3,C]` |
| 4 | `*mut u16` | BF16 projection record `[T,C]` |
| 5 | `*mut u16` | BF16 activated output `[T,C]` |
| 6 | `*mut f32` | raw convolution diagnostic `[T,C]`, nullable |
| 7 | `*mut f32` | activated diagnostic `[T,C]`, nullable |
| 8 | `u32` | T |
| 9 | `u32` | C |

Launch grid `[ceil(C/64),1,1]`, block `[64,1,1]`, dynamic shared bytes zero.
All nonnull regions are aligned, mutually disjoint, and live through completion.
Finite operands, accumulation, and BF16 persistence are the supported domain.

Reference `reference::run(input, weights, history, rows, channels)` returns ordered
FP32 FMA convolution, FP64 dot sums, absolute product sums, BF16 records, and final
history. It indexes the logical joined timeline rather than copying the device
state loop. SiLU oracle remains the existing independent stable FP64 helper.

Trial `cuda::canonical_gdn_conv_trial::run(ptx: &str, device: i32)` returns
`anyhow::Result<serde_json::Value>` with separate `cpu_oracle_cases`,
`actual_gpu_controls`, `prefix_controls`, and aggregate `all_passed`.
Allocation, launch, synchronization, or guard failures return errors.

## Authored checks, not executed results

Six pure tests are authored: bounded host geometry, every prefix versus serial
logical M1, adversarial older/current lowbits, fused current-tap cancellation and
signed-zero persistence, suffix independence and accepted-prefix history slicing,
and invalid/nonfinite/persistence-overflow rejection.

The GPU trial contains 90 CPU-oracle comparison cases over T1..5, C=1/65/10240,
and zero, signed-zero, lowbits, cancellation, fixed-seed random, and large finite
operands. Each launches twice. It checks guards on every allocation, immutable
raw input/weights, exact initial prehistory, exact convolution FMA bits, exact
records/history, finite output/activation, output RNE, and exact repeat results.
It retains raw/activated diagnostic bits from up to eight channels of every row.
The FP32-window CPU competitor is explicitly a wrong-contract diagnostic.

The established bounds are unchanged:

- convolution: `1e-6 + 2e-6 * sum(abs(products))` against FP64;
- SiLU: `2e-6 + 2e-6 * abs(f64 SiLU of FP32 GPU convolution)`.

Neither tolerance replaces exact raw FMA or persisted-bit assertions.

Five additional controls actually launch the ordinary fused FP8 projection entry,
one GPU launch per row, then compare every output BF16 bit and final history bit
to the canonical launch. N=64, K=256, Z=2. Exactly one nonzero activation and E4M3
weight per output produce an exactly representable product of two BF16 operands,
including non-BF16 lowbits. These fixed raw values are passed unchanged to the
canonical operator. This is a real ordinary GPU control when run, not a CPU
emulation or general projection qualification. Arbitrary signed/random/large
operands are covered by the independent CPU oracle, not claimed as ordinary GPU
control coverage. A separate random T5 control reconstructs every accepted prefix
1..5 from initial prehistory plus records and compares shorter GPU outputs,
diagnostics, records, and history against the full window.

No timing was added. End-to-end identity, graph reuse, live recurrence replay,
sanitizer safety, projection codegen identity, and performance remain unqualified.

## Parent integration recipe and unrun checks

1. Register `canonical_gdn_conv` in the host kernel module, the device NVPTX root,
   and the CUDA trial module. The trial needs the existing
   `fp8_a16_gdn_conv_decode_ninfer_silu` entry in the same loaded PTX unit. Expose
   a parent-owned trial command calling `run`; do not enable live routing yet.
2. Add the coordinate assembly site to the parent-owned ASM inventory. Arithmetic
   reuses inventoried helpers; no duplicate FMA/SiLU assembly was introduced here.
3. Use the assigned serial Cargo slot for focused pure tests, check, Clippy with
   warnings denied, formatting check, and repository console-output policy.
   None ran here. LSP diagnostics were not invoked because this Rust workspace's
   diagnostics can acquire the Cargo slot. Automatic patch formatting ran.
4. Build through the repository's supported Just PTX/build lane. Inspect emitted
   FMA order and conversions, run this trial on the pinned CUDA stack, retain JSON,
   and run memcheck/racecheck/synccheck. All remain UNRUN.
5. Only after the operator gates pass, allocate raw `[T,C]`, BF16 records,
   prehistory, and final history before graph capture. Schedule projection then
   this epilogue then recurrence/record consumers on the same stream. Use null
   diagnostics in live execution. Do not pass rounded projection as raw input.
6. Preserve accepted-prefix folding from copied prehistory and BF16 records.
   Full live runtime wiring, original 8192/256/MTP4 identity and performance gates
   belong to the parent and are not satisfied by these source files.
