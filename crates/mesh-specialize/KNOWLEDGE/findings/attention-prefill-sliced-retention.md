# Attention sliced-K with retained BF16 input

Status: default-off candidate. No GPU quality, sanitizer, or timing qualification
has run for this integration.

`MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED=on` permits attention Q/K/V at 9 through
11 rows to use the existing `fp8_a16_sliced_t16_w4s1` kernel. The absent setting
and `off` preserve the preceding dispatch. Invalid values are rejected.

## Producer and consumer contract

`attention_projections::retain_for_sliced` requests BF16 from the norm producer
before dispatch when the option is enabled, execution is noncanonical, the
row count is admitted, sliced handles are resolved, and at least one Q/K/V
projection satisfies the shared operand admission checks.

`layers.rs` passes that retention decision to `norm_projection_input` and the
attention dispatcher. Individual sliced launches are permitted only with that
explicit decision. Triple and five-row dispatch retain precedence; the K/V pair
paths still run before individual fallbacks. The generic `quantized.is_none()`
guard in `ops.rs` remains intact, and GDN dispatch is unchanged.

This addresses the measured attention fallback in
`fp8-prefill-sliced-design-20261102.md`: at nine rows, attention Q/K/V still used
`fp8_linear_exact4` because fused quantization omitted their BF16 input.
The change uses existing device entries and changes arithmetic relative to the
quantized-input fallback; operator results alone cannot qualify integration.

## Host validation

The exact four-file implementation was checked in the Carrack tree
`attention-sliced-candidate`. Logs are under
`tmp/attention-sliced-worker-host-gates-reflow` in the owned parity workspace.
Toolchain: rustc 1.100.0-nightly and rustfmt 1.11.0-nightly, revision f7575a9da,
2026-09-24.

- Formatting check: PASS, Rust 2024 edition.
- `cargo check -p mesh-specialize`: PASS.
- `cargo clippy -p mesh-specialize --all-targets -- -D warnings`: PASS.
- `cargo test -p mesh-specialize --lib`: 1,896 passed, zero failed, one ignored.
- Local and validated remote source hashes match for all four Rust files.

`just no-console-print` fails on unchanged historical evidence at
`KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs`,
lines 78, 266, and 284 (`println!`). Those archived sources are outside this
candidate's diff and were left intact. The local tool build also emits existing
macOS deployment-target linker warnings (26.0 objects against minimum 11.0).
Neither result is reported as a clean repository-wide gate.

Tests cover opt-in parsing, retention row boundaries, canonical exclusion,
missing handles, any-one-consumer eligibility, invalid operand alignment,
unsupported dimensions/arithmetic, independence from quantized input slots,
and attention BF16 lifetime/disjointness through Q/K/V consumers at rows
9, 10, 11, and 12 under both input-reuse schedules.

## Required device evidence

Before any default promotion, run independent quality and repeat scoring at
9, 10, and 11 rows, instrumented sanitizer checks, actual route-counter checks
with fused quantization enabled and disabled, and paired performance trials
including unchanged-routing controls at rows 8 and 12. Preserve the explicit
off control and the frozen GDN comparison artifacts.
