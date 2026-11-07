# Packed NVFP4 epilogue for the fused prefill norm/quantize kernel, 2026-11-07

Status: **UNQUALIFIED**. Class: EXACT by construction, unproven on device. Nothing was
built, formatted, tested, or run: Cargo, rustfmt, ptxas, SSH and GPU were out of scope for
this worker. Base: the working tree of `ninfer-direct-runtime` on 2026-11-07, with the
`prefill_fused_quant.rs` and `nvfp4_quantize_ninfer.rs` device files equal to HEAD.

## Selector

`MESH_SPECIALIZE_PREFILL_FUSED_QUANT_PACKED=off|on`. Unset means off. Any other value,
including a non-Unicode value, fails startup, even if the parent
`MESH_SPECIALIZE_PREFILL_FUSED_QUANT` is off. The value is cached in a `OnceLock`, so each
setting needs a fresh process. With `on`, the loader also resolves
`prefill_fused_quant_packed`. The fused launch then uses it only for NVFP4 launches of
65..=255 rows, which covers the 56 pre-MLP NVFP4 launches at 106 rows. All other fused
launches keep `prefill_fused_quant`. The new export has the same argument list, grid,
block and admission as the old one. The report adds
`prefill_fused_quant.packed.{env,enabled,kernel,classification,selected_nvfp4,scope}`.

## Change

The design source is `waves/c2-prefill-w2/norm-quant.md`, and the review is section 2 of
`review.md`. The candidate makes two changes.

1. The staged-row reload uses two `ld.shared.v4.u32` per group instead of eight scalar
   `ld.shared.u32`. The row starts at byte offset 64 of a 16-byte-aligned declaration,
   and each group is 32 bytes, so every vector load is aligned.
2. The E2M1 magnitudes are encoded with four paired `cvt.rn.satfinite.e2m1x2.f32` per
   eight values. This replaces seven threshold comparisons per value. Magnitudes are the
   existing `div.rn(value, effective)` absolute value, clamped to 6. The input BF16 sign
   is OR'd in afterwards (`sign_byte`), which preserves the old sign rule, including for
   values that round to zero. Amax, the E4M3 scale, the 0x20 zero fallback and the
   effective scale come from the same code (`group_scale`), which was split out of
   `quantize_group` without reordering.

The original export is `fused::<false>`, which still calls the unchanged software
`quantize_group` through the old scalar loads. The standalone `nvfp4_quantize_ninfer`
also keeps the software encoder. The leader-thread inverse-RMS change proposed in the
design was **not** implemented. It adds a barrier and was not needed for this candidate,
so it stays a separate experiment.

## Why the hardware encoder equals the software encoder

The PTX ISA defines `cvt.rn` as round to nearest, with ties to even. On the E2M1 grid
{0, 0.5, 1, 1.5, 2, 3, 4, 6}, an even code means an even mantissa bit. `.satfinite`
clamps to the maximum finite value, 6. The input domain here is finite, nonnegative and
at most 6, so NaN, infinity and negative-zero handling never arise. Every midpoint is
exactly representable in f32, so each one is a true tie. On this domain the software
thresholds `> 0.25, >= 0.75, > 1.25, >= 1.75, > 2.5, >= 3.5, > 5` are exactly
nearest-even.

`src/kernels/cuda/stream_forward/prefill_fused_quant_e2m1_tests.rs` `#[path]`-includes
the device `e2m1.rs` source unchanged. It compares that source against an independent
oracle of the ISA definition (nearest level, even code on ties) at several sets of points:

- every level and every midpoint, and two f32 neighbours on each side of each;
- the smallest subnormal, the smallest normal, and the value just below 6;
- a dense sweep of every f32 in [0, 6] at a 2^-12 mantissa step.

It also pins the tie codes 0.25 -> 0, 0.75 -> 2, 1.25 -> 2, 1.75 -> 4, 2.5 -> 4,
3.5 -> 6, 5 -> 6. These tests prove the software encoder matches the ISA rounding
definition. They do not prove the hardware conforms to the ISA, or that the nibble
order is right: operand `a` (the high BF16 value) goes in the upper nibble, as in
NInfer's `pack_nvfp4_e2m1x16`. Only the GPU operator check covers those.

## Files

- Host: `src/kernels/cuda/stream_forward/prefill_fused_quant.rs` (selector, resolve,
  `function_for`, counter, report, tests), the new test file above, and
  `src/kernels/cuda/prefill_fused_quant_trial.rs`. The operator check runs the packed
  export on every NVFP4 case and adds rows 64, 65, 106, 255 and 256. It also reports
  `resources_packed`.
- Device: `kernels/nvptx/prefill_fused_quant.rs` and `kernels/nvptx/nvfp4_quantize_ninfer.rs`,
  plus the new `kernels/nvptx/nvfp4_quantize_ninfer/e2m1.rs`, which the host test includes
  by `#[path]`.

## Measured (2026-11-07)

Evidence: `$RT/evidence/candidate-qual-galaxy-20261107-v1` (operator checks, sanitizers and the first 26 A/B
pairs; interrupted by an operator cleanup error, so it has no SHA256SUMS) and `candidate-qual-galaxy-20261107-v2`
(the remaining 16 pairs; SHA256SUMS present). Bundle: gates-v2 product (xtask 4adec23d, probes.ptx 7ce8ff8e) on
Carrack GPU0 (RTX 5090). Seven three-arm pairs (base | S2 | packed) per cell, with rotated order and a fresh process per
arm. Settings: MTP4, stream, capacity 40960, 64 output tokens, `pg19-8k` prefixes. All 42 pairs were token-identical
across all three arms, every admission passed, and comfyui-mcp was inactive before and after.

- **Operator check:** 108/108 packed cases and 144/144 unpacked controls are byte-identical to the separate norm +
  `nvfp4_quantize_ninfer` reference (rows 1..=2049, residual/keep/scale variants). This shows the hardware
  `e2m1x2` conversion equals the software encoder on the GPU, nibble order included.
- **Resources:** 56 registers, 0 local bytes and 11,264 B static shared, identical to the unpacked entry.
- **Sanitizers:** memcheck, synccheck and racecheck are all clean on the operator check.
- **Linux gates:** fmt, check, Clippy and tests passed in gates v2.

| Cell | S2 prefill ratio (range, faster pairs) | Packed prefill ratio (range, faster pairs) |
| --- | --- | --- |
| bf16/106 | 0.9972 (0.9772-0.9978, 7/7) | 0.9983 (0.9791-0.9988, 7/7) |
| bf16/192 | **1.0207** (1.0205-1.0214, 0/7) | 0.9987 (0.9981-1.0105, 6/7) |
| bf16/512 | 1.0001 (0.9917-1.0077, 3/7) | 1.0002 (0.9912-1.0007, 3/7) |
| fp8/106 | 0.9978 (0.9967-0.9982, 7/7) | 0.9977 (0.9972-0.9983, 7/7) |
| fp8/192 | **1.0203** (1.0062-1.0336, 0/7) | 0.9977 (0.9843-0.9990, 7/7) |
| fp8/512 | 1.0002 (0.9996-1.0083, 3/7) | 1.0001 (0.9998-1.0006, 2/7) |

Base prefill medians: 18.53/24.75/39.41 ms (bf16) and 18.49/24.92/39.80 ms (fp8) at 106/192/512 tokens. Decode
ratios stay within 0.9990-1.0009 for both arms in every cell.

Verdict: packed quant is a small, consistent win at 106/192 tokens (0.13-0.23%) and neutral at 512. It does not close
the 1.060x short-prompt gap alone. It is a candidate for a combined policy, not a promotion by itself.

## Limitations

- Rows 9..=64 and 256..=2048 use the old export by design, even though the packed kernel
  supports them. Widening that range is a separate decision that needs its own A/B.
