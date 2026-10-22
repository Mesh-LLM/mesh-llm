# Hardware E4M3 decode for FP8 KV readers

Lane `m2-hwdecode`, based on `a1bcf383b`. Default selection is unchanged.

- Flag: `MESH_SPECIALIZE_KV_FP8_HW_DECODE=off|on`. It is process-fixed and defaults to off. Empty, unknown and non-Unicode values are rejected.
- Class: EXACT (bit-identical by construction). GPU confirmation is pending.

## What changed

Every FP8 KV reader used to decode E4M3FN codes one byte at a time with the software bit
manipulation in `kv_fp8.rs::decode_e4m3fn`. The value was then multiplied by the row's FP16
scale in FP32 (`mul.rn.f32`) and rounded to BF16 (`cvt.rn.bf16.f32`). With the flag on, the
readers convert code pairs with `cvt.rn.f16x2.e4m3x2` followed by `cvt.f32.f16`. The FP32
multiply and the BF16 rounding stay the same instructions.

New PTX entries are twins of the existing entries with the same ABI, grid, block and contract.
Each is the same const-generic body instantiated with `HW = true`:

| Software entry | `_hw` twin |
| --- | --- |
| `kv_fp8_decode_bf16_width256` | `kv_fp8_decode_bf16_width256_hw` |
| `attention_split_decode_fp8[_position]` | `attention_split_decode_fp8_hw[_position]` |
| `attention_split_fp8[_position]` | `attention_split_fp8_hw[_position]` |
| `attention_split_fine_fp8[_position]` | `attention_split_fine_fp8_hw[_position]` |
| `attention_split_fine_fp8_v2[_position]` | `attention_split_fine_fp8_v2_hw[_position]` |
| `attention_split_fine_fp8_mma[_position]` | `attention_split_fine_fp8_mma_hw[_position]` |

`kv_fp8_hw_decode_probe` is a check-only entry that writes both decodes of all 256 codes for
each scale.

The host selects the twins when the flag is on: `kv_dtype::decode_kernel` and
`kv_dtype::direct_split_kernels` (stream functions and direct split), `kv_fp8_verify_mma::kernels`
(MMA verify), and `V2_KERNELS_HW` in `direct/verify.rs`. The stream reports name the selected
kernels under `hw_decode`. The native draft and L6 prompt-direct kernels are not changed.

The software entries are generated from the same body with `HW = false`. Their staging still
reads and decodes one code at a time, so with the flag off the PTX semantics and kernel names
are unchanged. Only the v1 and MMA staging helpers changed shape: their pair decode moved into
the shared `kv_fp8::dequant_pair::<false>`, which does the same per-code operations.

## Why it is exact

- Every finite E4M3FN value is (1 + m/8) * 2^(e-7) or m/8 * 2^-6. Magnitudes run from 2^-9 to 448 with 3 mantissa bits.
- FP16 covers 2^-24 to 65504 with 10 mantissa bits. Every finite E4M3FN value is therefore exact in FP16, and FP16 to FP32 is exact.
- The FP32 input to `mul.rn.f32` is identical on both paths, so the product and the BF16 rounding are identical. Signed zero is preserved: code 0x80 becomes -0.0 on both paths.

NaN codes 0x7f and 0xff behave differently. The software path decodes them as +-480 (exponent 15,
mantissa 7). The hardware path produces NaN. These codes cannot reach a reader:

- The encoder never emits them. `encode_e4m3fn_rn` saturates at code 126.
- The prefix decode flags them (`STATUS_INVALID_E4M3`) and writes a zero row on both paths, before any value is decoded. The `_hw` decode therefore matches the software output and status bits even for such rows.
- The split, v2 and MMA reader contracts already exclude NaN codes, guaranteed by a clean encode status.

The operator check records both values for these codes, but its pass criterion covers finite codes only.

## Validation

- Local: steps 1-6 of the lane contract (fmt, clippy for host and Linux, mesh-specialize lib tests, xtask Linux clippy, NVPTX PTX build) and a grep showing every `_hw` entry in the PTX. Receipts are in the lane handoff.
- Unit tests cover flag parsing and the naming of the `_hw` tables.
- Device check: `cargo run -p xtask -- specialize kv-fp8-hw-decode-check --ptx <ptx> --device 0 --output <new.json>`. It covers:
  - All 256 codes x 12 FP16 scales (subnormal through 0x7bff): software against hardware, and software against an independent host FP64 decode with BF16 RNE.
  - The prefix decode pair over 1, 5 and 2048 rows. The 2048-row case includes a NaN-code row and a zero-scale row. BF16 and status bits are compared against each other and against `reference/kv_fp8.rs`.
  - All ten split/verify entry pairs (by value and position) on one random FP8 cache at past 0, 2047 and 32767. Rows are 1 for decode and 5 otherwise. The whole FP32 partial workspace is compared, with guards. Capacity tails are NaN-poisoned.

Carrack qualification pending: operator check, sanitizers, token identity with the flag on,
and paired timing. No speedup is claimed. The hardware path removes per-code integer bit
manipulation, but staging is likely bound by global loads.
