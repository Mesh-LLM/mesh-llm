# Inactive canonical FP8 fused-add rows, 2026-10-25

Status: implemented source and pure tests; NOT BUILT, NOT GPU VALIDATED.
No production registration, selector, or dispatch change is included.

The candidate adds three entrypoints in `kernels/nvptx/fp8_a16_add_token_rows.rs`.
Dynamic uses the ordinary mainloop, chain sum, shuffle reduction, residual load,
`fma.rn.f32(total, scale, residual)`, and one BF16 RNE store. Static K6144 and
K17408 call the original `linear_add_static` with rebased token pointers.
The only intended existing-source changes are `pub(super)` on `load_bf16` and
`linear_add_static`. No existing entrypoint body was extracted or rewritten.
Tool-triggered rustfmt ran on edited Rust files; parent must check the existing
file diff and baseline PTX before accepting preservation.

`src/kernels/canonical_fp8_add_rows.rs` provides explicit `Policy`, symbol pairs,
shape validation, and `check(ptx, device)`. The callable CUDA trial is
`src/kernels/cuda/canonical_fp8_add_rows_trial.rs`; it performs actual separate
ordinary launches for every token and reads both outputs back. No CPU output is
substituted for the ordinary device control.

## Coverage implemented, not executed

297 shape/pattern/policy cases, each with four variants: normal/reversed token
order, different unused-row poison bytes, and disjoint/in-place residual output.
The case count is 225 dynamic small cases, 60 static small cases, and 12 real-shape
synthetic cases. Variants are not counted as additional cases.

- Dynamic: K=256,6144,17408; N=1,15,16,17,33; T=1..5; three patterns.
- Static K6144/K17408: N=16,32; T=1..5; three patterns.
- N=5120 at K6144/K17408, T=1,3,5 under dynamic and matching static policies.
- Random finite, cancellation, and signed even/odd BF16 ties with residual
  cancellation that exposes premature projection rounding.
- All output BF16 bits compared to actual ordinary kernels per token.
- Independent FP64 host dots on at most 17 channels per token, shared host
  decoder from `reference/canonical_fp8_rows.rs`, no device helpers.
- The SIMT relative bound remains gamma(K/32+7)+K*FP64_EPSILON; apply it to
  scaled absolute dot terms plus absolute residual. The BF16 store adds the
  existing half-ULP bound `(abs(value)+error)/256` plus FP32 minimum normal.
  No tolerance can waive a differing ordinary BF16 bit.
- 256-byte guards on every allocation, six allocated input/residual/output rows,
  extra channel/token CTAs, unused rows and immutable input readback checks.
  Reversal also verifies token independence under changed unused-row poison.
- CUDA event timing at the real synthetic shapes for disjoint, normal order:
  three warmups, twenty windows, ordinary T launches versus one candidate launch.
  Transfers and allocation are outside timing. This is kernel-window time,
  not model decode, quality, or whole-request throughput.

The existing verify down-add epilogue only admits `Arithmetic::Nvfp4` in
`src/kernels/cuda/stream_forward/verify_schedule/epilogues.rs::verify_down_add`.
Its weights and ABI differ from FP8. No comparable fused FP8 verify-add symbol
was established; that optional timing is explicitly omitted in the report.

## Remaining parent gates

Parent owns registration in host/CUDA/device module roots, build-manifest and
assembly inventory updates, standalone CLI route, Cargo, PTX generation and
GPU execution. Exact integration is in
`/tmp/ninfer-parity-ulw.eusdSw/canonical-fp8-add-receipt.md`.

All Cargo format/check/Clippy/tests, Miri, PTX compilation and generated-body
preservation checks, SM120 resource reports, full operator comparison,
memcheck/synccheck/racecheck, event timing, full-model identity, long quality,
graph/eager reuse/fold validation, and matched performance are UNRUN here.
The earlier projection slice's 535 cases and resources do not qualify this slice.
No register count or speedup is claimed. The operator records actual resources
and fails if local/shared bytes are nonzero or a 256-thread block is unsupported.

Pure tests cover shape rejection, signed BF16 ties and once-rounding,
independent row reversal, FMA versus separate product/add, and rejection of a
single BF16 bit change even when the numerical bound accepts it. These tests
are authored, not passed. The reused independent decoder's tests are included
under this reference module as well.
