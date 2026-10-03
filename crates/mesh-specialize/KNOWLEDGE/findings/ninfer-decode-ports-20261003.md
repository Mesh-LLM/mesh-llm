# Ninfer decode ports: FP8 A16 GEMV and register GDN recurrence (2026-10-03)

Status: opt-in, timed, not scored. Token streams diverge from the control, so
neither schedule can become the default until it passes the 2026-10-02 gate in
`quality-gates.md` (decode-mode `qwen-model-score`). No sanitizer runs yet.

## What changed

- `kernels/nvptx/fp8_a16_decode.rs` now follows the pinned Ninfer
  `fp8_a16_gemv.cuh` schedule (e31bc99, Apache-2.0): 8 warps x 2 rows per CTA,
  256-value phases unrolled x2, 8-byte code packs, four FMA chains per row
  mapped like Ninfer, chain sum then warp reduce, row scale last. Selected by
  `MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16` for rows==1 and width%256==0,
  including the 248,320-row head (Ninfer uses sliced-K MMA there; not ported).
- `kernels/nvptx/gdn_recurrent_ninfer.rs` ports `recurrent.cuh`: 4x4 FP32 state
  tile in registers per lane, grid (value_heads,1,8), block (32,4). Uses our
  precomputed decay and normalized q/k. Selected by
  `MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=ninfer`, rows==1 only.
- First FP8 port ran at 28.4 tok/s. The PTX spilled the accumulators to an
  88-byte local depot because they were indexed by loop variables. Rewriting
  the accumulate step with constant indices removed all local memory (48 FMA,
  0 `ld/st.local`). Trial d was stopped when the PTX changed mid-run; see its
  `CONTAMINATION.txt`. Only its story-128 rows predate the change.

## Timing (trial e)

Combined control path, 256 outputs, 2 repetitions, forward then reverse order,
GPU exclusive (services stopped and restored, health ok). PTX `04e839bb...`,
xtask `400083af...`. Decode tok/s / prefill tok/s / first token differing from
control.

| Candidate | 106 inputs | 512 inputs |
|---|---|---|
| control | 45.08 / 306.9 / - | 40.52 / 328.0 / - |
| fp8 a16 | 49.93 / 306.5 / 26 | 44.44 / 328.0 / 14 |
| gdn ninfer | 49.93 / 306.7 / 8 | 44.40 / 328.0 / 14 |
| both | 55.99 / 306.2 / 45 | 49.15 / 327.9 / 164 |

Each schedule is worth about 10%; together +24% at 106 and +21% at 512.
Repetitions are token-equal within each candidate. Prefill is unchanged.

## Not run

Quality scoring, memcheck/racecheck/synccheck, the feature-projection GPU probe
against the FP64 reference, long-context timing, Carrack native tests on the
register-fixed tree (Linux-target Clippy passes locally).

Evidence: `evidence/perf-ports-20261003/`.
