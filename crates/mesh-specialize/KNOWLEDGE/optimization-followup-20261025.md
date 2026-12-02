# Focused NInfer follow-up, 2026-10-25

Historical checkpoint. The [current TODO](../TODO.md) and
[qualification queue](../PLAN.md#active-ninfer-qualification-queue-2026-11-26)
supersede the open boxes below. Their outcomes and limits remain as evidence.

Baseline: ours `621842d01c`, NInfer `2c94555b` on Carrack GPU0. The ten stage-3
lanes are qualified and promoted. This follow-up keeps new arithmetic and schedule
experiments default off and stops at a focused validation checkpoint before a full sweep.
After that checkpoint the user approved the recommended chunk-head skip as the
default. Explicit `MTP_PREFILL_CHUNK_HEAD=run` remains the opt-out. FC K64 and
reciprocal quantization remain off by default because of their negative request results.

## First serial implementation batch

- [x] Implement an FC-only tiled draft prompt candidate, `MTP_Q8_FC_PREFILL=r64t128-k64`.
  Source reviewed; resource check found 102 registers and zero spills. Focused GPU
  operator gate passed; early model result is negative, draft prefill 1.3758 of control.
  Keep the default
  five-row window and existing negative wide-FC-plus-KV experiment as controls.
  NInfer's actual N5120/K10240 prompt dispatch is R64T128 above 48 tokens.
- [x] Add isolated `MTP_PREFILL_CHUNK_HEAD=skip`, retaining hidden-row export,
  final-chunk selection, cursor semantics, reuse, and optional interleaved draft prefill.
  Two 8K pairs retain short output IDs and cursor, target prefill 0.9969 of control.
  GPU boundary/reuse/fused-state equivalence remains unqualified.
- [x] Add `PREFILL_FP8_QUANTIZE=reciprocal` using reciprocal scaling
  and packed conversion. Preserve the exact default and label changed arithmetic.
  Focused 54-case operator gate passes. Early prefill ratio 0.9973, but changed
  acceptance adds a round and request wall is 1.0169. No quality or promotion claim.
- [ ] Prefill reciprocal-square-root norm candidate is a later batch. The first
  checkpoint is capped at the three reviewed candidates above.

## Validation checkpoint

- [x] Run focused host tests, host/Linux checks and warning-denying Clippy serially;
  compile PTX once for the reviewed batch and inspect candidate resources.
- [x] Run 993 host library tests and 21 Linux-only selector/oracle/export tests.
- [x] Build one Carrack bundle and hold one GPU lock for operator checks, selection,
  repeated determinism, and short paired model trials. Stop or restore a container
  only with current-session authorization. Never touch the service NInfer build.
- [x] Use isolated flags and a combined arm, the same base configuration and fixed
  capacity. The user authorized stopping `comfyui-mcp` and leaving it off for now;
  preserve that state at this checkpoint. Judge prefill/draft-prefill/round separately from acceptance-sensitive
  request time. Short trials are an early signal, not long-quality qualification.
- [x] Record negative results without relaxing tolerances. No default promotion.
- [ ] Complete racecheck and broader model-state/quality qualification if a future
  batch continues a candidate. Memcheck/synccheck passed; FC racecheck was stopped
  intentionally at this early checkpoint, and quantizer racecheck did not run.

Results and remaining validation: `evidence/followup-20261025/README.md`.

## Remaining performance investigations

- [ ] Find the actual prompt-attention duration cause. Both current loops have two
  CTA barriers per key tile and overlap the next copies with softmax/PV.
- [ ] Compare separate K/V cache encoding and remaining GDN gating/norm work by
  current dispatch; preserve stage-3 fused paths rather than recreating them.
- [ ] Compare residual verify projection GEMMs by shape and schedule. A TMA
  producer/register split is not a universal explanation for sliced-K kernels.
- [ ] Measure session zeroing, session reuse, and FP8 SwiGLU Bulk independently.
  Their combined configuration difference does not prove attribution.

## Broader implementation and qualification backlog

- [ ] Define request scheduling, admission, and executor submission/retirement.
- [ ] Define paged context records and ownership before changing cache addressing.
- [ ] Integrate resident prefix checkpoints, suffix equivalence, and eviction.
- [ ] Define and implement non-greedy sampling and speculative acceptance contracts.
- [ ] Qualify draft graphs and device acceptance independently of decode/verify graphs.
- [ ] Align request timing boundaries and prove server-side token identity. Use
  `--proposal-head optimized` for a proposal-head-matched NInfer comparison.
- [ ] Audit current-stack sanitizer, rejection/EOS/tail, replay, and long-quality
  coverage against later receipts; the October 13 ledger is not current evidence.

## Corrections to earlier records

The October 24 structural comparison contains historical pre-lane measurements.
Its three-versus-one barrier claim is contradicted by both current source loops.
Its R128T64 draft-FC recommendation names the wrong dispatch for this shape.
An R64T128 candidate already exists and failed the recorded real-cache tolerance
and speed gates; it must be repaired, not merely enabled. Interleaving draft history
already measured neutral because it moved work without removing it.

Post-lane prefill profiling found aggregate FP8 GEMMs 10.5 ms faster than NInfer
and aggregate NVFP4 only 3.7 ms slower at 32K. The older approximately 85 ms GEMM
register estimate is not a current measured opportunity. Likewise, the recent
quick `mtp4-fp8` run left NInfer on its full proposal head while ours used the
indexed head. Its report retains historical timing/token-identity limitations.

Sources: `findings/ninfer-stage3-20261024.md`,
`findings/mtp-draft-prefill-wide-q8-20261022.md`,
`findings/fix-wave-qualification-20261023.md`, and
`evidence/stage3-defaults-bench-20261025/report.md`.
