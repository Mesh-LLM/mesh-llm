# FP8 prefill fused Q|K|V split-K tail: rejected, 2026-10-30

Candidate `MESH_SPECIALIZE_FP8_PREFILL_SPLITK=on` (patches `.omo/notes/splitk.patch`, rebased and
fixed as `splitk3.patch`; not committed) ported NInfer's fused attention Q|K|V 896-tile grid with
`Fp8A8TmaSplitKSchedule<...,170,4,8>`: 850 full CTAs plus 170 K-slice CTAs for the 46 tail tiles,
FP32 partials and a fixed-order reduce. Arithmetic: CHANGED (deterministic run to run).

Attribution that motivated it (per 8K prefill vs NInfer): attention Q|K|V +3.3 ms from real wave
quantization (our Q alone ran 768 tiles = 4 waves + 88, then a separate K+V launch). The larger GDN
qkv+z gap (+9.8 ms) had the same grid as NInfer and was addressed by the producer-warp mainloop
(4695d9d591), not split-K.

Real-model defect found and fixed: the first model run produced `nonfinite logit at 0` although the
operator check passed. The arena planner could place the K or V output over the Q quantized input
(`attn.q.codes`/scales) because it considered that input dead after Q's own step, while the fused
launch still read it and the reduce re-read the row scales. The existing TRIPLE path already extends
those lifetimes (`fp8_prefill_triple.rs` `extend_lifetimes`); split-K had not requested it. With the
fix the failing case passed and the operator check passed.

Prefill A/B after the fix (Carrack GPU0, 7 alternating pairs, pg19, 2 outputs;
`/data/parity4-evidence-20261025/splitk3-20261030`):

| KV | Prompt | on/off median | Range |
|---|---|---|---|
| BF16 | 8192 | 0.9988 | 0.9958 - 0.9994 |
| BF16 | 2048 | 0.9977 | 0.9873 - 1.0080 |
| FP8 | 8192 | 0.9986 | 0.9969 - 0.9996 |
| FP8 | 2048 | 0.9984 | 0.9910 - 1.0157 |

Decision: REJECTED as a default. A 0.1-0.2% prefill gain does not justify CHANGED arithmetic, so the
NLL gate was intentionally skipped. Kept as negative evidence; the arena-aliasing lesson applies to
any future fused multi-output projection: request lifetime extension for inputs read after the
first output is written.
