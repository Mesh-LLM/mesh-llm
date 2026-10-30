# Prefill residual + RMSNorm + activation-quantize fusion: promotion evidence, 2026-10-30

Unset `MESH_SPECIALIZE_PREFILL_FUSED_QUANT` now runs `prefill_fused_quant` on the three admitted
prefill edges (GDN input norm -> FP8 QKV/Z, attention input norm -> FP8 Q/K/V, post-block residual
norm -> FP8/NVFP4 fused SwiGLU) for 9..=2048 rows at width 5120; every other schedule keeps the
separate launches. `off` keeps the separate norm and quantize launches as the control. It writes
bitwise the same codes and scales (EXACT). NInfer launches these separately, so this goes beyond
NInfer's technique (the decode attribution already shows activation quantize -0.098 ms/round for us).

Prefill A/B (Carrack GPU0, 7 alternating pairs, pg19, 2 outputs;
`/data/parity4-evidence-20261025/fquant-ab-20261030`, bundle f001625a15 + patch):

| KV | Prompt | on/off median | Range | IDs identical |
|---|---|---|---|---|
| BF16 | 8192 | 0.9934 | 0.9922 - 0.9947 | 7/7 |
| BF16 | 2048 | 0.9931 | 0.9906 - 1.0045 | 7/7 |
| FP8 | 8192 | 0.9954 | 0.9933 - 0.9996 | 7/7 |
| FP8 | 2048 | 0.9920 | 0.9794 - 1.0043 | 7/7 |

Safety (`/data/parity4-evidence-20261025/san2-20261030`): `prefill-fused-quant-check` under
synccheck 0 errors, racecheck 0 hazards, memcheck 0 errors (all_passed true). Host gates: fmt,
mesh-specialize lib tests, clippy.
