# Opt-in W4 attention input

Based on HEAD `785cdf8fb1cfb18e21a499c2d7ea6d8dae1320cf`.
`MESH_SPECIALIZE_FP8_ATTN_W4=on|off` defaults off and rejects other values.
The noncanonical attention-input caller selects `fp8_gap_attn_t5_w4s1` only
for FP8, five verify rows, K5120, N>=10240, and an otherwise admitted W16
projection. Alignment and N%16 admission remain required. GDN, MLP, head,
paired K/V, other row counts, and the baseline schedule retain their paths.
The execution report's `verify_schedule.attention_w4` records the requested
switch, resolution, kernel, geometry, and successful host enqueue count.
Counts include capture, not graph replay launches.

Operator evidence from RTX5090, T5/K5120, alternating CUDA events:
`/data/parity4-evidence-20261025/kernel-gap-t5-20261029-sTWpXK/operators.json`.
All operator correctness checks passed in that parent run.

| N | W4 time / current W16 time |
| --- | --- |
| 1024 | 1.430 |
| 6144 | 1.120 |
| 10240 | 0.893 |
| 12288 | 0.932 |
| 14336 | 0.947 |
| 16384 | 0.925 |

The measured Rust entry uses capacity8 and 8192 static shared bytes, not the
NInfer capacity16 segmented attention implementation. It changes accumulation
order and is classified CHANGED. These operator ratios do not establish request
speedup or quality. The parent A/B script uses seven alternating pairs per KV
dtype, pg19-8k, MTP4, 256 outputs, and raw-ids-v2 timing. No GPU was used by the
integration helper. Host/PTX gate evidence is in `.omo/notes/w4attn.md`.

REJECTED: the request A/B (seven alternating pairs per KV dtype, pg19-8k, MTP4, 256 outputs)
measured BF16 median on/off 0.9997 and FP8 1.0019 (slower), with generated IDs differing in all
14 pairs. Evidence: `/data/parity4-evidence-20261025/w4attn-request-ab-20261029-d91jLj/comparisons.json`.

Source removed in this change (refactor(mesh-specialize): remove rejected FP8 W4 attention-input selector); see git history.
