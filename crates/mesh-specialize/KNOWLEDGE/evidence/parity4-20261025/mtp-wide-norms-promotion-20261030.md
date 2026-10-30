# MTP wide norms (MESH_SPECIALIZE_MTP_OPS): promotion evidence, 2026-10-30

Unset `MESH_SPECIALIZE_MTP_OPS` now selects `mtp_embedding_norm_wide` / `mtp_residual_norm_wide` for
native MTP draft rows 1..=5 at width 5120; `off` keeps `embedding_norm_bf16` / `residual_norm_bf16`
as the control. `MESH_SPECIALIZE_MTP_ATTENTION` stays default off (BF16-only, not separately
A/B-measured; FP8 variant withdrawn after spilling builds). Arithmetic: EXACT for the norms.

Target: the post-promotion attribution (`/data/parity4-evidence-20261025/reattr-head-e7f863fe14-20261030`)
ranks MTP draft norms/residual/SwiGLU/embedding as the largest decode gap, +0.246 ms/round in both
KV modes (ours 0.311 vs NInfer 0.065).

Decode A/B (Carrack GPU0, MTP4 pg19-8k, 256 outputs, 7 alternating pairs per KV):

| KV | Draft ms/round | Teacher | Decode round | Verify | IDs / rounds / acceptance |
|---|---|---|---|---|---|
| BF16 (`mtpops2-20261030`, bundle 88e269f4eb) | 0.9331 [0.9325, 0.9350] | 0.9495 | 0.9897 [0.9893, 0.9903] | 1.0001 | identical 7/7 |
| FP8 (`mtpops3-20261030`, bundle e7f863fe14) | 0.9278 [0.9262, 0.9282] | 0.9563 | 0.9897 [0.9892, 0.9900] | 1.0001 | identical 7/7, rounds 89/89 |

Safety (`mtpops2-20261030`, graph auto and off): synccheck, racecheck (0 hazards) and memcheck all
clean; SASS shows 5 unpredicated BAR.SYNC per entry (barrier-fixed kernel shared with 88e269f4eb).
Operator check `mtp-ops-check` passed. Host gates: fmt, mesh-specialize lib tests, clippy.
