# Fused GDN record and gated decode RMSNorm become defaults (2026-10-11)

Status: Default (commit 933097857). Arithmetic changes, qualified by the quality gate.

- Model: Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0, SM120a).
- Switches: `MESH_SPECIALIZE_GDN_FUSED_RECORD` (default `on`, `off` restores the scratch recurrence) and `MESH_SPECIALIZE_GATED_RMSNORM` (decode default `on`, `off` restores the separate norm).
- Scorer: `xtask specialize qwen-model-score`, `MESH_SPECIALIZE_EXECUTION=stream`, ctx 512, stride 256, logits hash on, corpus `ninfer-ppl-1m-v1-slice12k`. Repeat arms supply the determinism row.

| Arm | Mode | KV | NLL vs NInfer (limit +0.001) | Determinism | Verdict |
| --- | --- | --- | --- | --- | --- |
| dctl + drep | decode | BF16 | -0.00272 | identical | PASS |
| vctl + vrep | verify | BF16 | -0.00390 | identical | PASS |
| f8 + f8rep | decode | FP8 | -0.00263 (vs NInfer FP8) | identical | PASS |

Long-window rows (4096/2048, 8192/4096) were not run.

Throughput at these defaults (w9, OUT=256, one repetition):
- Decode: 65.59 / 65.60 tok/s on pg19-512 / story-128, up from 65.3.
- MTP4 with pool: 160.04 / 113.20 tok/s, up from 127.7 / 99.8. Acceptance is 0.597 / 0.349.
- MTP4 with FP8 KV: 153.94 / 109.75 tok/s.

New token references, from `jq -c '[.repetitions[].generated_token_ids]' | md5sum`:

| Run | md5 |
| --- | --- |
| MTP4 pool, pg19-512 | 283e9005 |
| MTP4 pool, story-128 | b3f8ab76 |
| MTP4 FP8 KV, pg19-512 | 54eaabf4 |
| MTP4 FP8 KV, story-128 | c4f81843 |

The md5s b6696b46 and 2ccc9624 belong to the old record path and no longer apply.

Evidence: `KNOWLEDGE/evidence/default-flips-score-20261011/` contains `score-w9-20261011/cmp-*.log` and `.json`, the run scripts, and `w9-flip-20261011/`.

Rule: an arithmetic change becomes a default only after its own decode, verify and FP8 arms each pass the gate with repeat arms. A repeat of the control arm does not count as the candidate's determinism row.
