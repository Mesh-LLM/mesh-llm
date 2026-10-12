# NInfer FP32 SiLU, single-pass RMSNorm and verify fused GDN defaults (2026-10-12)

Status: Default. Commits 3bf61a6f4 (RMSNorm v2 + VERIFY_FUSED_GDN on), cfff8deb4, 269a75d06,
d30f7b586, 9920ee7a0, 5db8521f2 (MESH_SPECIALIZE_DECODE_SILU, default `ninfer`), de32da431
(long native MTP draft prefill uses batched rows above 2048 prompt rows).
GPU: RTX 5090 (Carrack GPU0), SM120a. Evidence: KNOWLEDGE/evidence/silu-norm-defaults-20261012/.

## Quality (compare_scores.py schema v2, ctx512 stride256, vs NInfer d44ab584 same KV dtype)

| Arm | Mode | NLL vs NInfer | Determinism | Verdict |
| --- | --- | --- | --- | --- |
| nd (NORM_KERNEL=v2) | decode BF16 | -0.00262 | true | PASS |
| nv (NORM_KERNEL=v2) | verify BF16 | -0.00410 | true | PASS |
| nf8 (NORM_KERNEL=v2) | decode FP8 KV | -0.00306 | true | PASS |
| vfg (VERIFY_FUSED_GDN=on) | verify BF16 | -0.00401 | true | PASS |
| sd (DECODE_SILU=ninfer) | decode BF16 | -0.00259 | true | PASS |
| sv (DECODE_SILU=ninfer) | verify BF16 | -0.00401 | true | PASS |

Long-window rows (4096/2048, 8192/4096) not run.

## Speed (w19, all other defaults current, OUT=256, single process per arm, two repeats)

| Cell | repo SiLU | decode-only NInfer SiLU | NInfer SiLU |
| --- | --- | --- | --- |
| Decode pg19-512 / story-128 tok/s | 66.53 / 66.68 | 72.45 / 72.60 | 72.49 / 72.64 |
| MTP4 pool pg19-512 tok/s (acc) | 158.29 (0.556) | 158.44 (0.556) | 168.30 (0.587) |
| MTP4 pool story-128 tok/s (acc) | 124.33 (0.378) | 124.27 (0.378) | 123.46 (0.357) |

Token md5 (all reps): decode ninfer 9969b648 / 075581b5; MTP4 ninfer 8c845ed3 / 498f1b82.
MTP4 wiki-2k (pool) 160.90 tok/s, acc 0.628. pg19-8k MTP4 failed in w19 with
`rows must be in 1..=2048` (engine/session.rs MAX_ROWS in the serial draft prefill); fixed by
de32da431, re-test in w20.

## Rule

The FP64 SiLU (kernels/nvptx/silu.rs `silu`) cost ~9% of decode on SM120 (FP64 1/64 rate) in
the NVFP4 SwiGLU A16 and FP8 GDN conv epilogues. `MESH_SPECIALIZE_DECODE_SILU=repo` restores it.
