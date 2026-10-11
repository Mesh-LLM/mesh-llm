# Native MTP with FP8 target KV, and Q8/embedding sync removal (2026-10-11)

Status: Opt-in for FP8 KV (`MESH_SPECIALIZE_KV_DTYPE=fp8`; direct FP8 attention is on by default).
The sync removal is active whenever `MESH_SPECIALIZE_DEVICE_POOL=on`.
Model: Qwen3.8-27B NVFP4. GPU: RTX 5090 (Carrack GPU0, SM120a).
Evidence: KNOWLEDGE/evidence/fp8-mtp-20261011/ (mtp4.log, JSONs, w6.sh).

## Change
- The native MTP draft keeps its own BF16 KV in `ResidentState` and never reads target KV.
  The `ensure_bf16` guards in `resident_native_mtp_forward.rs` and `resident_mtp.rs` were
  removed for that reason. Stream speculation and the round control now admit direct FP8 KV.
- Audit fix #1 (mtp-round-host-audit-20261011.md): the success-path drains in
  `native_mtp_q8_projection/launch.rs` (2 sites) and `resident_embedding.rs` (2 sites) now use
  `synchronize_unless_pooled`.

## Results (MTP4, OUT=256, pool on, alternated, 2 runs per arm)
| Arm | pg19-512 tok/s | story-128 tok/s | acceptance | md5 |
| --- | --- | --- | --- | --- |
| BF16 before (w4) | 121.7 | 94.8 | 0.545 / 0.365 | b6696b46 / 2ccc9624 |
| BF16 after | 124.9 / 124.9 | 97.8 / 97.8 | 0.545 / 0.365 | b6696b46 / 2ccc9624 |
| FP8 KV | 129.7 / 129.6 | 93.2 / 93.0 | 0.575 / 0.343 | d81b91ac / 8af72369 |
| NInfer d44ab584 (FP8) | 196.9 | 150.8 | — | — |

The BF16 tokens are unchanged. FP8 output is coherent text and is deterministic across runs.
FP8 still needs the quality gate (fp8 arm of score-w7) before it can count as a qualified
configuration.

## Rule
MTP4 now runs with matched FP8 KV, so the remaining MTP gap against NInfer is round cost, not
KV dtype.
