# One-pass MTP teacher rows

Status: Default since the commit that flips `MESH_SPECIALIZE_MTP_TEACHER_ROWS` to `batched` (feature added in 7472e5538). Output tokens are identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/mtp-teacher-rows-20261013/` (w66: MTP4, OUT=256, order ser / bat / bat2 / ser2, one repetition each).

## Change

After each round the draft is taught the 1 to 5 accepted rows. Rows 2..4 used to run the draft block once per row with T1 kernels, plus per-row DtoD copies (`forward_serial`). The Q8 projection and FC kernels already mask a partial 5-token window, so `batched` now sends 2..4 rows through one `forward_rows` pass: one T5 launch per projection and one multi-row attention. Only host validation changed; one and five rows are untouched. The same switch also covers a 2..4-row final chunk of draft prefill.

## Result

| Prompt | Teacher ms/round serial / batched | Steady MTP4 tok/s serial / batched | Full sequence ms serial / batched | md5 |
| --- | --- | --- | --- | --- |
| pg19-512 | 1.876 / 1.626 | 181.2 / 183.5 | 1480.7 / 1462.9 | 8c845ed3 |
| wiki-2k | 1.601 / 1.434 | 191.8 / 194.4 | 1582.1 / 1563.7 | 4b6b19b4 |
| pg19-8k | 2.054 / 1.928 | 133.5 / 134.5 | 2982.6 / 2969.2 | 343ccf2b |

Values are means of the two samples per arm. Tokens, rounds (75/70/95) and acceptance (0.602/0.663/0.431) are identical in every sample, and `verify_argmax_chain_equal` is true throughout. T5 columns could round differently from T1, but no proposal changed here. Draft prefill drops by 0.4–0.8 ms because the final chunk also takes the one-pass path.

The teacher phase still costs about 1.4–1.9 ms per round, roughly two M=1 draft steps. Part of that is the proposal head on the last row and the host round trip that returns the token.
