# Windowed native MTP Q8 draft projections

Status: Default (commit 47eceab93). The output tokens are identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/draft-q8-window-20261012/` (w60, MTP4, OUT=256, two repetitions).

## Change

Wide draft prefill previously ran the native Q8 projections as one launch per 5-row window. For a tail shorter than 5 rows, it re-ran the last full window, and each window added DtoD chunk and store copies. The projection kernels now read the window index from `%ctaid.y`. One launch covers every window: input and output are offset by `5*y` rows, and each window processes `min(5, rows - 5y)` tokens. Token columns are independent in the MMA, so the results match the per-window launches bit for bit. The FC stem projection kept 5-row windows until ee75e0e47 (see `draft-fc-window-20261012.md`).

## Result (vs w54 wide-row default)

| Prompt | Draft prefill before | Draft prefill after | md5 | Acceptance |
| --- | --- | --- | --- | --- |
| pg19-512 | 23.4 ms | 19.8 ms | 8c845ed3 | 0.602 |
| wiki-2k | 91.7 ms | 77.4 ms | 4b6b19b4 | 0.663 |
| pg19-8k | 369 ms | 312 ms | 343ccf2b | 0.431 |

Decode tok/s, excluding draft prefill: pg19-512 is 181.5 (was 181.3) and wiki-2k is 192.6 (was 192.7). pg19-8k reads 122.6 against 133.7 in w54. That 8K drop is under investigation in w61, which uses the same build and compares the default against `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=5`.

## Rule

Native MTP projections can cover any row count with one grid by giving each 5-token window its own grid row. Don't re-run tail windows.
