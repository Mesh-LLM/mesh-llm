# Windowed native MTP Q8 draft FC

Status: Default (commit ee75e0e47). The output tokens are identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/draft-fc-window-20261012/` (w63, MTP4, OUT=256, `ORDER="def= def2="`, one repetition per arm).

## Change

The wide draft stem FC was the last Q8 op still launched once per 5-row window, with a DtoD chunk and store copy around each launch. It now uses the same `%ctaid.y` window index as the projections in 47eceab93: one launch covers every window, each window reads and writes rows `5*y..`, and processes `min(5, rows - 5y)` tokens. Fewer than 5 rows still use T1 launches through `wide_project::windows`.

## Result (vs w62, the pool-cap build without this change)

| Prompt | Draft prefill w62 | Draft prefill w63 | Steady MTP4 tok/s w62 / w63 | Full sequence w62 / w63 | md5 |
| --- | --- | --- | --- | --- | --- |
| pg19-512 | 19.85 ms | 19.19 ms | 181.3 / 181.4 | 1480.5 / 1478.9 ms | 8c845ed3 |
| wiki-2k | 77.64 ms | 74.86 ms | 192.7 / 192.7 | 1578.6 / 1575.9 ms | 4b6b19b4 |
| pg19-8k | 311.4 ms | 299.4 ms | 133.6 / 133.7 | 2990.9 / 2978.8 ms | 343ccf2b |

Values are means of the two arms. The generated token arrays compare equal to w62 on all three prompts, acceptance is unchanged (0.602, 0.663, 0.431) and `verify_argmax_chain_equal` is true in all six samples. Target prefill is unchanged (44.7, 163.6, 738.9 ms).

Draft prefill drops about 3.5%, roughly 12 ms at 8K. Steady round cost does not change, as expected: the FC change only runs during draft prefill. This is two samples per prompt, not a paired seven-repetition result, and 32K was not run.

## What is left in draft prefill

Every Q8 op now runs as one grid, but each grid row is still a T5 tensor-core tile. Weights are re-read once per 5 rows, so draft prefill is bounded by T5 projection throughput. The next step is a wider Q8 tile that reuses weights across more rows; profile the phase first.
