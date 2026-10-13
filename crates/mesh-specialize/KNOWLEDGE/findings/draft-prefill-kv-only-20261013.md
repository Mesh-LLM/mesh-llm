# KV-only native MTP draft prefill

Status: Default (feature 23fbe9b4d, default flipped in the commit that follows it). The output tokens are identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/draft-prefill-kv-only-20261013/` (w68: MTP4, OUT=256; order def / kv / kv2 / def2 at 512, 2K and 8K; kv then def at 32K; one repetition per sample).

## Diagnosis

The draft is one transformer layer whose only state is its K/V cache. During draft prefill the hidden output of every non-final prompt row is thrown away (`draft_prefill.rs` keeps only `past`). Even so, the wide path ran the whole block over those rows: the 14336-row Q|gate|K|V projection, prompt attention, attention-out, MLP gate/up (34816 rows) and down, all through T5 Q8 tiles that stream the weights once per 5 rows. Upstream NInfer's `mtp_prefill_chunk` runs only the stem, the K and V projections, the key norm, RoPE on K and the cache append for those rows. That is why NInfer's MTP4 prefill is within 5 ms of its MTP0 prefill (w56).

## Change

`Model::forward_kv_wide` (execution/wide_kv.rs) runs the wide stem (embedding, norms, concat, windowed Q8 FC, input norm), then the K and V slices of the QKV parent, then `prepare_key` and `resident_attention_core::append_kv`. The new `native_mtp_q8_projection_kv_c4/c8` entries instantiate the QKV macro with 1024 output rows and the QKV warp split. Codes and scales are offset to parent rows 6144 (K) and 13312 (V). `ROWS` only sets the output stride, so each output row reduces exactly as it does in the QKV launch. ptxas reports the same resources as `qkv_c4/c8` (47 registers, no spills, 17408 / 9216 B shared). The final 1..5 rows still take the full forward.

## Result

| Prompt | Draft prefill default | Draft prefill KV-only | Full sequence default / KV-only | Steady MTP4 tok/s default / KV-only | md5 |
| --- | --- | --- | --- | --- | --- |
| pg19-512 | 18.74 ms | 2.43 ms | 1459 / 1443 ms | 183.9 / 183.9 | 8c845ed3 |
| wiki-2k | 73.99 ms | 7.86 ms | 1563 / 1497 ms | 194.5 / 194.5 | 4b6b19b4 |
| pg19-8k | 301.7 ms | 29.3 ms | 2966 / 2687 ms | 134.8 / 135.2 | 343ccf2b |
| wiki-32k | 1270.5 ms | 112.9 ms | 6858 / 5674 ms | 178.5 / 181.9 | 7e4bbe96 |

At 512, 2K and 8K the values are means of two samples per arm; 32K is one sample per arm. Token arrays, rounds and acceptance are identical in every pair, and `verify_argmax_chain_equal` is true throughout. Target prefill is unchanged.

Draft prefill now costs about 1.2–3.6 ms per 1K tokens and scales linearly. The remainder is the stem's Q8 FC and the two K/V slices, still on T5 tiles. NInfer runs those as 128-token BF16-dequant MMA GEMMs (`q8_a16_mma` R64T128 and `q8_pair_gemm_mma` C128). Porting them is the next step for this phase, but at ~29 ms at 8K it is no longer the largest row.
