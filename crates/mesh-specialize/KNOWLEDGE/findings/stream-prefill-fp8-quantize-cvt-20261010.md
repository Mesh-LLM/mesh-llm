# Hardware E4M3 encode in FP8 activation quantize (2026-10-10)

`fp8_quantize_bf16` (`kernels/nvptx/fp8_quantize.rs`) quantizes every FP8 A8
prefill input. It encoded each element with a software nearest-value search
over E4M3FN codes (about seven decode and compare steps per element). It now
uses `cvt.rn.satfinite.e4m3x2.f32`, the same conversion as
`nvfp4_quantize_ninfer.rs`. Round-to-nearest-even, subnormals and saturation
to 448 (code 0x7E) match the old search, so the codes are bit-identical. The
row amax, the `amax / 448` scale and the per-element division are unchanged.
No switch: the change is bit-identical.

## Results

Carrack RTX 5090, defaults (TMA SwiGLU, TMA linear+add from 1024 rows, TMA FP8
A8). Evidence: `evidence/stream-prefill-fp8-quantize-cvt-20261010/`.

| Check | Before | After |
| --- | --- | --- |
| `fp8_quantize_bf16`, pg19-512 prefill | 4.37 ms / 224 launches | 1.66 ms / 224 launches |
| wiki-2k prefill, 2048 chunks | ~9218 tok/s | 9497-9502 tok/s (+3.1%) |
| pg19-8k prefill, 2048 chunks | ~8430 tok/s | 8663-8666 tok/s (+2.8%) |
| Plain decode, 256 tok | 63.0 / 62.9 | 63.02 / 62.89 tok/s |

Tokens are identical to the previous defaults: decode story-128 `e3266aa9`,
pg19-512 `44ce928a`; chunked wiki-2k `eb383a56`, pg19-8k `dc620de6`.
memcheck, synccheck and racecheck (`--launch-count 4`, kernel regex
`fp8_quantize_bf16`, wiki-2k 2048-row chunk) all exit 0.

## Fused RMSNorm + quantize

With the quantize at 1.66 ms per pg19-512 prefill, fusing it into the
preceding RMSNorm (NInfer `gdn_input_proj` / `attn_input_proj`) could save at
most about 1.7 ms, roughly 2% of the forward. It was not ported.
