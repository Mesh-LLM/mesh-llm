# TMA FP8 prefill without the FP32 plane

Status: Default since 2026-10-12 (`MESH_SPECIALIZE_FP8_PREFILL_RAW=off`; `on` restores the plane).
Model: Qwen3.8-27B NVFP4, RTX 5090 (SM120a), Carrack GPU0.
Commits: 1e9d2864d (switch), default flip after w24.

The TMA FP8 A8 prefill epilogue wrote a scalar FP32 `unrounded` copy of every
projection output next to the BF16 result. No default-path kernel reads the
`{name}.raw` planes. At 2048 rows x 16384 channels that is 134 MB of extra
stores per projection, more than the FP8 weight read. Passing a null pointer
skips those stores; BF16 output is unchanged.

| Cell | raw on | raw off | md5 (both) |
| --- | --- | --- | --- |
| Prefill pg19-512 | 10,665 | 10,797 (+1.2%) | e5ae2afa |
| Prefill story-128 | 3,786 | 3,807 (+0.5%) | 83ec6843 |
| Chunked wiki-2k | 11,940 | 12,100 (+1.3%) | f5bed0c4 |
| Chunked pg19-8k | 10,590 | 10,727 (+1.3%) | 81a4a05a |

Evidence: KNOWLEDGE/evidence/fp8-prefill-noraw-20261012/ (w24 runs, w24.sh).
Rule: diagnostic FP32 planes cost real bandwidth in prefill; write them only when
an audit reader asks for them.
