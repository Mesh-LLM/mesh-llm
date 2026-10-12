# Prompt attention without the FP32 output plane

Status: Default (`MESH_SPECIALIZE_PROMPT_ATTENTION_RAW=off`; `on` restores the store). Switch commit 2301ec0c3.
Model: Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0), SM120a.
Evidence: `KNOWLEDGE/evidence/prompt-attention-noraw-20261012/` (w27).

`attention_prompt_bf16` also wrote an FP32 copy of its output (`attn.o.raw`). The attention gate reads
only the BF16 output and no stream reader consumes the FP32 slot, so the host now passes a null pointer and
the kernel skips the store.

| Cell | Default (raw on) | Raw off | Tokens |
| --- | --- | --- | --- |
| Prefill pg19-512 | 11,043 | 11,055 | e5ae2afa both |
| Prefill story-128 | 3,907 | 3,909 | 83ec6843 both |
| Chunked wiki-2k | ~12,270 | ~12,280 | f5bed0c4 both |
| Chunked pg19-8k | ~10,853 | ~10,867 | 81a4a05a both |

The gain is about 0.1%, within run-to-run noise. The change is token-identical and removes dead writes, so
it ships as the default. Rule: the FP32 plane is not where the 8K prompt-attention cost lives; look at the
kernel's tiling and K/V pipelining instead.
