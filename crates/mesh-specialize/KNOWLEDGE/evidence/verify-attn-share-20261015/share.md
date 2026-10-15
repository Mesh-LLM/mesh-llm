# MTP4 verify attention share

Nsight Systems 2024.6.2 CUDA activity durations, real MTP4, both target graphs off; separate uninstrumented default graph-on runs. Three fresh processes per arm/context.

| Input | Family | ms/round | % eager decode wall |
|---:|---|---:|---:|
| 8192 | draft | 2.0372 | 10.76% |
| 8192 | teacher | 0.8351 | 4.41% |
| 8192 | verify attention | 1.3327 | 7.04% |
| 8192 | verify MLP/linear | 12.7437 | 67.28% |
| 8192 | other | 1.9921 | 10.52% |

8192: graph-on 144.483 tok/s, 18.5780 ms/round; eager traced 18.9407 ms/round. Zero verify-attention ceiling: eager +7.57% tok/s; graph-on estimated +7.73% tok/s.

| 32767 | draft | 2.4950 | 11.76% |
| 32767 | teacher | 0.8918 | 4.20% |
| 32767 | verify attention | 3.0752 | 14.49% |
| 32767 | verify MLP/linear | 12.7390 | 60.03% |
| 32767 | other | 2.0203 | 9.52% |

32767: graph-on 188.846 tok/s, 20.7740 ms/round; eager traced 21.2213 ms/round. Zero verify-attention ceiling: eager +16.95% tok/s; graph-on estimated +17.38% tok/s.

Segment trace at fp8_embedding_gather. Recorded target blocks require 48 gdn_recurrent*_record launches; end at last greedy finish. Last N recorded blocks select timed repetition, N=speculation.rounds. Attention includes attention_split* core and reduce only. Linear includes fp8/nvfp4 projections, SwiGLU and LM head, excluding embedding and quantization. Other is decode wall minus draft, teacher, attention, and linear; includes GDN, norms, fold, copies and launch/host gaps.

## Source evidence
- crates/mesh-specialize/src/kernels/cuda/resident_model_bench.rs:87-90 rejects STREAM_PROFILE with speculation
- crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/decode.rs:405-440 recorded verify follows draft
- crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/decode.rs:446-468 fold then teacher
- crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_record.rs:44-46 recorded GDN kernel names
- crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/bench.rs:72-85 rounds and phase_seconds

## Limitations
- Eager tracing adds host overhead. Kernel GPU durations are not synchronized CUDA-event profile times.
- Graph-on ceiling is an estimate transferring eager attention milliseconds per round to uninstrumented graph-on wall; assumes unchanged kernels, acceptance and no overlap benefit. It is an upper bound for removing ALL verify attention, not a measured Q-cache speedup.
- Draft and teacher are host phase timers; queued fold work may complete inside a later phase.
- wiki-32k has 32767 input tokens. Decode emits 255 tokens after prefill.
