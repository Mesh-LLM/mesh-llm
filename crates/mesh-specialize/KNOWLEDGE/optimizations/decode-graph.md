# Opt-in whole-token decode graph (`MESH_SPECIALIZE_DECODE_GRAPH`)

Status: default (`auto`) since 2026-10-04. Absent means replay when the attention profile
(exact or split-decode) and KV dtype (BF16) admit it, else eager; `off` forces eager, `on`
requires an admissible stack. The `EXECUTION=graph` harness disables the auto graph.
Evidence in `evidence/portssplit-qualification-20261003`: trial `perf-mg-20261004-q`
(explicit `on`) 61.27/61.13 decode tok/s at 106/512 inputs vs eager 60.36/60.23, every
generated token identical; `perf-graphdefault-20261004-r` (no env, xtask `efbb55aa...`,
PTX `85f17cce...`) 61.27/61.13, tokens identical, captures 1, replays 510, updates 0;
`san-graph-20261004-a` whole-model memcheck and synccheck on defaults, 0 errors.
Whole-model racecheck not run (host RAM limit, see the portssplit finding). The
`cuGraphExecUpdate_v2` path (session buffer change) is untested on GPU: updates stayed 0.

## Design

Follows Ninfer `src/core/decode_graph.{h,cpp}` (Apache-2.0, e31bc99): capture the
whole M=1 decode once, instantiate, `cuGraphExecUpdate` when node parameters
change, one `cuGraphLaunch` and one host sync per token. Positions live on device
as in `src/models/qwen3_5/program/decode.cpp`.

`on`: the first M=1 `StreamForward::forward` captures (at past 0, base RoPE) and
launches; later M=1 forwards upload 8 bytes `[token|past]` to an owned ingress
buffer, launch, synchronize once, read the 16-byte greedy record, and download
logits only when requested. M>1 (prefill) stays eager.

## Per-token values (M=1, default stack)

| Value | Consumer | Handling |
| --- | --- | --- |
| token | embedding gather | captured DtoD ingress[0..4] → token slot as the first node |
| past | KV append, exact attention | existing `*_position` entries read ingress[4..8] |
| RoPE cos/sin addresses | Q/K prepare | `attention_qk_prepare_position` offsets base tables by device past |
| past / split plan | split decode partial | existing `attention_split_decode_bf16_position`; grid `[4, split_count(capacity), 1]` is already fixed for every past and inactive splits write neutral records, so no split-count bucket or update exists; reduce takes no past |
| KV/state addresses | all layers | fixed per session; a new state address/extent/capacity re-captures and updates the executable |

Paired A/B, FP8 A16 GEMV/fused residual, Ninfer GDN recurrence/fusions and prmt
NVFP4 decode take only pointers and shape constants at M=1. Chunked GDN, wide
NVFP4 and native FP8 prefill and prompt attention never run at M=1.

Chosen approach: device-resident position. It changes zero kernels: every needed
device-position entry already existed. Exec-update of per-token kernel node
parameters would need node handles for ~4 nodes per attention layer each token.

## Remaining rejections

- KV FP8 (`MESH_SPECIALIZE_KV_DTYPE=fp8`): `KvFp8::bind` plans host per-past codec
  row ranges and checks encode status per step; rejected at construction.
- warp-fp64, unrolled-fp64, staged-fp64, online attention: no position variant.
- `MESH_SPECIALIZE_EXECUTION=graph` and this mode are exclusive. That harness now
  also admits split-decode and paired A/B (same device-position path).

## Report

`stream_forward.decode_graph`: `mode`, `captures`, `replays`, `updates`,
`update_fallback_instantiations`, `instantiations`, `launches`.

## Open

Parent must build, run the stream check with `on` versus `off` (token, logits,
all-state hashes), time decode, run memcheck/synccheck, and attempt racecheck.
