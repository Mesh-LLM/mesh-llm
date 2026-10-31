# Programmatic dependencies for the target verify forward

**Status 2026-10-31: DEFAULT `auto`** (unset `MESH_SPECIALIZE_PDL`; `off` is the control).
`auto` applies the verify scope only, and only where it is valid: compute capability
>= 9.0, CUDA driver API >= 12.3, `cuLaunchKernelEx` resolves, and the loaded PTX has
`griddepcontrol.wait` and `griddepcontrol.launch_dependents` in every verify entry.
Otherwise it stays off without an error. Explicit `verify`, `draft` and `all` stay
strict. The draft chain stays opt-in ([rejected](pdl-draft-20261030.md)). The execution
report's `pdl` object shows `selected` (`auto|off|draft|verify|all`),
`verify_scope_applied` and `draft_scope_applied`.

Qualification (`/data/parity4-evidence-20261025/pdlv2-20261031`, bundle
`e8d8d08e57` + pdlv combined patch, explicit `verify` vs `off`, MTP4 pg19-8k, 256
outputs, 7 alternating pairs per KV, graphs auto):

| KV | Wall ms/round off -> verify (medians) | Paired ratio median (range) | IDs, rounds, acceptance |
| --- | --- | --- | --- |
| BF16 | 17.017 -> 16.971 | 0.9973 (0.9964-0.9975) | identical 7/7 |
| FP8 | 16.801 -> 16.752 | 0.9972 (0.9704-0.9975; pair 0 is the 0.9704, the other six 0.9972-0.9975) | identical 7/7 |

Sanitizers (synccheck, filtered racecheck) under the `auto` default: pending,
`RT/inputs/pdlvsan-auto-run.sh`.

The original candidate description follows.

Candidate on HEAD `e8d8d08e57`, stacked on `.omo/notes/pdl2.patch` (draft candidate,
[pdl-draft-20261030.md](pdl-draft-20261030.md)); draft semantics are byte-identical to pdl2.
`MESH_SPECIALIZE_PDL=off|draft|verify|all`, process-fixed, default `off`.

- `verify`: launches of `kernels::pdl::VERIFY_ENTRIES` made while
  `StreamForward::execute` runs a `Head::EveryRow` forward get
  `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`. That covers eager verify
  launches and verify-graph capture (the captured node carries a programmatic edge).
  Replay of an executable captured without the attribute is unchanged. Draft graphs,
  decode graphs, prefill and every other forward never get it under `verify`.
- `all`: `draft` plus `verify`, plus the existing pdl.patch behavior for audited draft
  entries in any other capture.
- The scope is a `Cell<bool>` on the forward's owned `Stream`, set by an RAII guard;
  only `ActiveStream::launch_shared_pdl` reads it. Default-stream `Function::launch` and
  `launch_on_stream` never use `cuLaunchKernelEx`.
- With `verify|all`, module load also rejects PTX where any verify entry lacks the wait
  or the trigger. With `draft`, the check covers only the draft list, as in pdl.patch.

Device side: 40 verify entries (eager and `_position` graph forms), listed in
`kernels::pdl::VERIFY_ENTRIES` and in the asm inventory. Each entry's first statement is
`griddepcontrol.wait` and its last is `griddepcontrol.launch_dependents`, so no global
read or write precedes the wait, and every store precedes the trigger. The trigger is
not a publication fence: the dependent wait returns only after every prerequisite grid
has completed and flushed memory, so arithmetic and memory contents are unchanged. Early
return paths exit without the explicit trigger, and grid exit triggers implicitly.
Weight prefetch before the wait was not attempted for verify GEMVs. The win claimed
here is launch/prologue overlap only.

NInfer reference (`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, `2c94555b`):
`src/core/pdl.cuh` wraps `cudaLaunchKernelEx` with
`cudaLaunchAttributeProgrammaticStreamSerialization`, plus
`cudaGridDependencySynchronize` and `cudaTriggerProgrammaticLaunchCompletion`. It is used
only by Q4/Q5/Q8 SIMT/GEMV kernels and MoE routing. On this model (Qwen3.5 27B NVFP4),
the users are the Q4/Q5 GDN input-convolution split
(`ops/linear_attention/gated_delta_net/input_conv/q4_q5/convolution.cu:160-191`,
`projection_independent.cu:146-160`) and `linear/split/q4_q5/.../small.cu:203-216`. These
are Q4/Q5 weight paths that the NVFP4 checkpoint's FP8/NVFP4 verify projections do not
take. NInfer's FP8, NVFP4, norm, GDN-recurrence and attention verify kernels launch
with `<<<>>>` and no PDL. NInfer's verify graph therefore has no programmatic edges, and
its 0.168 us mean intra-graph node gap (ours 0.193) is achieved without PDL.

Measured opportunity (`reattr-head-e7f863fe14-20261030`): intra-graph node gaps
0.137/0.123 ms/round (BF16/FP8), about 710 nodes per verify graph, versus NInfer
0.112. PDL can hide launch latency only up to that gap plus prologue time, so expect
<= 0.03-0.05 ms/round on verify. The larger levers are the 0.135 ms/round
proposal-to-verify graph boundary and the 9.2k eager draft launches; see
`.omo/notes/pdlv.md`.

Status: EXACT candidate. The helper ran no GPU work. Compiler/resource gates are in
`.omo/notes/pdlv.md`; qualification is parent-only `.omo/notes/pdlv-run.sh`. No speedup
is claimed.
