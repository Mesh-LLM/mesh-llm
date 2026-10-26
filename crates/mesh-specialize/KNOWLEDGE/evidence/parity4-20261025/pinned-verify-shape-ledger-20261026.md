# Current pinned verify projection shapes

Source assessment only, not numerical or performance qualification. NInfer source
was read from the retained `ninfer-pinned-interface` copy at verified checkout
`2c94555b8a74c3feff25df8a50b767c22961e559`. Paths beginning `N/` below resolve
under that copy's `src/ops/`; Rust paths resolve under `src/kernels/` unless
otherwise stated. The parent finished this bounded ledger after the assigned
worker reached a provider limit without returning a file.

T means active token rows at concurrency one. Joined weight N is not the Rust
split-output N; treating the two as identical obscures both launch count and
epilogue differences. A16 rows below describe that policy explicitly; permitting
A4/A8 may change the route at T5. No policy is inferred merely from weight dtype.

| Semantic projection, logical N/K | Pinned T1 | Pinned T2 | Pinned T3 | Pinned T4 | Pinned T5 | Current Rust mechanism and gap |
| --- | --- | --- | --- | --- | --- | --- |
| GDN joined QKV/Z, 16384/5120, split 10240+6144 | Fused GEMV/convolution | Exact-token shared-phase FP8 SIMT fused convolution | Same at T3 | Materialized shared-phase SIMT capacity4, then convolution | Materialized sliced-K, four warps/capacity16/seven resident CTAs, then convolution | Ordinary M1 fused; default verify splits projections, uses SIMT at T2..4 and older sliced-K at T5. Opt-in `ninfer-t16` implements the current T5 family but prior paired result was negative. Canonical uses ordinary-arithmetic token rows instead. Fused T2/T3 FP32-window technique remains distinct and unqualified. |
| Attention joined Q/gate/K/V, 14336/5120, segments 6144+1024+6144+1024 | Segmented GEMV | Sliced-K capacity16/four warps/one stage | Same | Same | Same | Rust splits Q/gate into N12288 and K,V into N1024; its default verify uses token-packed SIMT at T2 and shared-phase SIMT T3..4, then a different sliced family T5. Older comments describing exact-token reference SIMT do not establish the current pinned path. |
| GDN A/B control, two48/5120 BF16 matrices | Fused norm/control SIMT tile1/512threads | Tile1/512threads | Tile2/512threads | Same | Same | Rust fused norm/gating is selected for verify; fallback separate BF16 projections are not the pinned fused operation. Bare control without norm independently chooses GEMV at T1 and SmallSplit T2..8; it must not be substituted for the fused-norm call. |
| GDN/attention output, 5120/6144 FP8 plus residual | GEMV add | Token-packed one-row-per-warp SIMT exactT2 | Same exactT3 | Same exactT4 | Sliced-K capacity16/eight warps/two stages | Rust default verify SIMT T2..4 and sliced T5 broadly follows this family; canonical token-row add deliberately preserves ordinary arithmetic instead. Actual fused epilogue and resource/runtime evidence are still required. |
| FP8 MLP joined gate/up, 34816/5120, activation N17408 | Token-packed SIMT capacity4 fused SwiGLU | Same | Same | Same | A16Only: sliced capacity8/four warps/one stage; AllowA8: A8 | Rust default fused verify SwiGLU serves T2..5 through its private epilogue kernel; separate projection fallback is not the fused operation. Canonical declines that epilogue and retains ordinary arithmetic. Current pinned AllowA8 threshold is5, not historical3. |
| NVFP4 MLP joined gate/up, 34816/5120, activation N17408 | Fused GEMV | Shared-phase SIMT capacity2 | Sliced capacity8/eight warps/two stages | Same | A16Only/AllowA8: sliced; AllowA4: fused A4 | Rust default verify uses sliced NVFP4 SwiGLU T2..5, so T2 differs. Canonical shared and token-row kernels preserve ordinary arithmetic; their local exactness is not pinned numerical equivalence. |
| FP8 MLP down, 5120/17408 plus residual | GEMV add | Sliced capacity8/eight warps/two stages | Same | Same | Same | Rust generic verify selector still advertises one-row-per-warp SIMT T2..4, then sliced T5. That historic selector comment is not current pinned dispatch. Compare actual epilogue admissions and model counters before choosing a change. |
| NVFP4 MLP down, 5120/17408 plus residual | GEMV with staged raw scales | Exact-token token-packed SIMT T2 | Exact-token SIMT T3 | Exact-token SIMT T4 | Exact-token SIMT T5 | Rust default fused verify down uses its sliced family, with optional exact v2; canonical shared-down instead shares weights across independent ordinary token rows. Exact ordinary identity and the observed canonical-control gain do not prove current pinned schedule parity. |
| Full output head, 248320/5120 FP8 | Sliced capacity8/16warps | Same | Same | Same | Same | Rust batched head uses the same stated family and keeps per-token columns independent. Actual proposal head/domain, numeric equality and matched timing remain separate gates. |

## Decisive source anchors

- GDN route admission: `N/linear_attention/gated_delta_net/input_conv/plan.cpp:7-37`
  admits fused FP8 convolution only for one batch row and T<=3. Its
  `fp8/convolution.cu:30-42,92-128` contains exact-token T2/T3 launchers and the
  decode GEMV. `fp8/projection_a16.cu:39-68` selects SIMT4 then sliced16.
- The actual segmented fallback independently agrees:
  `N/linear/split/fp8/shapes/n16384_k5120/a16.cu:51-80`. The generic
  projection table alone is not the fused-convolution dispatch.
- Attention segmented output:
  `N/linear/split/fp8/shapes/n14336_k5120/a16.cu:15-41,72-82`.
  This owner has no T2..4 exact-token SIMT branch.
- Fused GDN normalization/control:
  `N/linear_attention/gated_delta_net/control/plan.cpp:80-95` and
  `control/bf16/n96_k5120.cu:57-82`. The model calls it before input projection
  in `src/models/qwen3_5/execution/text.cpp:201-206`.
- FP8 residual output: `N/linear/add/fp8/shapes/n5120_k6144.cu:9-32` and
  `n5120_k17408.cu:9-19`; the latter has no SIMT T2..4 route.
- FP8 fused SwiGLU: `N/linear/swiglu/fp8/shapes/n34816_k5120/a16.cu:21-55`
  and `dispatch.cpp:21-33,49-57`; A8 starts at5 when allowed.
- NVFP4 fused SwiGLU: `N/linear/swiglu/nvfp4/shapes/n34816_k5120/a16.cu:18-43`
  and `dispatch.cpp:25-41`; A4 starts above4 when allowed.
- NVFP4 residual down: `N/linear/add/nvfp4/shapes/n5120_k17408.cu:9-40`.
- Full head: `N/linear/projection/fp8/shapes/n248320_k5120.cu:9-23`.
- Rust baseline admissions: `cuda/stream_forward/verify_schedule.rs:154-193,228-278`.
  Fused epilogue selection is owned by `verify_schedule/epilogues.rs:148-202`;
  current GDN T5 override by `verify_schedule/gdn_projection.rs`.
  Canonical dispatch is owned by `stream_forward/canonical_target.rs` and its
  `mlp.rs`, not by these baseline schedule names.

## Evidence and next bounded gap

The retained individual shared-operator proofs and combined seven-pair receipts
show exact ordinary-token-row output/acceptance and a gain against the canonical
control. The complete combined boundary matrix, quality and full-stack safety
are still pending. They do not compare these pinned CUDA schedules or turn a
source mapping into equal/superior technique coverage. Current default
ordinary/speculative divergence also remains an independent numerical failure.

Prioritize actual FP8 MLP down T2..4 attribution against the current sliced
reference family before changing code: it is a concrete mismatch at K17408,
not a speculative barrier hypothesis. Use current tool/PTX/JIT resources and
identical operands, independent numerical bounds, then model quality and exact
acceptance accounting. Retain the existing SIMT control. Do not switch defaults
or assume the reference-shaped kernel wins. The GDN T5 candidate already has a
negative measured result and should not be reproposed from its schedule name.

Unresolved scope: artifact-resolved A4/A8 policies for every target layer have
not been freshly enumerated here. Conditional T5 entries therefore retain both
policy branches rather than falsely declaring which one a binary executed.
No C++ code, build, GPU test or service change was made for this ledger.
