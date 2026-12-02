# NInfer transfer guide

Replay the experiment as a standalone Rust inference engine first. Keep the model format, CUDA driver code, CPU oracles, and Rust-to-PTX build together. Reintroduce Mesh serving only through a separate inference plugin once the standalone engine passes its own token and state checks.

This guide covers `bd5514dd8..4b7288a10`, 1,256 commits including merges. The replay target is the pinned `origin/main` commit `b7d27da91` (2026-12-01), 692 commits after the common base. All source observations refer to one of those pins. Measurements are historical receipts, not results rerun for this guide. [the speed campaign record](KNOWLEDGE/speed-campaign-20261130.md) records the speed campaign after the historical pin; the default at `4b7288a10` can differ from the campaign's final decision.

## Replay targets

As of 2026-12-02 the replay lands in two repositories:

- **Engine:** `/Users/ndizazzo/dev/mesh/skippy` (`git@github.com:Mesh-LLM/skippy.git`, `main` at `87bee448`). The engine moved there, so `crates/mesh-specialize` and its `kernels/nvptx` device build replay into that workspace. The old in-tree runtime crates this branch edited (`mesh-llm-native-runtime`, `mesh-llm-hardware-profile`, `mesh-llm-runtime-install`) live there now as `skippy-native-runtime`, `skippy-hardware-profile` and related `skippy-*` crates. The drift table below was measured against `mesh-llm` only: re-check piece 02 and the workspace plumbing against `skippy` first.
- **Mesh:** `/Users/ndizazzo/dev/mesh/mesh-llm` (`git@github.com:Mesh-LLM/mesh-llm.git`, `main` at `b7d27da912`, the same commit as the drift table's pin). Only the serving adapter lands here, through the plugin boundaries named below.

## Keep until the replay is complete

Nothing below is needed for the code itself. Each item proves that a replayed piece is complete or reproduces its measured gain. Remove it only after the last piece is replayed and checked.

| Item | Where | Why it stays |
| --- | --- | --- |
| This branch, `ninfer/transfer` | worktree `/Users/ndizazzo/dev/worktrees/ninfer-speed-gap` (not pushed) | The source of every piece. |
| Snapshot ref `refs/backup/ninfer-speed-gap-20261202` | same repository; commit `929063d3`, tree `6f11dc5b` | Proves the 13 speed commits add up to the campaign's final candidate. |
| Campaign notes | `/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime/.omo/notes/ninfer-speed-20261130/` | The original campaign record and `patches/`: the FP8 scale-rounding, host-overhead and cross-prompt reuse patches, which are not in any commit. (The FP16 V round-mode patch there is now part of commit `beb9afd17`.) |
| Snapshot ref `refs/backup/issue-1393-wip-20261202` | same repository; commit `d97e1bf3`, tree `3e6a362a` | The uncommitted `codex/issue-1393-feasibility` work exactly as it was, before it was committed here as `beb9afd17`. |
| Candidate build | Carrack `/home/ndizazzo/ninfer-speed-20261130/ports-10/followups2/frozen` and `frozen.sha256` (xtask `66ed6c2e`, PTX `2746d29d`) | Same-GPU reference for a replayed piece's timing and output. |
| Benchmark suite | Carrack `.../suite/` | The 13-prompt suite, its run commands and baseline receipts. |
| NInfer comparison builds | Carrack `.../ninfer-latest/` and the pin paths named in `suite/*/raw/*.command` | The baselines every speed number is measured against. |
| Build tooling and drivers | Carrack `.../e2e-1/tooling` and `.../lead-drivers/` | The pinned toolchain wrappers and the benchmark driver scripts. |
| Cross-prompt reuse check | Carrack `.../ports-9/gdn-state-writes/resume/` (`cross-reuse.sh` and its patch) | The one correctness check still owed for session reuse with the GDN state banks. |

`carrack-llm.service` on Carrack stays stopped; restarting it is a separate decision. Carrack runs are coordinated through the board in `/home/ndizazzo/.local/state/carrack-coordination/`: post a request there before using the GPU.

## Where the code belongs

> **Superseded 2026-12-02:** the engine replays into Skippy (see [Replay targets](#replay-targets) and `NINFER-CONTINUATION.md` in the Skippy checkout). The paragraphs below describe the earlier separate-workspace plan; treat its plugin-endpoint route as the fallback only.

Use a separate backend/plugin workspace with `crates/mesh-specialize` as the engine and its existing nested `kernels/nvptx` workspace as the device build. Put the necessary `xtask specialize` commands in a small companion tool there. Keep `.mspec`/native-v3 semantics and selected-device admission local to the engine. This preserves the useful source boundary and avoids a dependency from the Mesh host to the CUDA driver.

At `b7d27da91`, Mesh product code lives under `mesh/`; root `AGENTS.md` says GPU runtime builds belong outside that product tree and root automation no longer uses `tools/xtask`. `Cargo.toml` pins the external Skippy crates to `=0.80.6`. Mesh uses those for Skippy, and already has plugin endpoint discovery and routing under `mesh/crates/mesh-llm-host-runtime/src/plugin/inference_routing.rs`, request forwarding under `mesh/crates/mesh-llm-host-runtime/src/network/openai/response/external_endpoint.rs`, and plugin endpoint readiness under `mesh/crates/mesh-llm-host-runtime/src/system/native_runtime_requirement.rs`. `scripts/plugin-only-endpoint-smoke.cjs` exercises the plugin-only shape. Use those boundaries for a future adapter; don't advertise the backend as a Skippy package or bring back the old native-runtime catalog changes to make the adapter load.

**How to use the pieces.** The commit index below assigns each commit a primary home, but mixed commits can carry parts of several capabilities. Named commits are anchors; reconstruct selected paths and hunks at the pin, then add their registrations, selection logic, and tests. Don't cherry-pick a bounding interval: most families interleave. "Default-on" means after starting the relevant specialized route on admitted hardware and shapes, not a default Mesh backend. In the piece notes, environment names are suffixes of `MESH_SPECIALIZE_`; evidence names are relative to `crates/mesh-specialize/KNOWLEDGE/findings/` unless otherwise indicated.

## Pieces and replay order

### 01. Host tools, CPU oracles, and PTX bootstrap

Build a standalone host tool and a driver-loadable module for the RTX 50-series slice. Keep the independent CPU oracles and optional cuBLAS validator so the first kernel can be checked without loading a model.

- Anchors: `84b7bdef1` (baseline harness and Rust PTX), `d24e72ed8` (workspace and independent NVFP4 qualification), `bc27a6722` (separate cuBLAS executable), `1141623b7` (loader split). Code: `Cargo.toml`, `kernels/nvptx/{Cargo.toml,probes.rs}`, `src/kernels/{cuda.rs,cuda/,ptx_diagnostics.rs,ptx_launch_bounds/}`, `reference/`, and `validation/`.
- Outside: workspace, recipes, router/probes, CI bookkeeping, and source-scope edits in the integration tables. Default-on for the standalone baseline driver path; `validation` is an opt-in Cargo feature, and no runtime selector is needed for the single operator smoke.
- **Adapt; no prerequisite.** Reuse kernel source and CPU fixtures, rebuild the host manifest/tool entry, and run PTX load plus NVFP4/RMSNorm oracle parity. See `baseline-harness.md`, `instruction-qualification.md`, and `cuda-library-reference.md`.

### 02. Exact artifact identity and selected-device admission

Bind a package to the exact `(model_id, weights_id)` pair and require the selected CUDA device to satisfy architecture, driver API, and memory bounds. The historical catalog code is useful as a policy reference, and the standalone loader only needs its identity and admission invariants.

- Anchors: `d7543d9e3` (exact identity), `2f97fff2f` (driver-only selected device), `8ae2b0638` (0.77.0 dependency). Code: `src/artifact/{identity,model_source,schema}.rs`; outside: `tools/xtask/src/specialize/admission.rs` and the native runtime and fixture paths below.
- **Redesign catalog integration; adapt local types after 01.** No experiment env toggle. Empty `serves` retains general resolution; nonempty `serves` requires an exact requested identity; driver-only is opt-in artifact metadata and fails closed without selected-device evidence. Existing host startup isn't wired to run the specialized engine. Start with matching, mismatch, missing-device, and low-memory tests; see `model-identity-selection.md` and `src/cuda_admission.rs` tests in the old runtime crate. If the backend later needs Mesh admission, register the plugin model only after those checks pass.

### 03. Model container and native bundle intake

Read or write a verified `.mspec` tensor directory and import the pinned Qwen checkpoint. Load the pinned NInfer v3 bundle directly and validate the layout, component identity, and draft tensor views before device upload.

- Anchors: `76e79007f` (container reader/writer), `684dfa88b` (checkpoint import), `17db85402` (direct native artifact). Code: `src/{artifact,checkpoint}/`, `src/packages/qwen3_8_27b/`, and `validation/scripts/{export_ninfer_bundle,verify_native_views}.py`. Outside: lockfile, dispatcher, and checkpoint/bundle/inspection tooling.
- **Adapt after 01–02.** Default validation for the chosen input, with native bundle intake an explicit command/input choice; no format env selector. Reuse the small header/pin fixtures and run reader/writer corruption, descriptor and digest tests before uploading weights. See `mspec-format.md`, `checkpoint-intake.md`, `ninfer-import-contract.md`, and `native-mtp-views.md`.

### 04. Resident Qwen engine and ordinary stream generation

Keep weights and state resident and execute embedding, alternating GDN/attention blocks, MLPs, and head in stream order. Expose deterministic ordinary generation and teacher scoring so later speculation, memory, and kernel changes have a baseline.

- Anchors: `7d86be931` (resident weights/state), `ed0bb713e` (decoder and scalar oracle), `eb9694419` (stream and teacher scoring), `fff107773` (default NInfer stream decode), `a34a75c43` (2,048-row ceiling). Code: `src/engine/`, `src/packages/qwen3_8_27b/`, `src/kernels/cuda/{resident_model*,stream_forward*}`, and Qwen references in `reference/`. Outside: `entry.rs`, `model.rs`, `stream_check.rs`, `model_bench.rs`, `model_score.rs`, and their dispatcher arms.
- **Adapt after 01–03.** In the stream benchmark `EXECUTION` defaults to `stream`; the stable comparison uses it explicitly. `SPECULATION` defaults off, `KV_DTYPE` defaults `bf16`, and the stream row ceiling is 2,048. Start with one layer versus its CPU reference, then ordinary MTP0 prefill plus decode, teacher score, and repeat-request independence. See `persistent-residency.md`, `full-attention-layer.md`, `gdn-output.md`, and `decode-scorer-qualification.md`. The first real model slice needs the baseline GDN, BF16 attention, and projection entries from 07, 10, 13, and 15; move only those entries and their host dispatch initially.

### 07. GDN recurrence, record/fold, and chunk prefill

Carry convolution and recurrent state across forward calls and materialize enough state to publish the accepted prefix on speculative rejection. Replace the basic recurrence with qualified NInfer schedule, chunk preparation, fused Q/K norm, and v2 record/fold paths.

- Anchors: `2504fb163` (GDN projections), `334cf03b0` (record and fold rollback), `d88228aab` (NInfer chunked prefill), `b1cb7b9d7` (v2 launches), `0f35b487b` (stage-three default flip). Code: `kernels/nvptx/{gdn_*,causal_conv4*}.rs`, `src/kernels/{gdn_*,cuda/stream_forward/gdn_record/}`, and GDN CPU references. Outside: entry/probe dispatch and stream verification reports.
- **Adapt with 04 for ordinary, before 06 for record/fold.** `GDN_PREFILL_SCHEDULE=ninfer`, `GDN_PREFILL_FUSED=on`, `GDN_FUSED_RECORD=on`, and batched `GDN_FOLD` are default. `GDN_VERIFY_V2` defaults on with the NInfer SiLU route. The ordinary-exact GDN alternatives are opt-ins (14); the alternate-state bank is later work. Verify plain and chunked state, every acceptance depth including zero, partial fold, and recovery. See `gdn-recurrence.md`, `gdn-fold-batched-20261013.md`, `gdn-verify-v2-20261024.md`, and `stage3-default-promotion-20261025.md`.

### 10. BF16 attention, Q/K prep, reduction, and layout

Implement causal prefill and split decode/verify attention on BF16 KV, with RoPE, Q/K normalization, and partial reduction. Replay tiled/pipelined prefill and fine-split/grouped verify only with their schedule and storage guards.

- Anchors: `8e47c91d9` (prompt attention and fused FP8 residual), `9843f3c79` (tiled prompt), `41d4e0485` (BF16 decode v2), `b54df9a4a` (fused prep), `88e269f4e` (grouped verify MMA), `430cd7a7e` (reduce v2 default). Code: `kernels/nvptx/{attention_*,attn_prep_fused}.rs`, `src/kernels/{decode_attention_plan,verify_attention_mma,verify_attention_qcache}.rs`, and attention dispatch under `src/kernels/cuda/stream_forward/`. Outside: attention probes in `entry.rs`, resident and verify command dispatch.
- **Adapt with 04; before 06 and 08–09.** Default-on: tiled/pipelined prompt, `ATTN_PREP_FUSED=on`, `ATTN_PREP_QK=v1`, `ATTENTION_REDUCE=v2`, fine verify v2, `VERIFY_ATTENTION_MMA=auto` on admitted BF16 routes. `PROMPT_ATTENTION_RAW=off`; `ATTENTION_PREFILL_SLICED` retention and query-cache candidates remain opt-in. Validate partials and outputs across prompt sizes, split count, and verify rows, then compare tokens. See `prompt-attention-tiled-20261015.md`, `attn-prep-fused-20261024.md`, `attention-verify-qcache-first-batch.md`, and `prefill-mtp0-wave1-20261114.md`.

### 13. FP8 and NVFP4 decode/verify projections

Use fast row-specialized kernels for the decode head, residual projections, and MLPs. Retain per-row or ordinary references so shared inputs, packed layouts, and small verify batches can be checked independently of a model run.

- Anchors: `d936db12e` (dynamic FP8 projections), `bd67b0180` (small-T A16 verify), `5a471fde5` (MMA head and A16 SwiGLU), `e735f7023` (static-K FP8 add), `d11905f88` (A16 NVFP4 down), `40c494c4b` (five-row FP8 segments). Code: `kernels/nvptx/{fp8_a16*,a16_verify*,nvfp4_decode*,nvfp4_swiglu_a16,nvfp4_a16_linear_add}.rs`, `src/kernels/{fp8_decode_schedule,nvfp4_decode_schedule,verify_fiverow_projection,verify_epilogues,verify_down_v2}.rs`, and stream projection dispatch. Outside: `nvfp4_a16_down.rs`, `nvfp4_prmt.rs`, `target_batch_decode.rs`, and shared probe/verify dispatch.
- **Adapt with 04, then 06.** `DECODE_FP8_PAIR`, `VERIFY_FP8_PAIR`, and `FIVEROW_PROJ` default on; `DECODE_SILU=ninfer`. Fast verify enables `VERIFY_DOWN_ADD`, `VERIFY_FP8_SWIGLU`, and the v2 NVFP4 verify down schedule where admitted; baseline disables the gated epilogues. `NVFP4_DOWN_DECODE` defaults to A16 add; candidate codegen alternatives are outside the default route. Test isolated matrices plus logits/IDs for one and five rows. See `ninfer-decode-ports-20261003.md`, `fp8-add-static-k-20261013.md`, `fiverow-projection-20261030.md`, and `nvfp4-verify-down-v2-20261024.md`.

### 15. Prefill dispatch, residual/norm, and activation quantization

Bound prompt chunks and route row-count ranges to different kernel families. Fuse residual, normalization, embedding, and activation preparation where the qualified route permits it, while preserving the layout expected by both projection families.

- Anchors: `ce1ef0d83` (row-oriented small kernels), `52e6c51b3` (residual/embedding norm), `ddf91df6d` (fused norm/quantize), `63618a56e` (wave-one controls), `430cd7a7e` (packed quantize promotion). Code: `src/kernels/cuda/stream_forward/{prefill_dispatch_table*,residual_fold*}`, `src/kernels/prefill_*`, `kernels/nvptx/{prefill_fused_quant,prefill_small_ops,norm_prefill,nvfp4_quantize*,fp8_quantize*}.rs`. Outside: probe and `prefill_boundary_check.rs`, including short-chunk checks.
- **Adapt with 04; before 11–12.** `PREFILL_DISPATCH` unset uses compiled shape bounds, normally 9–2,048 rows for the prefill family; projections have role-specific floors. `PREFILL_SMALL_KERNELS`, `PREFILL_RESIDUAL_NORM`, `PREFILL_FUSED_QUANT`, `PREFILL_FUSED_QUANT_PACKED`, and `NVFP4_QUANTIZE_PACKED` default on in their admitted routes. `PREFILL_FP8_QUANTIZE=exact`; reciprocal and launch-bound probes are opt-in. `PREFILL_RESIDUAL_FOLD` is rejected as a default and remains present/off. Cover row boundaries, poison outputs, residual rounding, and packed scale order. See `prefill-small-kernels-20261023.md`, `prefill-fused-quant-packed-20261107.md`, `prefill-mtp0-wave1-20261114.md`, and campaign record §§6, 16–19.

### 05. Native MTP weights, draft forward, and prompt K/V

Read the native draft head and run its Q4/Q8 projections, FC, wide norms, and attention. Prefill draft K/V in bounded batches so recursive generation can start with the correct cursor without the full draft forward on each prompt row.

- Anchors: `3a0695f91` (Q8/Q4 split planes), `73a24f925` (Q8 GPU check), `ae4ac129a` (batched prefill), `1f9d819ef` (KV-only by default), `2094d8069` (FC MMA), `5e8239266` (fused route compatibility). Code: `src/packages/qwen3_8_27b/native_mtp*`, `src/kernels/cuda/resident_native_mtp*`, `src/kernels/{mtp_q8_prefill_schedule,mtp_ops}.rs`, and `kernels/nvptx/native_mtp_*`. Outside: `native_mtp_*.rs`, `mtp.rs`, `mtp_draft_prefill_{fused,wide}.rs`, and probe dispatch.
- **Adapt after 03–04, 07, and 10.** `MTP_DRAFT_PREFILL=batched`, `MTP_DRAFT_PREFILL_KV=on`, `MTP_DRAFT_PREFILL_ROWS=2048`, `MTP_Q8_FC_PREFILL=mma`, `MTP_Q8_KV_PREFILL=window`, `MTP_TEACHER_ROWS=batched`; wide Q8 override, fused target/draft prefill, and chunk-head route stay off at the pin. Run Q4/Q8 view and projection oracles, stem/residency checks, and serial versus batched draft cache comparison. See `native-mtp-q8-fc-qualification.md`, `draft-prefill-kv-only-20261013.md`, `mtp-fc-mma-20261030.md`, and campaign record §12 for the later MMA K/V default.

### 06. Speculative rounds, graphs, and device handoff

Verify multi-token proposals, recover state on rejection, and publish the accepted tokens in order. Move proposal selection and token plumbing onto the device, then add graph execution and programmatic dependencies one at a time.

- Anchors: `3b735cf41` (resident qualification), `086b479aa` (multi-row check and snapshot), `b7f449514` (stream native MTP), `7efe92ff9` (device tokens), `1975fab37` (draft graph), `a8f0018ee` (device proposals), `a774762e8` (verify PDL). Code: `src/packages/qwen3_8_27b/stream_speculation*`, `src/kernels/{stream_verify_check/,pdl,device_proposal}.rs`, `src/kernels/cuda/{resident_speculation*,stream_forward/*graph*}`, and `kernels/nvptx/{mtp_round_control,native_mtp_proposal_token,grid_dependency}.rs`. Outside: `stream_speculation.rs`, `stream_verify_check.rs`, `mtp_draft_graph.rs`, `model_bench.rs`, and dispatcher arms.
- **Adapt after 04–05, 07, 10, and 13.** Ordinary CLI bench defaults `SPECULATION=off`; use `mtp4` for the campaign and set EOS policy explicitly when comparing. `DECODE_GRAPH` and `VERIFY_GRAPH` use auto; verify auto admits qualified shapes, ordinary decode replay uses the whole-token graph where eligible. Device token/proposal paths are default where admitted (`MTP_DEVICE_TOKENS=on`, `MTP_PROPOSAL_SELECT=device`, `DEVICE_PROPOSAL` auto); `PDL` unset is verify auto, draft PDL is rejected as a default. `MTP_DRAFT_GRAPH` remains off. Check accept-all, reject-first, partial reject, EOS, exact cursor and committed bytes, then graph/eager A/B. See `stream-native-mtp-speculation.md`, `mtp-draft-graph-events-20261023.md`, `device-proposal-20261031.md`, `pdl-verify-20261030.md`, and `pdl-draft-20261030.md`.

### 09. FP8 KV, direct attention, and split-loop candidates

Add BF16-to-FP8 codec, scaling/status and direct readers alongside the BF16 control. Qualify grouped FP8 prefill/verify and draft cache together because the selectors change several reader/writer pairs.

- Anchors: `a9bb40d6c` (codec and graph candidates), `927bf293e` (grouped attention), `7519f1c7f` (prompt v3), `18daa3252` (verify v2), `0f35b487b` (default promotion), `dce42e16d` (split loop), `20d9fb0e0` (draft warp-query). Code: `src/kernels/{kv_dtype/,kv_fp8_*,mtp_draft_fp8_kv,prefill_attn_split_loop,prefill_attn_vector_io}.rs`, `src/kernels/cuda/stream_forward/kv_fp8*`, `kernels/nvptx/{kv_fp8*,attention_prompt_fp8*,attention_split_fp8*}.rs`. Outside: shared `probe.rs`/dispatcher, draft checks, and bench/parity tooling.
- **Adapt after 06 and 10.** `KV_DTYPE=bf16`; FP8 is an opt-in storage mode. Inside FP8, `KV_FP8_DIRECT=on`, grouped/MMA/fine-v2 follow the promoted shape and parent rules, `KV_FP8_VERIFY_VECTOR` follows v2, prompt v3 follows prompt MMA, and `MTP_DRAFT_FP8_KV` is on with FP8 target/split-decode. Hardware decode, alternate direct prompt, prompt v2, `PREFILL_ATTN_SPLIT_LOOP`, and `MTP_FP8_WARP_QUERY` default off at the pin; `PREFILL_ATTN_VECTOR_IO` is automatic on the qualifying v3 producer. Run codec and status checks, validate per split and partial/merge, then compare quality and same-input scaling in both KV modes. See `stage3-default-promotion-20261025.md`, `kv-fp8-verify-v2-20261024.md`, `fp8-draft-kv-vs-bf16-attention-20261031.md`, `prompt-attn-split-loop-20261105.md`, and campaign record §§14–18, 25, 28.

### 11. FP8 prefill GEMM and SwiGLU

Replace reference GEMMs with tiled/block-scaled A8 paths, pair projections where they share inputs, and choose a tail split for the final wave. Use specialized SwiGLU and sliced-K entries only for the row ranges and operand layouts they were checked against.

- Anchors: `831518b22` (A8 SwiGLU), `851f33f5b` (TMA prefill), `b01b05708` (tail split-K), `1e9a90fd2` (small row sliced-K), `40bf99b26` (Bulk TMA SwiGLU), `4695d9d59` (producer warp), `258284a87` (mainloop hint). Code: `kernels/nvptx/{fp8_a8*,fp8_gemm_tail*,fp8_native_prefill}.rs`, `src/kernels/fp8_gemm_tail*`, `src/kernels/cuda/stream_forward/{fp8_prefill*,fp8_swiglu_prefill*}`. Outside: `probe.rs`, `model_profile.rs`, dispatcher, and PTX recipe.
- **Adapt after 13 and 15.** Pinned defaults are `FP8_PREFILL_SCHEDULE=ninfer`, `FP8_MMA=mxf8f6f4`, `FP8_PREFILL_TMA_SCHEDULE=tma`, `FP8_PREFILL_TMA_TILE=t64r128`, `FP8_PREFILL_PAIR=on`, and `FP8_PREFILL_LARGE=t128r256` with `FP8_PREFILL_LARGE_ROWS=512` where eligible. `FP8_PREFILL_SLICED` and `FP8_GEMM_TAIL` default on; tail selection is separate from the off-by-default `FP8_PREFILL_SPLITK` candidate. `FP8_SWIGLU_TMA=bulk` and `FP8_PREFILL_MAINLOOP=on`, with its hint following it. Triple, pair wait-hint, and experimental SwiGLU producer are kept off. Check the raw-plane/no-raw and split reductions, then timing and quality by row count. See `fp8-a8-prefill-port.md`, `fp8-prefill-pair-20261012.md`, `fp8-gemm-tail-20261024.md`, `fp8-prefill-sliced-design-20261102.md`, and `prefill-wave2-20261114.md`.

### 12. NVFP4 prefill gate/up and down tiles

Use NInfer-shaped A4 MMA and fused gate/up/SwiGLU, with a separate down projection that adds the residual. Select the tile by token count and weight layout, and retain the tested small/t128/K256 routes before considering the unqualified variants.

- Anchors: `2a19fd1a6` (A4 SwiGLU), `8c797420a` (A4 down/add), `0e47d888a` (default TMA), `e5948b51d` (t128ldm), `35dd277ec` (K256 down), `f93374cf2` (K256 gate/up), `d8cabd381` (r128 16-warp), `f54d74022` (warp-specialized opt-in). Code: `kernels/nvptx/{nvfp4_a4*,nvfp4_quantize*,nvfp4_prefill*}.rs`, `src/kernels/{nvfp4_mlp_schedule,nvfp4_layout,nvfp4_swiglu_schedule}.rs`, and stream prefill NVFP4 dispatch. Outside: `just/specialize.just` entry limits and `probe.rs`/dispatch.
- **Adapt after 13 and 15.** Qualified TMA/LDM and small K256/r128 routes default on at admitted widths (`NVFP4_TMA_LDM`, `NVFP4_SMALL_LDM`, `NVFP4_SMALL_K256`, `NVFP4_SWIGLU_T128_LDM`); TMA down eligibility differs from gate/up. `NVFP4_TMA_WS` and wait hint are rejected as defaults, kept off; operand-hoisted and static-K candidates remain off. Check row turnover and exact scale layout, sanitize shared-memory transitions, and time down and gate/up separately. See `nvfp4-a4-prefill-port.md`, `nvfp4-small-k256-20261102.md`, `nvfp4-swiglu-r128-w16-design-20261102.md`, `prefill-wave2-20261114.md`, and campaign record §§20–21, 26.

### 14. Ordinary-exact verification cross-check

Offer an independent verify route with canonical GDN and exact ordinary projections/attention as a correctness witness. Share only those operations proven to reproduce the ordinary rows without changing the fast NInfer-style default.

- Anchors: `20ace0486` (canonical convolution), `df2429150` (C1-qualified policy and pending budget), `842d98083` and `1799fdf45` (shared children), `026773544` (fast default restored). Code: `src/kernels/{canonical_target/,canonical_*,verify_gdn*}`, `reference/canonical_*`, `kernels/nvptx/ordinary_mma.rs`, and stream verify dispatch. Outside: dispatcher, stream check/verify, and parity coverage.
- **Adapt after 06–07, 09–10, and 13.** `CANONICAL_TARGET` is off. Set all four `GDN_CANONICAL_INPUT`, `GDN_CANONICAL_OUTPUT`, `GDN_VERIFY_MLP`, `GDN_VERIFY_ATTENTION` to `on` for ordinary-exact. The shared SwiGLU, down, FP8, and FP8-add children default on only under that policy; `VERIFY_SHARED_NVFP4_SPLIT` and `VERIFY_SHARED_ATTENTION` require explicit opt-in. Compare accepted boundary state, hidden rows, and logits under C1 before any timing. See `ordinary-verify-policy-evidence-20261102.md`, `ordinary-exact-shared-verify-20261113.md`, and `fast-verify-default-20261113.md`.

### 16. Memory lifetime, context storage, and reuse

Make GPU buffers, workspace leases, prefix checkpoints, and graph ownership obey request/session lifetimes. Add explicit paged budgets and session reuse only after a fresh-session baseline proves the release and reset semantics.

- Anchors: `a044f7ccd` (prefix ownership), `fb0de42e3` (workspace), `f482c45d9` (pool default), `ffa88e9e7` (device zero), `7bc02058f` (poison checks), `a96acf789` (selective zero). Code: `src/engine/{context_budget,prefix_cache,workspace,session}.rs`, `src/kernels/{session_zero,mtp_session_reuse}.rs`, `src/kernels/cuda/{driver_pool*,stream_forward/}`, and package request lifecycle. Outside: `mlp_workspace.rs`, `session_zero_model.rs`, `request_sequence.rs`, and parity memory accounting.
- **Adapt after 04 and 06.** `DEVICE_POOL=on`, `SESSION_ZERO=selective`, `CONTEXT_STORAGE=dense`, `PREFIX_CACHE` unset/off, `MTP_SESSION_REUSE=off`, and target VMM budget unset. Paged storage and retained sessions are opt-ins. Validate poisoned arenas, lease abort, prefix positive/negative tests, A/B/A, and mixed prompts and lengths before using reuse in serving. See `device-pool-default-20261012.md`, `prefix-attention-model-qualification.md`, `mtp-session-reuse-20261021.md`, and campaign record §§24–25, 27, 30–32.

### 17. Request boundaries, stochastic sampling, and lifecycle checks

Prove that completion, cancellation, and prefix retirement cannot publish partial results or leave device work live after buffers are released. Keep seeded stochastic sampling and event-backed pending execution separate from the original greedy loop until their receipts agree across boundaries.

- Anchors: `67439e65e` (every rejection boundary), `daebd843c` (event-backed eager pending), `b48287446` (external lifecycle observation), `0daf4c09b`/`5328362c9` (in-flight and queued prefix retirement), `ff4244439` (resource ledger). Code: `src/engine/sampling/`, `src/kernels/{prefill_boundary_check/,request_sequence,request_timing,sampling_request}.rs`, and CUDA boundary/receipt paths. Outside: `lifecycle_observation*`, `prefill_boundary_check.rs`, `observations.rs`, and `request_sequence.rs`.
- **Adapt after 06 and 16; redesign any public server cancellation mapping.** Ordinary sampling defaults to greedy/unset; `SAMPLING` is explicit and `SAMPLING_ROW_DUMP`, `LIFETIME_RECEIPT`, and boundary timing/replay are diagnostic opt-ins. Boundary executor controls belong to its diagnostic, not the serving default. Check event ordering, repeated/cancelled requests, resource ownership, queued prefix retirement, and seed/rejection behavior. See `pending-eager-cancellation-20261102.md`, `boundary-evidence-replay.md`, `native-diagnostic-supervision-20261102.md`, and `parity-observed-sampling-20261102.md`.

### 18. Parity, scoring, and reproducible benchmark receipts

Run matched NInfer and local requests serially, with pinned artifact/driver/build identity and the same timing rules. Store raw IDs, acceptance, score distribution, memory and history receipts so a reducer can support a promotion or rejection without relying on screenshots.

- Anchors: `1b0b34a75` (parity gate), `0d2a2cedc` (raw imports), `c8f995d94` (serial execution), `a7cc45432` (technique oracle plans), `2a4fbb807` (equal warmup), `1755012fc` (declared flags). Code: `src/engine/{logit_quality,teacher_scoring*}`, `src/kernels/{request_timing*,committed_output_timing}.rs`, and `validation/scripts/compare_scores.py`. Outside: `tools/xtask/src/specialize/{parity_contract/,parity_diagnostics/,model_bench.rs,model_score.rs,model_profile.rs,chunked_bench.rs,ninfer_*}`, plus dispatcher and manifest.
- **Adapt.** Seed the harness in 01 and replay each relevant witness alongside its feature. `BENCH_TIMING=raw-ids-v2` is explicitly selected by the parity runner; `BENCH_CLOCK_LEAD_US` and debug/trace/profile overrides are opt-in. Prefer paired same-input results; when arithmetic changes, run the overall, per-domain and >2-nat tail NLL gates and the 13-prompt suite. See `benchmark-semantic-gate-first-batch.md`, `parity-equal-warmup-20261107.md`, `parity-opt-in-flags-20261107.md`, and campaign record §§3–5, 7–9, 22–23. Time prefill and rounds separately from accepted tokens and teardown; keep BF16 and FP8 claims separate.

### 08. Strict FP16 V storage experiment

Write FP16 V once so BF16-KV prompt attention can skip the per-block conversion, and supply separate decode/verify readers. The committed strict append checks whether every V value is exactly representable and refuses the forward before publication otherwise.

- Commits: `f36aea861` (FP16 V prompt operator check), `f112b2f93` (strict cache), `4b7288a10` (resident-model startup compatibility). Code: `src/kernels/kv_v_format/`, `src/kernels/cuda/stream_forward/`, `kernels/nvptx/attention_v_fp16*`, and `reference/attention_v_fp16*`. Outside: probe/dispatcher check.
- **Adapt as a diagnostic after 10 and 06; rejected-but-present as a real prompt route.** `KV_V_FP16=off`, `on` is strict; `PROMPT_V_STORAGE=bf16` is the separate older operator/probe default. campaign record §13 records 0/13 real BF16 requests completed with strict on. The later scratch `round` arm (campaign record §17) cleared NLL and improved prefill but missed the round-time gate. Don't promote or make this a first-replay dependency. See `prefill-wave3-vf16-20261114.md`, and campaign record §§13, 15, 17.

## Workspace and build replay

Keep a written unset/explicit selector matrix beside each imported route. In particular, `VERIFY_SCHEDULE=ninfer`, `VERIFY_ATTENTION_SCHEDULE=fine`, and `VERIFY_ATTENTION_MAX_SPLITS=85` form the fast verify baseline; the decode partial defaults differ by storage (`v2` for BF16, `v1` for FP8). `MTP_OPS` auto enables wide norms and `MTP_ATTENTION` auto requires eligible BF16 V; `MTP_DEVICE_ROUND` is off and `MTP_RECOVERY=full-forward` is the older resident recovery default, distinct from native stream record/fold. `SPECULATION_STOP=none` is the unset policy. Process-cached selectors should be compared in fresh processes. For the rest of the shape-specific overrides and diagnostic flags, use the pinned declarations and `parse(None)` tests as the authority rather than copying historic run environments:

```sh
GIT_MASTER=1 git -C <repo> grep -n -E \
  'MESH_SPECIALIZE_[A-Z0-9_]+' 4b7288a10 -- \
  crates/mesh-specialize/src tools/xtask/src/specialize
```

- Root `Cargo.toml` added one member, `crates/mesh-specialize`; neither the shipped binary nor host runtime gained a dependency. The internal crate is `publish = false`; ordinary Rust dependencies are `anyhow`, `serde`, `serde_json`, `sha2`, `hex`, `tempfile`, `safetensors = "=0.8.0"`, and the old native-runtime crate. Linux-only deps are `libloading` and `tracing`. Port the small identity/admission types rather than binding the whole old runtime dependency graph. Regenerate a lockfile in the destination. `tools/xtask/Cargo.toml` added the engine and runtime/hardware-profile path deps, big-number crates for the statistics cross-check, blocking JSON/rustls `reqwest` for the harness, and `serde_json` `float_roundtrip`.
- Root `Justfile` imported `just/specialize.just`. Its five entries were `specialize-tools-build` (with-lld release tool), `specialize-validation-build` (separate `validation` bin), `specialize-baseline` (plan and receipt), `specialize-ptx` (Rust compiler), and `specialize-sass` (offline `ptxas` and `nvdisasm`). Keep these in the backend workspace. Host code builds on stable; CUDA execution uses dynamic driver loading on Linux. There is no `mesh-specialize/build.rs`, Rust/C++ binding build, or generated device code in the host build.
- `specialize-ptx` uses `nightly-2026-09-25`, that toolchain's `rustc`, cleared `RUSTC_WRAPPER`, `-Ctarget-cpu=sm_120a`, target `nvptx64-nvidia-cuda`, `-Zbuild-std=core` (needs `rust-src`), and the separate `kernels/nvptx/Cargo.toml` `cdylib` with `panic=abort`, one codegen unit. It stages `mesh_specialize_nvptx.ptx` as `target/specialize/probes.ptx`. Preserve or deliberately replace the recipe's PTX entry edits: 168-register `_tma_ws` cap, 80-register shared FP8 cap, and `.maxntid 512,1,1` plus 128-register cap for the t128ldm r128 w16 entry. The host loader has its own PTX preparation/launch bounds checks, shared with offline diagnostics. Final assembly is by the driver; the offline SASS recipe uses its own max-register flag and is an inspection path. Record exact PTX bytes, driver/GPU identity, and loaded entry names on qualification.
- `tools/xtask/src/main.rs` routed `specialize`; `tools/xtask/src/specialize.rs` owned subcommands and typed inputs. Full changed module paths are indexed below. Start by moving the actual GPU/operator entry, one baseline producer, and a reducer; keep old CLI names only if needed to replay historical receipts. `validation/` cuBLAS is isolated from the runtime. The two executable Python validation families are native bundle/view export and checking, and score/token reduction. Keep their tests with the replayed logic.
- The pinned branch touched no `.github` workflow or action and added no GPU CI, release recipe, backend manifest publication, shipping binary dependency, or host scheduler integration. `scripts/affected-crates.sh` added the crate to a workspace roster, while `ci/ci.md` and the CI inventory documented the internal member and excluded it from the shipped dependency chain. Current main uses scripts and recipes rather than xtask; run backend CI independently, with bounded CPU checks plus matching hardware for CUDA execution. An eventual Mesh-side change should test the existing plugin handshake, model visibility, and request forwarding without putting CUDA in Mesh CI.

## External integration and upstream drift

`+/-` below are lines changed from `bd5514dd8` to `b7d27da91`, with rename detection where a target path exists. Branch-added files absent upstream have no base-to-upstream diff. Path history (`log --follow`) found the relevant removal/split commits; the full old directory and new product path comparison distinguishes deletion from a `mesh/` relocation. Symbol searches at the target found the current `skippy_native_runtime` callers and no definitions of the specialization admission API or `mesh-specialize` wiring.

| Exact old path | What NInfer changed | At upstream and replay decision |
| --- | --- | --- |
| `Cargo.toml` | Added internal member (01). | Exists (+86/-77), root list now includes `mesh/crates/` and external Skippy pins. Create the member in the backend workspace. |
| `Cargo.lock` | Locked member plus tool dependencies (01–03, 18). | Exists (+1467/-3012). Regenerate; no lockfile transplant. |
| `Justfile` | Imported specialization recipes (01). | Exists (+9/-12), now orchestrates external runtime/product separately. Use backend recipes. |
| `just/specialize.just` | Added five recipes and PTX annotations (01, 11–13). | Branch-only. Adapt paths/tool names in the backend. |
| `scripts/affected-crates.sh` | Added `mesh-specialize` (01). | Deleted at `74c8765c9`, -334. No equivalent roster entry to add. |
| `ci/ci.md` | Documented independent member and shipped graph (01). | Deleted at `74c8765c9`, -1384. Leave the retired topology alone. |
| `.agents/skills/manage-ci/references/current-inventory.md` | Same membership and dependency policy (01). | Same path, rewritten (+121/-1196); retired rules have their own archival files. No old inventory hunk. |
| `tools/xtask/Cargo.toml` | Added internal engine/admission/quality dependencies (01–03, 18). | Deleted at `74c8765c9`, -16. Move needed dependencies into backend tool. |
| `tools/xtask/src/main.rs` | Added top-level dispatch (01). | Deleted at `74c8765c9`, -61. No root xtask revival. |
| `tools/xtask/src/no_console_print/scope.rs` | Excluded crate-root `KNOWLEDGE` frozen source from product lint (01, `6aa89b325`). | Deleted at `937f236c3`, -161. Keep archives outside executable source instead. |
| `tools/xtask/src/no_console_print/scope/tests.rs` | Pinned the exclusion and a nested `src/KNOWLEDGE` negative control (01). | Same deletion, -117. No transplant. |
| `tools/xtask/src/specialize.rs` | Dispatched all baseline/model/probe/admission/verification commands (01–18). | Branch-only; old parent removed. Backend-local command adapter. |
| `crates/mesh-llm-native-runtime/src/lib.rs` | Exported identity, selection, admission modules (02). | Old crate removed at `9ca2aacaa`, -32. Current external pin `skippy-native-runtime`; don't extend that package for the standalone engine. |
| `crates/mesh-llm-native-runtime/src/manifest.rs` | Added `serves` and validation to existing platform/artifact model (02). | Old crate removed, -600. Translate identity to backend artifact/advertisement contract. |
| `crates/mesh-llm-native-runtime/src/flavor.rs` | Added optional `driver_only` requirements (02). | Old crate removed, -195. Use backend admission and keep selecting the actual device. |
| `crates/mesh-llm-native-runtime/src/resolver.rs` | Validated exact served identity and threaded selected device through candidate evaluation/rejections and ranking (02). | Old crate removed, -1510. Current Mesh helpers call external generic selection; leave Skippy selection intact. |
| `crates/mesh-llm-native-runtime/src/model_identity.rs` | Added validated pair/`serves_model` predicate (02). | Branch-only. Target analytics/advertisement identity types are different contracts. Keep the predicate with the bundle reader. |
| `crates/mesh-llm-native-runtime/src/model_selection.rs` | Added model-aware evaluation and candidate selection (02). | Branch-only; no `select_native_runtime_from_artifacts_for_model` at target. Replay locally only if choosing among backend artifacts. |
| `crates/mesh-llm-native-runtime/src/model_selection/tests.rs` | Guarded generic fallback, exact model and selected-device ranking cases (02). | Branch-only. Move tests with policy. |
| `crates/mesh-llm-native-runtime/src/cuda_admission.rs` | Checked driver API version, arch, UUID/ordinal evidence, total and free bytes (02). | Branch-only; no old admission symbols in target. Move checked invariants. |
| `crates/mesh-llm-native-runtime/src/cuda_selection.rs` | Enforced driver-only manifest shape and integrated the check with resolver (02). | Branch-only. Adapt to selected backend/device. |
| `crates/mesh-llm-native-runtime/src/cuda_selection_tests.rs` | Tested rejection and compatibility in catalog selection (02). | Branch-only. Target the standalone manifest and device gate. |
| `crates/mesh-llm-native-runtime/src/cache.rs` | Added neutral `serves` fixture field (02). | Old crate removed, -646. No production cache change to port. |
| `crates/mesh-llm-hardware-profile/src/lib.rs` | Updated profile test fixture; tool used crate for evidence (02). | Old crate removed, -566; external `skippy-hardware-profile` pin exists. Report the device selected by this backend. |
| `crates/mesh-llm-runtime-install/src/discovery.rs` | Updated neutral manifest fixture (02). | Old crate removed, -476; external `skippy-runtime-install` exists. No install logic to port here. |
| `crates/mesh-llm-runtime-install/src/lib.rs` | Updated neutral manifest/backend fixtures (02). | Old crate removed, -1395. Current Mesh wrapper is `mesh/crates/mesh-llm-system/src/native_runtime_install.rs`, for Skippy. |
| `crates/mesh-llm-runtime-install/tests/install_abi.rs` | Test bundle adds empty `serves` (02). | Old crate removed, -147. No ABI/harness transplant. |
| `crates/mesh-llm-commands/src/runtime_native.rs` | Added neutral runtime fixtures (02). | Reappears under `mesh/` (76% rename, +196/-45), now imports `skippy_native_runtime`; no product hunk to replay. |
| `crates/mesh-llm-commands/src/runtime_native/setup_helpers.rs` | Added neutral backend fixture (02). | Under `mesh/` (92% rename, +16/-16), uses external selection/cache types. Skip old fixtures. |
| `crates/mesh-llm-host-runtime/src/system/native_runtime.rs` | Added empty `serves`/`driver_only` to dynamic-runtime test artifacts (02). | Under `mesh/` (82% rename, +333/-105); target resolves Skippy artifacts via external package. Use inference plugin adapter instead. |
| `crates/mesh-llm-system/src/benchmark/tests.rs` | Updated a benchmark runtime fixture (02). | Under `mesh/` (92% rename, +38/-22). No production benchmark wiring to transplant. |

`9ca2aacaa` is the split that removed the old runtime crates; `74c8765c9` switched Mesh to external Skippy and removed the in-tree automation. The apparent old-path deletions for the four moved files above are not evidence that their responsibilities disappeared.

## Evidence, source, and removal

Keep reproducible operator checks, fixtures, comparison code, and the decision for each experiment. Omit duplicate raw receipts, frozen source copies, disassembly, profiling dumps, old handoffs, and rejected patches from the replay after that decision is written down. Leave the historical ref intact so the original receipt can still be recovered by pin and path. This is an audit and copy plan; it doesn't delete evidence.

Committed changed blobs at `4b7288a10`, measured with `ls-tree -r -l` (bytes of blob content, not pack size):

| Path or subtree | Files | Bytes | Replay |
| --- | ---: | ---: | --- |
| `crates/mesh-specialize/KNOWLEDGE/evidence/` | 22,846 | 462,929,758 | Omit by default after extracting the live inputs below. |
| Other `crates/mesh-specialize/KNOWLEDGE/` | 351 | 2,804,620 | Keep short decision and reproduction pointers; omit copied receipts and superseded narratives. |
| `.omo/notes/` | 1,156 | 36,685,427 | Omit campaign scratch, drafts, raw reports, and large trace dumps. Keep this transfer guide and the consolidated campaign record with the transfer record. |
| Other `.omo/` | 52 | 204,038 | Omit handoffs, session continuation, and tool output. |
| `docs/design/assessments/issue-1393/` | 3 | 75,705 | Historical feasibility record; omit from code replay. |
| `.senpi/` | 2 | 15,574 | Omit generated comparison pages. |

Largest examples: `KNOWLEDGE/evidence/fp8kv-20261014/result.json` 4,125,883 B; `memory.json` in the same folder 3,865,328 B; `KNOWLEDGE/evidence/w77-identity-20261013/run.tar.gz` 1,900,379 B; `.omo/notes/final-parity-prep/root_manifest.json` 4,195,620 B; `.omo/notes/parity-manifest-quality.json` 1,441,678 B; `.omo/notes/parity-manifest.json` 1,441,642 B. `crates/mesh-specialize/PLAN.md` and the old `AGENTS.md` are historical guidance; replace the latter with current workspace guidance if needed.

**Inputs currently hidden under `KNOWLEDGE/evidence/`:**

| Move or extract these inputs | Consumers |
| --- | --- |
| `checkpoint-intake-20260927/{upstream-pins,model-header,mtp-header}.json` (1,312 / 251,124 / 1,598 B) | `src/checkpoint/qwen3_8_recipe_tests.rs`, `src/packages/qwen3_8_27b/inventory_tests.rs`. |
| `reassess-20260928/ninfer-identity/ninfer-artifact-inspect.json` (623,029 B) | `src/packages/qwen3_8_27b/{native_views/tests.rs,native_mtp_views/test_fixtures.rs}`, `validation/scripts/test_verify_native_views.py`. |
| `stream-verify-graph-20261005/verify-vgb-off-20261005-k/depth4.json` (25,643 B) | `src/kernels/cuda/stream_forward/verify_check/recovery/request.rs`. |
| `stage3-20261024/runner/stats.py` (28,596 B) | `tools/xtask/src/specialize/parity_contract/{reference.py,validate.rs}`. |
| `parity4-20261025/verify-techniques.sh` (9,898 B) and `parity4-20261025/technique-plans/` (18 files, 159,879 B) | `tools/xtask/src/specialize/parity_contract/{technique_oracle.rs,technique_raw_tests.rs}`; preserve used plans and convert their path assertions to match the new layout. |

The path ledger below is reproducible for all files without embedding 24,000 names in this guide. For each blob, `ls-tree` yields its exact path, SHA, and byte count. Restrict that listing to `diff --name-only` paths if comparing with evidence already on the base. For each evidence-only commit in the index, `show` yields its subject and exact diff paths, including archives later superseded or removed. Mixed commits stay in the capability index and only their evidence hunks are excluded. The evidence-only label describes Git paths; the input table overrides removal for files a test or runner still opens.

```sh
repo=<repo>
GIT_MASTER=1 git -C "$repo" ls-tree -r -l 4b7288a10 -- \
  crates/mesh-specialize/KNOWLEDGE .omo/notes
GIT_MASTER=1 git -C "$repo" diff --name-only bd5514dd8 4b7288a10 -- \
  crates/mesh-specialize/KNOWLEDGE .omo/notes
GIT_MASTER=1 git -C "$repo" log --reverse --topo-order --format='%h %s' \
  --name-only bd5514dd8..4b7288a10 -- \
  crates/mesh-specialize/KNOWLEDGE .omo/notes
```

## Replay checkpoints and final pieces

1. Land 01–03 and a thin piece of 18. Verify the standalone host tool, one PTX module and exact operator, and one artifact read with rejection tests. Nothing needs the Mesh binary.
2. Land 04 with baseline entries from 07, 10, 13, and 15. Produce a greedy MTP0 token stream and teacher scores with dense BF16 KV. Add checks for 1 row, a short-chunk boundary, and 2,048 rows before scheduling large trials.
3. Replay the fast BF16 GDN, attention, decode, and prefill schedules by family (07, 10, 13, 15, 11, 12). Run each operator check against the previous route, then one matched ordinary model run. Use shape-qualified defaults only after parity is established.
4. Land native MTP weights/draft first (05), then eager multi-row/record/fold (06), then device handoff and graphs. Validate deterministic output and committed state at every rejection boundary before timing MTP4. Bring in the ordinary-exact witness (14) and the parity checks needed for each promotion.
5. Land FP8 KV (09), then optional memory and lifecycle pieces (16–17). Confirm BF16 is unchanged and FP8 is independently qualified; make the state and memory receipts show what the engine actually reserves. Leave the strict FP16 V path (08) and other rejected variants out of the first port unless a reproduction needs them.
6. Add the post-pin speed work last. It is committed on this branch (`ninfer/transfer`) as the 13 commits after `4b7288a10`, one capability each, in dependency order, listed in [Speed work commits](#speed-work-commits). Each commit message carries its selector, default, measured effect and dependencies. Apply and check them against the same harness one by one. The uncommitted feasibility work is commit `beb9afd17` (see [Feasibility work in progress](#feasibility-work-in-progress)); replay it only where its experiments are wanted. The FP8 scale-rounding and scratch-reuse patches are outside every commit, in the campaign notes' `patches/`. The latest qualification (campaign record section 32) confirms narrow-guard BF16/FP8 operation and real-request state digests; cross-prompt reuse with an alternate bank remains owed. Keep `MTP_SESSION_REUSE` off for serving.

For each performance replay, compare the same workload, GPU, binaries/PTX, prompt, KV mode, and timing boundaries. First pass exact bytes/IDs where arithmetic is unchanged; otherwise validate the claimed arithmetic with an independent witness, pass NLL gates, and compare the 13 paired prompts. Check spills and sanitizers on exercised shapes, then compare prefill, round time, acceptance, and total request time separately. The old campaign numbers don't qualify the new workspace, driver, or adapter.

## Exact external tool paths and commit membership

The paths in this table are relative to `tools/xtask/src/specialize/`. Every listed file is branch-only and absent at `b7d27da91`, as are the old parent dispatcher and xtask package. There is no base-to-target churn count for these additions. Adapt the runnable commands in the backend tool; preserve reference code and tests where those commands need them.

| Exact paths under `tools/xtask/src/specialize/` | What to replay |
| --- | --- |
| `admission.rs` | Model/device evidence parsing and admission probe (02). |
| `baseline.rs`, `fixtures.rs`, `probe.rs` | Plan and collect baseline observations, make fixture plans, and dispatch operator trials (01, shared by kernel pieces). |
| `checkpoint.rs`, `ninfer_bundle.rs`, `ninfer_inspect.rs` | Import, assemble input bundles, and inspect native artifact identity/layout (03). |
| `entry.rs`, `model.rs`, `stream_check.rs` | Run layer/resident checks, model traces/reference, and stream comparison (03–04, 07, 10, 13–14). |
| `model_bench.rs`, `model_profile.rs`, `model_score.rs`, `chunked_bench.rs` | Set up model execution and timing, collect profile sections, score teacher rows, and measure bounded prompt chunks (04–06, 11, 15–16, 18). |
| `mtp.rs`, `mtp_draft_prefill_fused.rs`, `mtp_draft_prefill_wide.rs` | Draft oracle/check and fused/wide K/V trials (05). |
| `native_mtp_activation.rs`, `native_mtp_fc_resident.rs`, `native_mtp_forward.rs`, `native_mtp_q4_resident.rs`, `native_mtp_q8_projection_resident.rs`, `native_mtp_qualify.rs`, `native_mtp_report.rs`, `native_mtp_residency.rs` | Native draft activation, operands, projection/FC, residency, forward checks and their qualification report (05). |
| `mtp_draft_graph.rs`, `stream_speculation.rs`, `stream_verify_check.rs`, `target_batch_decode.rs` | Graph/eager, recursive proposal, verify prefix/recovery, and target batch decode checks (06–07, 09–10, 13–14). |
| `nvfp4_a16_down.rs`, `nvfp4_prmt.rs` | NVFP4 down/add and packed PRMT exact operator checks (12–13). |
| `mlp_workspace.rs`, `session_zero_model.rs` | Workspace lease, zeroing, and contamination witnesses (16). |
| `prefill_boundary_check.rs`, `request_sequence.rs`, `observations.rs`, `lifecycle_observation.rs`, `lifecycle_observation/tests.rs` | Prefill boundary/replay, request sequence, observation/receipt commands and event-driven lifecycle tests (15–17). |
| `ninfer_op_probe.rs`, `parity_contract/technique_oracle.rs`, `parity_contract/technique_raw.rs`, `parity_contract/technique_raw_tests.rs`, `parity_contract/technique_runtime.rs`, `parity_contract/technique_runtime/tests.rs` | Run pinned reference operator, build oracle manifests, import raw techniques, and verify and report per-technique evidence (18). |
| `parity_contract/mod.rs`, `parity_contract/model.rs`, `parity_contract/validate.rs`, `parity_contract/identity_tests.rs`, `parity_contract/pin_tests.rs`, `parity_contract/tests.rs` | Gate CLI, typed cells, validation, pin and identity tests (18). |
| `parity_contract/bench.rs`, `parity_contract/ninfer.rs`, `parity_contract/ninfer_bench.rs`, `parity_contract/ninfer_tests.rs`, `parity_contract/raw.rs`, `parity_contract/raw/tests.rs`, `parity_contract/raw_report.rs` | Local and pinned-reference bench receipts, imports and tests (18). |
| `parity_contract/execute.rs`, `parity_contract/execute/admission.rs`, `parity_contract/execute/receipts.rs`, `parity_contract/execute/tests.rs`, `parity_contract/execute/tests/admission.rs`, `parity_contract/execute/tests/collection.rs`, `parity_contract/execute/tests/receipts.rs`, `parity_contract/collect.rs` | Serial execution, launch identity, receipt binding, collection and refusal checks (18). |
| `parity_contract/numeric.rs`, `parity_contract/statistics.rs`, `parity_contract/reference.py`, `parity_contract/python-reference.json`, `parity_contract/quality.rs`, `parity_contract/peak_memory.rs`, `parity_contract/peak_memory/tests.rs` | Exact statistical reduction and reference fixture, quality gates, peak memory receipts (18). |
| `parity_diagnostics/mod.rs`, `parity_diagnostics/manifest.rs`, `parity_diagnostics/tests.rs` | Offline PTX/launch-bound diagnostics and checked manifest (01, 18). |

The largest dispatch point is `tools/xtask/src/specialize.rs`. It registers operator routes for the BF16 and FP8 attention pieces, FP16 V exact check, GDN and MTP checks, FP8 and NVFP4 GEMM variants, and the library/model/receipt commands. Its source is the map from CLI names to the actual `mesh_specialize` call sites. Extract only the routes used in a replay checkpoint, rather than carrying all diagnostic commands in the initial engine.

This is a partition of the pinned DAG in `log --reverse --topo-order` order. Count, first, and last refer to each selected set; the SHA lists are exact. Cross-cutting work, especially default flips and diagnostics, is anchored in more than one piece above but counted once here. The 27 merge nodes are listed separately; use the pinned tree to retain any merge-resolution hunk needed by a selected piece.

| Group | Count | First: subject | Last: subject |
| --- | ---: | --- | --- |
| 01 | 12 | `84b7bdef1` feat(specialize): add bounded baseline harness and Rust PTX probe source | `1141623b7` refactor(mesh-specialize): split CUDA module loading into its own module |
| 02 | 3 | `d7543d9e3` feat(runtime): gate specialization on exact model identity | `8ae2b0638` build(specialize): follow native runtime 0.77.0 release bump |
| 03 | 5 | `76e79007f` feat(specialize): add verified mspec container reader and writer | `17db85402` feat(specialize): load pinned Ninfer v3 model artifacts directly |
| 04 | 25 | `7d86be931` feat(specialize): add persistent Qwen weight and state residency | `2b1543595` refactor(mesh-specialize): move the stream forward execution report into its own module |
| 05 | 26 | `3a0695f91` test(specialize): decode native MTP Q8/Q4 row-split planes | `5e8239266` fix(mesh-specialize): run fused draft prefill under the default draft FC schedule |
| 06 | 38 | `3b735cf41` feat(specialize): add bounded resident MTP qualification | `a774762e8` perf(mesh-specialize): default target verify launches to programmatic dependencies |
| 07 | 45 | `2504fb163` feat(specialize): add resident BF16 GDN input projections | `27f6500f5` feat(mesh-specialize): add opt-in ordinary GDN verify input, output, MLP and attention lifts |
| 08 | 3 | `f36aea861` feat(specialize): add FP16 V prompt attention operator check | `4b7288a10` fix(mesh-specialize): let KV_V_FP16 start when the resident model is also built |
| 09 | 26 | `a9bb40d6c` feat(specialize): add FP8 KV codec and CUDA graph candidates | `1799fdf45` feat(mesh-specialize): add shared NVFP4 split, FP8 add and shared-cache attention verify children |
| 10 | 42 | `5126a8cef` feat(specialize): check post-attention norm and NVFP4 input quantization | `ee95e9303` test(mesh-specialize): compare frozen and candidate attention modules |
| 11 | 41 | `046e08595` perf(specialize): use exact FP8 prefill and packed NVFP4 loads | `258284a87` perf(mesh-specialize): default the FP8 prefill mainloop hint on and record wave-2 A/B |
| 12 | 49 | `86737689e` perf(specialize): group four independent NVFP4 warp tiles per CTA | `8a33d9703` feat(mesh-specialize): add static-K NInfer NVFP4 SwiGLU candidate |
| 13 | 78 | `d936db12e` feat(specialize): chain Qwen inputs into dynamic FP8 projections | `19a7a96e1` feat(mesh-specialize): add opt-in folded-address static-K NVFP4 down entry |
| 14 | 6 | `20ace0486` feat(specialize): add canonical GDN convolution operator | `026773544` perf(mesh-specialize): make fast verify the default and ordinary-exact an opt-in |
| 15 | 27 | `87e79b7d0` fix(specialize): use fixed quantizer fixture scale buffer | `430cd7a7e` perf(mesh-specialize): default to reduce v2 and packed NVFP4 quantize, keep residual fold opt-in |
| 16 | 25 | `4bbb10551` fix(specialize): use driver buffer allocation API | `a96acf789` perf(mesh-specialize): default session zeroing to selective |
| 17 | 17 | `67439e65e` test(specialize): force every MTP rejection boundary | `ff4244439` feat(mesh-specialize): add CUDA resource ledger and successful-request lifetime receipt for C3 |
| 18 | 50 | `941344ca1` fix(specialize): separate sanitizer checks from benchmark repetitions | `6ae8f7c85` test(mesh-specialize): fix wave-2 exact-check poison rule and timing verdicts |
| E | 711 | `1e98f4134` docs(specialize): define bounded runtime experiment and evidence gates | `7a1fcb4af` docs(mesh-specialize): record the intermittent ldmatrix read/read racecheck report |
| M | 27 | `eaf61ae50` Merge branch 'gap/h-harness' into gap/integ | `8bb52fb44` chore(specialize): land ten default-off stage-3 lanes from the integration branch |

Total: 518 non-merge commits with source, active tooling, or workspace changes; 711 evidence/guidance-only commits; 27 merge nodes. `E` includes archives under `KNOWLEDGE/` and `.omo/`, old experiment guidance, generated pages, and feasibility assessments. For a particular SHA, `GIT_MASTER=1 git -C "$repo" show --format=fuller --name-status <sha> --` identifies its exact subject and paths. Auxiliary directories are only removable if the live inputs have moved with their consumers.

### Piece 01 commit set

```text
84b7bdef1 d24e72ed8 44ee5a719 fdd2696bb 86bb9142f b14e7457f bc27a6722 8f4cec799 d6529cf5d
a53fa77fe 6aa89b325 1141623b7
```

### Piece 02 commit set

```text
d7543d9e3 2f97fff2f 8ae2b0638
```

### Piece 03 commit set

```text
76e79007f 1a61b75c4 684dfa88b b7ddc88b0 17db85402
```

### Piece 04 commit set

```text
7d86be931 b4b434ac8 757499d25 b50bfbae4 ed0bb713e e0a8f39df 5d45df4cc 135074cf9 eb9694419
79b9cde71 fa1271a71 fff107773 3eaf898fb a34a75c43 10259f68e e96d7d059 269a75d06 d30f7b586
b1418602c 1b35bf23a a4dcda62a f0263b328 aa38beba8 3354dfab7 2b1543595
```

### Piece 05 commit set

```text
3a0695f91 73a24f925 76e35785d 144ba03fb 9f3288909 06a0f15a4 de32da431 5ec8f4624 ae4ac129a
31b82efad 9102e9add ee75e0e47 4ca735686 7472e5538 9fc9bcd0f 1f9d819ef 6fb796bc2 7efe92ff9
e0679d93f 258d305ec c9051ee74 fecff03b4 328e0b6a2 07c089aa9 6aec9da83 5e8239266
```

### Piece 06 commit set

```text
3b735cf41 d97e5a224 05a904d1c a6a553da4 b65b1fad8 4d89494dd 55cd20e9d 62a8becc7 680b91ab6
6b1d609d7 b7f449514 334cf03b0 84369f300 9334af7d6 02640919d 9a4426edd 18d6cc894 b4cdeac1c
2f859dba9 39f4ef604 09d2c308e b57e4196f 961621284 eb96a80a5 47eceab93 23fbe9b4d 1458facd5
258b6a597 292fdcc76 db09750f1 75bb8edda 1975fab37 82f14e967 2094d8069 e7f863fe1 a8f0018ee
8d3d1682b a774762e8
```

### Piece 07 commit set

```text
2504fb163 02a9fe694 0dda8bea2 8a7637d00 2b34ecd25 8606b1c00 7c222a586 b00f0cc1e b23ab8925
716959697 f8066029f 3b9e3cd8a 383ac6d5d 4eefc6cee 076d470f4 aff14f91b 5a471fde5 84dec58b8
086b479aa d88228aab ac4fcd6bb b5a3021f4 927d510e0 abbdcc588 30e036c58 5387868f3 933097857
aee6667b5 3bf61a6f4 5d699026f 057c682c1 6aa9dea43 ba0f76328 9d3ebdbef c52828496 a31c194d8
a498b1cb6 0b7f7b4b0 0f632aaf5 b1cb7b9d7 a90acb853 28208661d 61d5e2a4f a6cc8812e 27f6500f5
```

### Piece 08 commit set

```text
f36aea861 f112b2f93 4b7288a10
```

### Piece 09 commit set

```text
a9bb40d6c 8e47c91d9 5bb1bad95 af444843b a25047798 0d5971458 6ba1b31b4 280699bd8 927bf293e
5a53ef7bb 6b4902c02 6c36f1518 11689a395 6f563a099 7519f1c7f d27d0c811 18daa3252 d6b0d5afd
91237f951 2100daaf7 fb5ae9ecb 0993b893d 577b99011 dce42e16d 20d9fb0e0 1799fdf45
```

### Piece 10 commit set

```text
5126a8cef b173b9396 0b02d1a06 672cc0d01 69937ddb8 5aa5d9815 1cb2c6413 9827021ce be0f776ce
29c2bebf8 ccf93d794 ad328d35e 298707077 a4be0a814 df50e6d20 11e1881cb 9984ec4f8 e091d4e27
067e46b5d 2301ec0c3 7363e7e90 bb1703412 75e1d36d8 518bb7505 968b0fefc 5a5469e89 6a53f218c
b0e183b90 d47bdc43f 8dd123bd7 934b0a96a 6d88e0a84 34ec4c996 9843f3c79 41d4e0485 597d9eb3c
b54df9a4a 70af30447 88e269f4e 17d4fcc10 d71295448 ee95e9303
```

### Piece 11 commit set

```text
046e08595 350b35a8a 8785bf043 a8ef95672 6ca50cbf8 69b357f23 831518b22 1788dd608 851f33f5b
d38a01cd0 7fb3accfb bca841945 bc4d33c3d 1e9d2864d 2136f0703 24c286647 4c140ab18 b39502679
fbffcbb24 e70cc741c 5b4412c23 e7ae9b176 1bc4f7000 634534c90 ebb488ba0 8cbbb0b30 b01b05708
7b78eacb3 40bf99b26 4695d9d59 9f7b712d6 c3ce98324 51e2c7e12 1e9a90fd2 1a855692e 3c4a33d18
fe5e3eb6d 67dcb7d83 7ef2884cb f29a2a0f9 258284a87
```

### Piece 12 commit set

```text
86737689e 24db1a47e 4dbe40a6a 967a2aa67 946c226c1 70c184831 2a19fd1a6 8c797420a 778179aab
f9e1bbbb3 9b4933090 ab3b2aaa3 0e47d888a 4c5e30919 299ea5bfb f54d74022 9987d53a2 5b38200c8
ec5b27305 4fae96c1e 1f8228255 559d73675 b22be333f 7eb711098 e5948b51d b9c5643ff 2e31bfc05
dddcf3b9e 8879bf63d d6bb891e4 3037211ff e0919db8a 35dd277ec 1709df81c 5bdc8052d f93374cf2
2b88f11a8 1cfb6ab62 d8cabd381 65600fd3e a928df40f 75a60c9fb b56e2dc5d 51b2e21f5 e432507c8
7af78b316 a124d9690 04661dc7a 8a33d9703
```

### Piece 13 commit set

```text
d936db12e 8c437e028 26f178825 d91dfe8b2 4dedb1420 668cafafa 87764d5e1 bdd858961 173cbdae7
bf4761c51 78c7e984b 4cdc8cb4a fc97d4a3c b9f5df32c e4742f259 0a3122165 0c51c0f34 a9296a5ee
335e41622 322dd5924 b53234826 ed56e8582 3d52e29e2 43530d99b b8baddf1f dbdda8c5a 6f73980f0
34d8ce687 32975c23a fd308af95 bd67b0180 e0481b3d2 f7fd866d1 6f53fffcc b4736da12 cfff8deb4
9920ee7a0 5db8521f2 3ac229470 0db346057 6595fe405 e8a5f2ade 93ad50006 94d30c4e6 756c61def
e735f7023 73ee2fbee 84895b869 d11905f88 e7739d8c9 c5f7acce5 85c816880 5aff41f2c 4aeb72c4d
cd3d7e505 0d01e3fde 0f35b487b 6686025a0 546d091f1 07aaae476 4c36a253e 3d8e53bf0 b3f76df56
040104b47 5546a3033 42800f627 40c494c4b f86c09168 8bfe2878e 44a950ad2 dc05fc93f ff7738d81
9f3741a9e d88ee568d 765998ddf 8a5fe4dc3 8f8d7a98f 19a7a96e1
```

### Piece 14 commit set

```text
20ace0486 41ecac1d0 cc1878d75 df2429150 842d98083 026773544
```

### Piece 15 commit set

```text
87e79b7d0 1e11c0214 20065e313 b5d2ffeb7 8c9af1aae 1fd09149e 7bbcf0c14 79d2b991e 1932263a5
de6f46a40 1831e0357 c1bb4430a 73b72fdac d0dee83a6 6f9b49891 f5457ecd9 473e06db3 ce1ef0d83
9f1b14e47 5be19a384 52e6c51b3 ddf91df6d 443a2dc8b 4f192d3d4 108f1129c 63618a56e 430cd7a7e
```

### Piece 16 commit set

```text
4bbb10551 a044f7ccd fb0de42e3 b1130bf32 4487ec561 4dd3bbf92 7de58ac8e d9bd24719 f482c45d9
edeb3d6de 16a90332a b2b32b78b 18787752d dbfce5f30 9410af950 c9c30bae4 ffa88e9e7 82f37320b
7bc02058f 6c0632820 2e63bad4e b304ce36a 28ec6ba28 89fa21443 a96acf789
```

### Piece 17 commit set

```text
67439e65e 38eb29938 4553a76a7 effcb1412 f2dfc8134 18e4f6320 17e833f39 320d664a9 b48287446
8ffb660e3 daebd843c 8249d9a41 fb4c72e5b 21393d9ed 0daf4c09b 5328362c9 ff4244439
```

### Piece 18 commit set

```text
941344ca1 fea513501 220bceb05 16b0148e1 43cdb1859 6c68b929e 48059681e e44e08ed7 191ea9c88
24dae7554 167298485 0173202c9 2e538916b c5a6e16eb 6a9cdbd73 af00771d3 0a41d5486 a12dbcc08
9e6867b29 22ec4e0b1 9a0831fcd 6d6c95b37 3e9dc90a7 7323a0f95 d49ca12b6 1b0b34a75 00f06ea5a
f552c6b71 a5ca356ac fac59c1d7 0d2a2cedc 9661574d2 c8f995d94 df6a97d41 b7489293f eb4353711
bbe5c18e0 c738a467e 7213277c8 82a63baad 3fdac5aef a5e57a21d 60197e802 5a042c3e6 dc76c6380
a7cc45432 d065233ee 2a4fbb807 1755012fc 6ae8f7c85
```

### Evidence and guidance commits

```text
1e98f4134 5af468e89 856dd5c18 f1667f38a ac83cc3f2 816b5124a 2cb4fc673 50892715a 113263ed2
599b4bff1 66877dedb 185b6cf35 c0fecbccf a0e650aa0 dfa2d6d63 f312fe1c9 7b0da8d7d b6622e12f
e83053763 1161b0e17 ff2c13b0f 8ea7de9c9 6094b8a11 2fd3e8381 856376188 fd645b86a 9ec7abfca
7ef94c3d2 e41291746 abd4ebfd1 12bfff024 9b9218dea b4b5c6a21 4156a137c 034db5aff f3b7f7f48
31608be45 cd1600dc7 0a60a64d0 426a84cba a69148920 ead4709f5 cbcad5f1c 57ef0c05c 74f045c63
8ebba798d 396643cbf 3791e8e84 1499e9eb1 7aab9b682 130d04836 71a46dddb 526b5131f 3b7dd6d08
2ed24d761 67011fda7 3f9573c68 a7dbc1c1f 663eac0a8 c44f7aeb0 50f91a8b5 ccdc1a394 86fe06720
7cf6f26bc 974806229 6b83db66f 5ed42efd9 aa0e426e5 086dda16e d05db71c9 39e652d17 c05022e79
7d37ff25d db5782442 5f77b1355 724f69ca8 c5c56fb41 3e183504e eb2f91bc9 0a191f95d 1a4d8b253
9dd62286a e63530c18 2a54a741d c387e213d 21dfb71ac 2d68ab4fe e6d9f7967 bd5adc06f 8fbe2df2a
5a666c9a2 88622109f 65895b807 020d2d24d 9925bc7e5 0062edca8 3afd31aa1 235cbf5e5 4f83dafa5
d9845e8eb 9bb2d7dbf f562469b5 84e1f93a3 d040fc288 9d50346d9 3b39e6f2a 9d4d2f021 ba807cc29
d9489ec03 bfee49648 96266be54 8f1277790 3d2536eb8 48553864a 48fba41f0 b4015a56e 292abd6a4
44b426628 486e01ad8 8e53da92a b3ad7ad07 3ddd76b91 654f5a761 847ddc254 8a37dcb84 fae9d9a74
9f361f5c4 8d146627e b6f6d55fc c8177bf25 b1596fbc5 5477dc319 a69a31141 5588285ff 59c7a1b4f
57b718e31 556613548 b7d911b8c fe22ff215 b7a1644fd 8c8cbb6f1 de1c76c94 d10e91cc2 d88ca7290
67197b640 162d07410 802200ee8 b1bb7e478 3e2d5b2c4 e0cc8e1f2 cb79e034a fa3ed5d82 305a442bc
eb24e61f9 52f6e0fb9 4844ca0c9 2e3527ae2 7d0927560 087ac1620 66da66c83 7ef8d1289 c28c76dba
04d9c9142 2e6fe5aa6 8ef081093 384b1293c 40f0aabc6 f7598a394 4c061ffe1 0c179b33c 50b4b2d8e
1a91241a2 f85dead15 65247f9b4 b7ec9cebd f25092c8f 7ea0c9665 cb996e2bb 5e4c20edc a4c143e1e
60a551c31 9c575aea7 73daee8e5 7e60fd1a3 99c084858 0df12cd11 88b2e73a3 0b8fc6717 daa63deb9
fc60b1eff b5ec2fce8 3303eaa19 60d8f1c97 dec64e164 5abd06b0a a795c4551 00afc872d 93a8da2c5
4eef3fa8f 7f39b17e5 681c8d338 4c91c233b 0c2805006 4475af242 a957d4237 f5a7c81fd 87d507c7f
c9ff2406e ef4e1c622 5b49ad1b2 f033d755d 9ca3f2a72 7629e7a2c e141acd7f 955d98ed9 009bd13bf
6c7bc5ff1 0403c6c7a 7fee636a3 abcbc84d9 5e99014cc e4abc6cca 62751784c 9db0ec133 9ac3c8d8f
003cd206e 7f9598b62 f73436ec0 752cd664d b62e2babc 00ea1d37d 1d267ce6a 7769b9907 6e7401025
50caae9d1 f9e7cc551 f7ee1f37d bc063ae57 75ec87cb6 1141efcfa 32d9ee4d7 fb8dee1ee 4ef51ca51
c1690ecd1 d23bc910a de760babf 254d02e29 dc2d6f5a7 d8952a9df f56808eb9 d171974a5 4229be078
c068fa939 8427ecb6f 371a9623f 5c9265acc 99916aa99 d7ea09f47 6c18e1214 d91cbd037 903e64ba9
ed9216526 02444da0d b1aec62f5 5446f8f39 2c40c05dc 833368180 2ab6bbb5b 4c5731ca7 4e6df8f98
f2c8521d3 9f317602d 049971a09 27b4ccd97 63c650601 58edcca32 ca4a96825 b70d26c23 e82b963da
39264cc00 de26fd12c 0a71b7264 615f8275d 379068237 26d5879f9 9b5d50881 eb674c276 924fe29a2
f3c95eace 5d26a95d1 4b3964f01 c6ca9129c 0a36a6f1d 9a6ee44c0 f2f66a42b 667361263 e4c977deb
1b604fedc 06bfdcdbd 59d9d882c 20315d79b ce5134125 fe9b3fb0f 0bb935641 0979d61e9 d47d59e26
d2e6e6a3d 3d1493e08 ad2565462 dbe9609a1 b3494402f 772416c1c 8f158f22e c05966de4 08da93c3f
10451b49f bcdb76a64 8403a2817 086cf775d f9114f8cd 9f8260ed0 53b5df3d0 e6257aabe 6d28a7fd4
5ba6405b1 86b80b2be 7557ee078 846094674 3d2cf3a57 df39f7f32 23ab1051a fb6a4f0bc 01ac04347
68bbbf0b6 8d6f42e9a 2a3cd7da4 5b4a3234e 8012eb729 948eecb64 15f65bfbe 141c1c75c b3a3668c4
9bbe77abb 38cf3c5d9 b12d2f677 237f41794 f04204045 44ac6e84b ebedf30c9 24e430f36 bbe16b6a2
b5f36c5a4 b7e2bf04d ef160ec19 681adf537 4815e4ecf 4257cc4e5 236cfaf60 98993c881 107b3e49f
fd58feffc 3d4019d07 7393ebeb3 cda6001d4 3fe949ec7 3864c75e1 372ec24ad 44812b657 4d85d3c2f
b8a58f629 09c6a4283 9db32eb64 73a0f3425 8eecf595d 3e90e4fb7 af115ec65 8b6d2d2ca ac0e28033
ab5f9b3e2 6bc22b43e 3130db8d6 f786d1a92 9d34d2960 78d853429 2593fa12f 32b0d3ebc a397a4882
7cd9ec0c1 ad0c1aec9 99a5f57cb 12b181c94 a1bcf383b fd38c9bb1 9c8e6e2bc 1ada72c57 59dc51a99
165507c21 403f52144 fda520367 8cc67ca91 6e43ce78f 3cd867c0b 5eed90728 1b7948d4c 6fa24091f
1c2821eec 4d16c9680 961c2a81c 088d49881 eafa099e0 52445b034 60be8633f a967d9d5f c09e6123a
0deaea643 e24d03052 62797ab48 6a5a36f8e 870cfeda0 ec0acaea7 9447fd097 c47141731 6ff61c633
30e4668a7 993bcb9e3 fdbd22b1c fb82258b0 1266b122e 5dec41524 981115648 1c6f9b4ca e2906303e
8f3ee19f8 1782932f4 9b2790ef0 24033dfb8 d08ddd4ed 9b5e2c1d0 a2acc2de3 9e80ad982 7c37f7adf
6a7baec32 170d91390 d80e010f2 4647030eb d498a797d 991a49f37 af7b2c8b3 ae8dfd158 d28982bde
af51fd1ae 317a3c626 a46311981 af5efa333 49dc65aaa 8fd5bed99 a2c9438a1 cd8dd7950 a17dcfc36
621842d01 00d4d1662 9bb978b5d d3c4016a0 a3c4c7763 2e7b05fb8 555082f65 3d9d185a6 d83e65f50
4b9ad5dab 3a8492d2f f1954df6e 457c546d3 fc9ae0a54 efa1f24f0 c75c60ee6 03f107042 7f5f8132d
98a351b4c 19f220878 b0fbd10a1 6a4385f94 1601c50f9 dbae779f8 6f204fabb b5513bc6b 1c0d7879c
ad321f952 f801739e1 1ee746ea1 a076c2f6a dc7262c69 a0ce88719 f89efedbd cc2292a95 3265c3267
73b132ac4 c62b04117 85817f1e0 e5306fad5 2d33b26ec 5ab27cd0e 1ade4e3a0 bcb654db7 1cba4b177
217aee177 1a49a5f05 b06b267f6 4c5d329e0 f88320a1d e2b4df042 ac5200e47 589c26ec2 d2bf6c4e8
a75829683 857220a29 0c2240caf 8f900da85 9f501f535 08db19c17 2451c4f9a b14254cdd 0e7ef4322
ec90cab61 1613ba8a8 e737fcc3a ae6cd6179 dfb8b05e8 fb9755b26 bb0f31323 3135dbd66 b61408894
bc2e8a0e7 baab3ca2e 785cdf8fb b74cca464 6a80497e6 e69375f63 177e10e8f f001625a1 e8d8d08e5
10b58ef82 11cb929f5 3f16d3b91 b7421a2f8 726e5803f 582688346 98de7ee70 a1b33644b e7ceede9d
1c38c17f9 bbdb5c98d 60177dc77 3042139ed d638cc13e 6e7e4f93e c691c5a97 0f7c72ea9 5319bbd35
bd0591d28 86b767b0d 2a1cea622 56971f246 ff73536b1 c87681f3f d19fa86f2 bae813175 a9cfc2439
f69cbbf0c f8626f9ff c48757cc7 82e3480a6 b8c349dec 49ddc8da7 ee36c4ad3 c59784ecf 53394dfbc
2be91bea5 3a70326ad 563743142 cdaf2159a 570b2b13e d6606db29 1f3faa113 96e55dfef 10426f12a
30dc19d09 c1e012c35 b09bd54d5 df700aa1b 0bd109216 c9be3e08e 35aa6f13a 3ac290336 c54870783
34649bdc1 24341b2a5 53cb3f1c5 837b464bc 7562ada38 580918282 9eda0a6ca d77492052 8f4759635
970aedbf8 23b610893 025e9897c 0e0754252 e92f5ea6b 0d9d6a3a2 6225d7205 3e990b911 6da679ce5
02addf8e0 c68268e3f 6d6f1c050 b445412ea c55bee743 411895d5d ade0b0162 8136ab58f ffbbfff2a
630ba5bb2 44faf4fa4 a8d499f81 ba197506f af0309789 d670e1005 62c1aaf3b ae8f0e69c a8cc2f189
bdd9116b9 002df00a7 98f26f133 e3bdd3bd2 507964358 ba6506955 1cf29b395 5c24a5143 08936a63e
2723c9ff8 24efc3596 e2f7240e7 c7375eaf6 c11ceb8c4 c7fe82d62 0217d94a2 8bb15bd61 ef7d9de99
58317c06e fa928176a 92e43be29 a4f1377cf 6569e8bb2 cceedf5d0 475bbbc14 9c40686c4 d15a4b0e1
840fb0b20 56c0612fb 6c759856f 09d2a480f 916abf98d 2b9a9524d 591e0c1a1 e2d5f4be5 7ebb9da94
405bfc981 664e2fa65 1d8924e94 c860ec412 9e8b452e0 017b6bf66 64fa24130 62e7325bf 36223b581
861a1fbef d84d3bfb5 81f76c387 c31a3f564 48fa74728 76ccc3371 32df9263c b84da480c ae56eaee7
ee95b2530 573112ff9 d8bf0dfda 31db79106 4e883fb15 8995cee8e 58865ce1b 6549ee737 c1f41ddb9
25a1f6a07 143e83228 66d004a79 18ef5e569 f03e6b5b6 b455fad85 4a3814634 54c1361b2 91e6b630a
22f04aca1 941ddacf7 22eb9b9bb 3667f450c d1b984a61 398665f5d bfd24ce12 39552c126 7a1fcb4af
```

### Historical merge commits

```text
eaf61ae50 d7df3fd4a c7ffb7f4c 1a58e3c49 17e0855b5 8e916f0ba 7e6e6aa5c e9d354e19 44083b511
6b0deb997 3006198f3 cb52745e6 3700ffddd e282cec23 ff4e67218 7cd51ddbf 234defbe6 8b55783fd
ec28c03a6 bf71df851 30e5f116e f7c749240 6de5a2af8 bf592a22c 30fbfc5d9 837b97b2c 8bb52fb44
```

## Speed work commits

The 13 commits after `4b7288a10` on `ninfer/transfer` hold the post-pin speed campaign (2026-11-30 to 2026-12-02). Together they reproduce the campaign's final candidate exactly (tree `6f11dc5b`). Each builds on its own for the host and Linux targets. Measurements are historical Carrack (RTX 5090) results from [the speed campaign record](KNOWLEDGE/speed-campaign-20261130.md); "BF16/FP8" means the KV cache mode.

| # | Commit | Subject | Selector and default | Measured effect (campaign record section) | Depends on |
|---|---|---|---|---|---|
| 1 | `e68ffbf37` | perf(mesh-specialize): use eight warps for prefill GDN norm | MESH_SPECIALIZE_GDN_NORM_PREFILL_SCHEDULE defaults to ninfer; ninfer-4warp is the control. | campaign record section 6: -0.027 ms traced prefill; paired changes were within noise. | None; uses the base PTX entries. |
| 2 | `3e9c714d7` | perf(mesh-specialize): pack single-row draft MTP operations | MESH_SPECIALIZE_MTP_SMALL defaults on; off restores scalar operations. Compact norms also require the wide MTP norm. | campaign record section 6: -0.020/-0.006 ms per round (BF16/FP8 KV), bit-identical. | None. |
| 3 | `9b57faf66` | perf(mesh-specialize): pair draft prefill K and V in MMA | MESH_SPECIALIZE_MTP_Q8_KV_PREFILL defaults to mma for admitted rows; window and c128-pair remain available. | campaign record section 12: K/V kernel time 4.61 to 1.14 ms; suite TTFT -3.20/-4.28 ms (BF16/FP8 KV). | None. |
| 4 | `6a9dd2df7` | feat(mesh-specialize): retain opt-in NInfer prefill quantization | MESH_SPECIALIZE_PREFILL_NINFER_QUANT defaults off; on and fp8-rows are opt-in. | campaign record sections 16 and 19: full trial +2.4/+0.6 ms prefill (BF16/FP8 KV); fp8-rows saved 0.67/0.85 ms but changed tokens on 25 of 26 pairs. | None. |
| 5 | `f7690611c` | perf(mesh-specialize): use the FP8 prompt split loop at 2048 keys | MESH_SPECIALIZE_PREFILL_ATTN_SPLIT_LOOP defaults to auto at 2048 visible keys on the admitted FP8 path; off and on override it. | campaign record sections 15, 17 and 18: median FP8 prefill -0.89 ms over 13 prompts and -5.38 ms at 16K in short pairs. Tokens were identical. | None; promotes the base split producer. |
| 6 | `190076440` | perf(mesh-specialize): merge native MTP decode bookkeeping | MESH_SPECIALIZE_MTP_DECODE_BOOKKEEPING defaults on; off selects the old launch sequence. | campaign record section 21: 9.97 to 2.00 target sampling launches per round; suite round -0.019/-0.018 ms (BF16/FP8 KV) at identical tokens and acceptance. | None; combines independent changes to the shared draft and target bookkeeping paths. |
| 7 | `a224cec04` | perf(mesh-specialize): tile NVFP4 prefill activation scales | MESH_SPECIALIZE_NVFP4_GATE_TILED_SCALES and MESH_SPECIALIZE_NVFP4_DOWN_TILED_SCALES default on for eligible routes. | campaign record sections 20 and 21: suite prefill -4.47/-4.24 ms (BF16/FP8 KV), with identical tokens and acceptance. | The opt-in NInfer prefill quantization change; the full trial must retain row-major scales. |
| 8 | `e437d848b` | perf(mesh-specialize): default FP8 draft decode to warp query | MESH_SPECIALIZE_MTP_FP8_WARP_QUERY defaults on with FP8 draft KV and off otherwise. | campaign record sections 25 and 28: 25.46 to 12.04 us per launch, bit-identical. Combined with the verify hoist, FP8 round time fell 0.019 ms on the suite. | None; uses the base warp-query entry. |
| 9 | `635e3f60b` | perf(mesh-specialize): hoist FP8 verify scale loads | MESH_SPECIALIZE_KV_FP8_VERIFY_HOIST_SCALES defaults on; off restores the original vector entry. | campaign record sections 25 and 28: 22.75 to 22.21 us at five rows, bit-identical. With warp query, suite FP8 rounds fell 0.019 ms. | None; the paired end-to-end measurement also includes the warp-query commit. |
| 10 | `9fe873bdb` | perf(mesh-specialize): alternate GDN verify state banks | MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE defaults on where admitted; off retains the in-place path. MESH_SPECIALIZE_MTP_SESSION_REUSE remains off by default. | campaign record section 28: -0.121/-0.118 ms per round and -7.82/-6.94 ms request minus TTFT (BF16/FP8 KV), with identical outputs and acceptance. | Base session reuse is already present; no earlier transfer commit is required. |
| 11 | `1f8276535` | fix(mesh-specialize): guard raw reads of banked GDN state | No new selector. The guard applies only with an alternate GDN bank current; MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE defaults on where admitted. | campaign record sections 31 and 32: the broad guard broke plain FP8; the narrowed guard restored it, with 16.345 vs 16.347 ms round time against the previous candidate. | The alternate GDN verify state banks change. |
| 12 | `e125c0c08` | feat(mesh-specialize): account for and verify alternate GDN state | MESH_SPECIALIZE_BENCH_GDN_STATE_DIGEST defaults off. Bank accounting follows MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE, on where admitted. | campaign record sections 28, 31 and 32: 150,994,944 alternate bytes; BF16 and FP8 committed digests match with split on and off. No speed claim. | The alternate GDN verify state banks change. The narrowed guard precedes this change in the tested build. |
| 13 | `ceec921b8` | fix(mesh-specialize): preserve unattributed PTX module ordering | No selector or default change. | campaign record has no measurement for this relocation. | None. |

## Feasibility work in progress

Commit `beb9afd17` holds the work that was uncommitted in the `codex/issue-1393-feasibility` worktree (29 files) on 2026-12-02. None of it was measured as a kept speed win; every new selector defaults off. It merged cleanly with the speed commits (four shared files auto-merged: `pdl.rs` and three KNOWLEDGE notes).

- **FP16 V round mode** for `MESH_SPECIALIZE_KV_V_FP16` (`kv_v_fp16_trial/round.rs`, `stream_forward/vf16.rs`, `attention_v_fp16*`): the campaign estimated about 5.6 ms of BF16 prefill; adoption was left to the owner.
- **FP8 prefill NInfer schedules:** `MESH_SPECIALIZE_FP8_PREFILL_RASTER=ninfer` (pair entry), `MESH_SPECIALIZE_FP8_PREFILL_N_TILE=ninfer` (triple entry; needs `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on`), and the two-stage pair producer `MESH_SPECIALIZE_FP8_PREFILL_PAIR_PRODUCER_S2=on`, each with an exactness check against the default path (`fp8-prefill-raster-check`, `fp8-prefill-n-tile-check`).
- **`TODO.md`:** engineering follow-ups, including an unreproduced FP8 tensor-map upload ordering issue, parity-gate tightening, and prefix-checkpoint budget handling.
- **Quality and parity scripts** in `.omo/notes/` and a `just/specialize.just` change.

At this commit the crate builds and its gates pass (host and Linux all-target checks, format, Linux Clippy with warnings denied, the console-print check, and the library tests). The experiments themselves were not run on a GPU after this commit.
