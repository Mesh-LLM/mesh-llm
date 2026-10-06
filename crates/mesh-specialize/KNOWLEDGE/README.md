# Specialized runtime knowledge

Start with [the implementation plan](../PLAN.md) and the
[feasibility assessment](../../../docs/design/assessments/issue-1393/README.md).

| Entry | Status |
| --- | --- |
| [NInfer A8 prefill port](findings/fp8-a8-prefill-port.md) | Default since 2026-10-05: 64x128x128 two-stage cp.async E4M3 MMA, token-identical to native FP8 prefill in timing runs, prefill +5-7% alone |
| [NVFP4 A4 prefill source port](findings/nvfp4-a4-prefill-port.md) | Default since 2026-10-05: 256x128x128 three-stage cp.async adaptation, token-identical to wide, prefill +12% alone |
| [Ninfer d44ab584 rebaseline 2026-10-04](evidence/ninfer-d44ab584-rebase-20261004/) | Shared GPU, serial greedy, 256 outputs: MTP0 BF16 decode 76.9/76.8/76.4/74.9/69.7 at 106/512/2K/8K/32K, prefill 3453-3555/10590/15200/14400/10797; MTP4 FP8 decode 150.0/195.8/223.0/184.3/235.5 |
| [Portssplit decode stack qualification 2026-10-03](findings/portssplit-qualification-20261003.md) | Default stack 2026-10-05: NInfer A8/A4 prefill MMA, 828/1142 prefill at 106/512 and 1205/1188 at 2K/8K; 62.4/62.2 decode, 2048-row stream ceiling (985/975 prefill at 2K/8K), with Ninfer MMA head, GDN fusions, SwiGLU A16 and auto decode-graph replay, 750/952 prefill at 106/512 inputs with chunked GDN prefill; sliced-K MMA head opt-in (+0.1%) (gate PASS NLL -0.156%, -0.117% vs Ninfer); GDN decode fusions opt-in, no gain. Quality gate PASS in decode mode (NLL -0.188% vs control, -0.149% vs Ninfer BF16, tail 0.033%, full-logit determinism); memcheck/synccheck 0 errors; whole-model racecheck OOM in four runs (32G/52G/56G, short prompt, kernel filter), NOT RUN; per-kernel racecheck/memcheck/synccheck of gdn_recurrent_ninfer, fp8_a16_decode and attention_split* clean; 59.7/59.5 decode tok/s; default since 2026-10-03 (token-identical to explicit env); wide NVFP4 prefill and native FP8 prefill (gate PASS, NLL -0.205%) default, prefill 603/579 tok/s |
| [Ninfer decode ports 2026-10-03](findings/ninfer-decode-ports-20261003.md) | Opt-in, timed, not scored: Ninfer FP8 A16 GEMV and register GDN recurrence each ~+10%; together 55.99/49.15 decode tok/s vs control 45.08/40.52 at 106/512 inputs |
| [Opt-in stream wirings 2026-10-03](findings/opt-in-stream-wirings-20261003.md) | Wired and timed, not scored or promoted: FP8 A16 decode +0.9%, NVFP4 SwiGLU A16 -35%, FP8 KV stage 1 +2.3% at 512, chunked GDN prefill +7%; wide NVFP4 prefill not wired into stream |
| [Stream native MTP speculation increments 1-5](findings/stream-native-mtp-speculation.md) | EOS stop `MESH_SPECIALIZE_SPECULATION_STOP=eos` GPU-run 2026-10-06: short chat prompt stops at 248046 at depth 1 and 4, chain and cursors equal; EOS as the pending token after prefill stops with 0 rounds; qwen-model-bench honors the stop for timed repetitions; memcheck and synccheck 0 errors; per-kernel racecheck 0 hazards except `nvfp4_a4_prefill` (timed out, not covered). qwen-model-bench `MESH_SPECIALIZE_SPECULATION=mtp1|mtp4` (opt-in) GPU-run 2026-10-06: 65.1/59.0 tok/s at 106 tokens, 73.9/88.9 at 512, vs 62.4/62.2 plain, chain equal. Inc3 record+fold rollback GPU-run 2026-10-05: bitwise under exact profile, verify-argmax chain equal on default stack, 24.8-38.2 tok/s vs 62.2 plain. Inc2 loop GPU-run 2026-10-05: fails greedy equivalence (divergence at 26-63) and runs 19-39 tok/s vs 62 plain. Inc1 GPU-checked 2026-10-05: bitwise rollback under exact profile; default stack token-equal, state bytes differ by row-count kernels. Stream multi-row verify with per-row decode head, hidden export, GDN snapshot/restore, cursor rewind, `qwen-stream-verify-check`; no admission |
| [Stream verify small-T projections](findings/stream-verify-small-t.md) | Default since 2026-10-05: NInfer A16 SIMT FP8 for 2..=4 verify rows, sliced-K FP8/NVFP4 at 5 rows and NVFP4; MTP speculation 65/59/74/88 tok/s vs plain 62.3; chain-equal; no oracle/sanitizer yet |
| [Native MTP independent stem diagnostic](findings/native-mtp-stem-diagnostic.md) | Implemented; bounded pre-FC and conditional inputnorm checks pass normal/memcheck/synccheck; racecheck times out; N5 T1/T5 QKV split-schedule divergence now checked structurally (n5check-20261005-a passes); no independent T5 arithmetic reference; FC unresolved and admission CLOSED |
| [Target batch versus ordinary decode](findings/target-batch-decode-qualification.md) | All 20 bounded N1..5 normal/memcheck/racecheck/synccheck cells pass exact all-layer/full-logit/state/cursor/continuation checks, combining 16 B passes and four C retries; prior timeouts retained; native draft arbitrary activations, real native MTP depths1/4, full-state rejection/EOS, quality, and matched timings remain open; no native MTP or throughput admission |
| [Native MTP Q8 FC resident qualification](findings/native-mtp-q8-fc-resident.md) | Real packed FC passes eight sparse/bounded dense C4/T1 and C8/T5 cases, exact all-row BF16 with two poisons, normal and all three sanitizers; arbitrary activations, complete native MTP and whole-model parity remain open |
| [Native MTP Q8 attention/MLP projections](findings/native-mtp-q8-projections.md) | All 16 bounded real-parent cases pass exact two-poison BF16 checks under normal, memcheck, synccheck and partitioned racecheck; original timeout retained; no native MTP or throughput admission |
| [Native MTP packed views](findings/native-mtp-views.md) | Checked parent-plane selection and CPU indexed head step; separate real Q4 qualification now passes bounded full-shortlist GPU checks; full native MTP remains open |
| [Native Q4 operator qualification](findings/native-q4-operator-qualification.md) | Synthetic cases and real 131,072-row packed head pass normal and all three sanitizers; exact FP32/BF16, two poisons and signed target remap pass with unchanged FP64 bound; arbitrary activations and complete native MTP remain open |
| [Three-stage FP64 attention](findings/attention-staged-fp64.md) | Implemented, unqualified: exact-order M1 score/serial-scan/value stages, persistent linear workspace, sanitizer-safe trial scope; default unchanged |
| [Isolated unrolled FP64 exponential](findings/attention-unrolled-fp64.md) | Implemented, unqualified: original attention schedule, explicit scalar coefficients, raw-bit helper/control/oracle trials; default unchanged |
| [Exact-order FP64 warp attention](findings/attention-warp-fp64.md) | Implemented, unqualified: M=1 four-shard warp schedule, strict control bits plus independent oracle; graph rejected, default unchanged |
| [Exact FP8 vector16 decode](findings/fp8-exact-vector16.md) | Implemented, unqualified: explicit exact M=1 vector-load schedule, independent oracle/control trial; default unchanged |
| [FP8 activation quantization reuse](findings/fp8-quantize-reuse.md) | Opt-in; operator checks and three sanitizers pass; [short combined qualification](findings/exact-candidates-model-qualification.md) matches saved logits/tokens/all checked state and all 256 generated tokens; combined decode 45.10/40.53 tok/s at 106/512 inputs; default unchanged |
| [Combined long-context schedules](findings/combined-long-context-qualification.md) | Combined decode 29.8945/14.0600 tok/s at 2048/8192 inputs with 512-row chunks and 32 outputs; cross-mode tokens match, full-logit/state and partition comparisons NOT RUN; original comparison failure retained, separate offline check passes; no synchronized matched Ninfer serving comparison, source/service-binary correspondence unverified |
| [Direct Ninfer source](optimizations/direct-ninfer-source.md) | Original .ninfer file executes target-only; all1589 canonical/GPU hashes match; bounded model checks/sanitizers and49K-position scoring pass; no throughput parity |
| [Native representation contract](findings/ninfer-import-contract.md) | Exact source layouts, FP8 embedding/F32 GDN compatibility, reversible transforms and remaining arithmetic differences |
| [NInfer BF16 prompt attention](optimizations/prompt-attention-ninfer.md) | Default since 2026-10-04: FA2 64x64 tensor-core port for rows>=9 (`baseline` restores old path); prefill 646/799 tok/s at 106/512, standalone check and all sanitizers clean, decode-mode score PASS with fused residual |
| [BF16 split attention v2](optimizations/attention-v2.md) | Implemented, unqualified: split-decode opt-in wired to legacy/stream, exact larger prefill, independent FP64 trial; no default change |
| [Split-decode quality failure](findings/split-decode-quality.md) | Real-decode four-stream smoke: 1,024 targets; Top-1 0.921875 < 0.98 and Chinese/English-long mean-KL gates fail despite improved NLL; deterministic candidate repeat, remains opt-in; not whole-12K quality, generation NOT RUN, no MTP claim |
| [A16 head schedule](optimizations/a16-head-schedule.md) | 37 GPU cases and sanitizers pass; head-only model checks pass, no ordinary-decode speedup, quality still open |
| [NVFP4 prefill pipeline](optimizations/nvfp4-prefill-pipeline.md) | Wide32x128 passes operator sanitizers and tested exact model comparisons; shared-GPU prefill medians improve about6%, remains opt-in |
| [Ordinary decode graph plan](findings/ordinary-decode-graph-plan.md) | Superseded design; implemented as StreamForward and whole-model graph replay |
| [Opt-in whole-token decode graph](optimizations/decode-graph.md) | Default `auto` since 2026-10-04: captures M=1 once, replays with device position; +1.5% decode, bit-identical, memcheck/synccheck clean; KV FP8 falls back to eager |
| [StreamForward single-stream execution](optimizations/stream-forward.md) | Bit identical to legacy on two prompts; decode 20.35→26.48 (106 inputs) and 15.07→18.17 (512); bounded sanitizers pass; graph replay exact but <1% faster, racecheck incomplete; opt-in |
| [Source-faithful decode port plan](findings/ninfer-source-faithful-port.md) | Active plan for porting pinned Ninfer decode/MTP schedules with attribution; bounded stem diagnostic implemented; source-faithful arithmetic and complete qualification pending; native MTP admission CLOSED |
| [Native MTP packed-parent residency](findings/native-mtp-residency.md) | Packed parents resident and read back exactly under normal and memcheck; operators and admission separate |
| [Native MTP Q8 FC port](findings/native-mtp-q8-fc-port.md) | Sliced-K source port record; qualification lives in the synthetic and resident FC entries |
| [Native MTP Q8 FC synthetic qualification](findings/native-mtp-q8-fc-qualification.md) | Six synthetic cases pass GPU qualification; real weights covered by resident FC entry |
| [Offline Ninfer artifact preservation](optimizations/ninfer-artifact-import.md) | Paused byte-preserving bundle assembler; not executable and not deployed |
| [Matched Ninfer reference](findings/ninfer-matched-20260928.md) | MTP0 BF16 KV: 76.3 decode tok/s at short prompts; fixture IDs match extracted assets; slice PPL 5.057 |
| [Teacher-forced scoring](optimizations/teacher-forced-scoring.md) | 49,148 targets scored; exact control close to Ninfer NLL; native FP8 and online attention fail fixed agreement gates, remain experimental |
| [Decode scorer qualification](findings/decode-scorer-qualification.md) | Scorer-only GPU smoke passes eight steps with exact default/explicit prefill and same-profile decode repeatability; [successful B evidence](evidence/decode-scorer-20260930/decode-scorer-trial-20260930-b/runs.log) and [failed A CLI evidence](evidence/decode-scorer-20260930/decode-scorer-trial-20260930-a/score-default.log) retained; historical full-logit comparison NOT RUN, no arithmetic candidate, full-corpus quality completion, promotion, or MTP execution |
| [Exact GPU greedy selection](optimizations/gpu-greedy.md) | Device and resident checks plus three sanitizers pass; short timing change below1%, no stable speedup established |
| [Tiled online attention](optimizations/feature-f05-attention.md) | Opt-in; short checks pass, strict128-row partition fails at NVFP4 rounding boundary; two longer answer checks are limited smoke evidence |
| [Ninfer runtime deep dive](findings/ninfer-runtime-deep-dive.md) | Complete-source execution comparison; workspace/stream ordering first, then GPU selection/graphs, shape-specific kernels, and long-context algorithms |
| [Ninfer model format](findings/ninfer-model-format.md) | Pinned packer/consumer analysis; row-major FP8, swizzled NVFP4 scales, provenance gaps and isolating experiments |
| [Ninfer feature parity](findings/ninfer-feature-parity.md) | Parent source assessment of ten performance mechanisms, honest measurement gaps and one owner per feature |
| [Resident MTP continuation](optimizations/mtp.md) | Independent head, exact target output/state, forced accept/reject and all sanitizers pass; text timing is acceptance-dependent, final set contended |
| [Larger prefill continuation](optimizations/larger-prefill.md) | Exact tensor-core prefill retained: 259.38 at 128 inputs / 296.58 at 512; partition and sanitizer checks pass |
| [Dedicated decode continuation](optimizations/dedicated-decode.md) | Exact grouped-dot decode retained: 25.26 short / 22.37 after 128 inputs; independent checks and all sanitizers pass |
| [Performance iteration](optimizations/decode-projections.md) | Matched medians: 20.07 short decode, 18.15 after128 inputs, 136.83 prefill tokens/s; exact checks, sanitizers and memory-release checks pass |
| [Ninfer source comparison](findings/ninfer-performance-comparison.md) | Pinned shape dispatch, GEMV, tiling, fusion and graph/workspace differences; parity remains open |
| [Full-decode kernel profile](findings/model-profile.md) | Control/profile logits and state exactly agree; FP8 projections account for 83.39% of short-prefix event time |
| [First model timing](findings/model-timing-20260927.md) | Raw-token 128-token prefill 19.2 tokens/s, decode 1.55 tokens/s; 135 positions exercised, no matched Ninfer comparison |
| [Resident full model](findings/resident-model.md) | One/two-token hidden/logit fixtures bit exact; two-token state equivalence and all three sanitizers pass; wider quality/context pending |
| [Resident decoder connection](findings/resident-decoder.md) | Resident GDN and attention blocks, whole/chunk/token state equivalence and sanitizers pass; full decoder pending |
| [Resident FP8 MLP](findings/resident-fp8-mlp.md) | Layers 56/63 one/17-token scalar comparisons and three sanitizers pass; reference-free device execution |
| [Persistent residency](findings/persistent-residency.md) | All 1,620 text weight hashes, 131K-capacity state allocation, entry operation and sanitizers pass; full model pending |
| [Initial constraints](findings/initial-constraints.md) | Original assessment; execution evidence now in probe entry |
| [Assembly inventory](asm-inventory.md) | NVFP4 probe executed and numerically checked |
| [Baseline harness](findings/baseline-harness.md) | 18 focused tests and successful live baseline |
| [Ninfer baseline](findings/ninfer-baseline-20260926.md) | Nine measured requests; tested through 42,837 input tokens |
| [Rust NVFP4 probe](findings/rust-nvfp4-probe.md) | 4,096 exact output matches on RTX5090 |
| [Remaining instruction qualification](findings/instruction-qualification.md) | 29 GPU cases pass; three sanitizer tools clean |
| [Representative kernels](findings/representative-kernels.md) | 14 GPU cases pass; preliminary timings; sanitizer recovery complete |
| [CUDA-library reference](findings/cuda-library-reference.md) | 14 independent cuBLAS cases pass; runtime library has no cuBLAS references |
| [Model identity selection](findings/model-identity-selection.md) | Exact policy and legacy fallback; resident discovery/startup pending |
| [Selected CUDA device admission](findings/selected-device-admission.md) | Occupied/free 5090 and wrong-GPU 3080 trials pass; startup integration pending |
| [Mspec format](findings/mspec-format.md) | Reader/writer and content identity pass macOS/Linux tests and low-descriptor checks |
| [Pinned checkpoint intake](findings/checkpoint-intake.md) | Real Carrack import/readback passes: 1,635 tensors, 22.52 GB; model execution pending |
| [Qwen entry operation](findings/qwen-entry.md) | All 1,635 tensor metadata entries match; 696,320 real-weight embedding/norm values pass on GPU; sanitizers clean |
| [Qwen projections](findings/qwen-projections.md) | Resident FP8 QKV/Z and BF16 A/B pass 296,640 real outputs and all three sanitizers |
| [Causal convolution](findings/causal-convolution.md) | 184,320 real outputs pass; whole/chunk/token state exactly agrees; all three sanitizers clean |
| [GDN normalization and gates](findings/gdn-preparation.md) | 73,728 real Q/K and 2,592 gate values pass; all three sanitizers clean |
| [GDN recurrence](findings/gdn-recurrence.md) | 110,592 real outputs and recurrent state match scalar exactly; partition equivalence and sanitizers pass |
| [GDN output](findings/gdn-output.md) | 110,592 gated-norm and 92,160 output-projection values pass component bounds; sanitizers clean |
| [Post-attention operations](findings/post-attention.md) | 92,160 residual/norm values and both MLP input quantizations pass; sanitizers clean |
| [Layer-zero MLP](findings/qwen-mlp.md) | 718,848 matrix outputs, SiLU product and final residual pass component checks; sanitizers clean |
| [FP8 decode linear-add](findings/fp8-a16-linear-add.md) | Default since 2026-10-04 (`separate` restores old path): stream M=1 port of NInfer linear-add for FP8 out/down; decode 60.43/60.27 tok/s, whole-model memcheck/synccheck clean, no standalone racecheck, decode-mode score PASS |
| [NVFP4 A16 SwiGLU](findings/nvfp4-a16-swiglu.md) | Opt-in legacy one-row decode candidate and independent operator checker; build, GPU, quality, sanitizer, and timing qualification pending |
| [Full attention layer](findings/full-attention-layer.md) | One/17-token complete block and independent layer/state comparisons pass fixed budgets; sanitizers clean; full model pending |
| [Causal attention and KV](findings/causal-attention.md) | 110,592 real outputs pass; whole/chunk/token outputs and KV bits agree; sanitizers clean |
| [Full-attention preparation](findings/attention-preparation.md) | 258,048 layer-3 projection and 129,024 prepared Q/K values pass; all sanitizers clean |
| [Whole GDN layer reference](findings/whole-gdn-layer.md) | Independent real-weight CPU layer comparison passes all token/history/head budgets; full model remains pending |
| [Prebuilt core target mismatch](dead-ends/prebuilt-core-target-mismatch.md) | Resolved by rebuilding core; emitted PTX executed |
| [Racecheck timing repetitions](dead-ends/racecheck-timing-repetitions.md) | Failed with host OOM; bounded check-only recovery passed |

New entries belong in `findings/`, `pitfalls/`, `optimizations/`, `dead-ends/`,
or `ah-ha/` according to their subject. Each entry records status, exact model and
recipe, GPU architecture, driver/toolchain, clocks, commit, reproduction command,
expected/observed result, evidence location, and a durable rule. Use `not measured`
or `not applicable` explicitly when appropriate. Optimization entries need measured
before/after results. Superseded entries retain a link to their replacement.
