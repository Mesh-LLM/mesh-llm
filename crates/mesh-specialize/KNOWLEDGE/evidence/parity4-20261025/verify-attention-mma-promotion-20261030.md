# Verify attention grouped MMA (BF16): promotion evidence (2026-10-30)

Candidate: `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA` (`attention_split_fine_bf16_mma[_position]`,
2 QK producer warps + 4 channel-half PV consumers, NInfer live split partition (85 targets on
RTX 5090), parallel natural merge `fp8_kv_verify_v2_merge`). Default after this commit: `on`;
`off` keeps the v2/v1 partial kernel as the explicit control. BF16 KV only; FP8 KV unaffected.
Arithmetic class: CHANGED (split boundaries, reduction order, merge).

## Performance (Carrack GPU0, BF16, MTP4, pg19-8k, 256 outputs, 7 alternating pairs)

Evidence `/data/parity4-evidence-20261025/vattn-20261029`: verify ms/round ratio on/off median
0.9487 (0.9485-0.9492), wall ms/round 0.9571 (17.96 -> 17.19). Rounds 98 -> 85 (acceptance
shift; per-round time is the comparable metric). Operator check (FP64 oracle) passed.

## Quality (verify-path and decode-path NLL vs exact control; limit +0.1%)

Evidence `/data/parity4-evidence-20261025/vattn-nll-20261030` (quality-candidate.sh, BF16):

| Context | verify NLL | decode NLL | delta vs current default (verify) | repeat |
|---|---|---|---|---|
| 512 | -0.447% | -0.455% | +0.013 pp | byte-identical |
| 4096 | -0.499% | -0.495% | -0.001 pp | byte-identical |
| 8192 | -0.483% | -0.465% | -0.016 pp | byte-identical |

Decode path does not run verify attention (decode deltas 0.000 pp).

## Safety

The first sanitizer run found a real defect: graph synccheck reported 6016 "Barrier error
detected. Divergent thread(s) in block" at `attention_split_fine_bf16_mma_position+0x2d30`
(`/data/parity4-evidence-20261025/vattn-san-20261030`). LLVM tail-duplicated the single
`bar.sync` between the producer store branch and the consumer load branch in `shared_scores`
into both arms (`@!P4 BAR.SYNC` vs `@P4 BAR.SYNC`). Fixed by removing the branch around the
barrier (every warp stores; consumers write to an unread 4 KiB scratch; every warp reloads the
producer words). 208 registers (was 207), 0 stack, 0 spills, 48 KiB shared.

Fixed bundle results (`vattnfix3-20261030`, `vattnfix-eager-20261030`; racecheck filtered to
the candidate kernels because whole-model racecheck exceeded host memory):

| Tool | graph auto | graph off |
|---|---|---|
| synccheck | 0 errors | 0 errors |
| racecheck | 0 hazards | 0 hazards |
| memcheck | 0 errors | 0 errors |

Old vs fixed bundle, 3 alternating pairs: generated IDs identical in all pairs, deterministic,
85 rounds each; verify 14.31 vs 14.31 ms/round (fix is free).

Host gates on the promoted tree: cargo fmt --all --check, mesh-specialize lib tests (1830
passed), clippy -p mesh-specialize -p xtask --all-targets -D warnings.
