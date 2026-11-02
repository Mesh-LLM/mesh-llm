# Exact next FP8 prompt-attention experiment

## Recommendation

Try one operand-address delta: express the FP8 QK `ldmatrix.x4` addresses as four precomputed per-lane bases per operand plus compile-time byte immediates. Keep the current two-bank A/B preload schedule, fragment mapping, MMA sequence, scales, softmax, PV, staging, and barriers unchanged. This is an EXACT candidate by address equivalence, not a measured speedup or a qualified implementation.

The pinned NInfer source does **not** support a new QK/PV software-pipeline proposal: Rust already implements its next-fragment-before-current-MMA schedule. The concrete remaining source difference is how QK addresses reach the load asm. Rust computes a full `fp::swizzle(row, byte)` expression at each call into a register-address-only load wrapper. NInfer separates per-lane bases from contraction-step offsets. Rust PV already uses four swizzled bases and immediate operands, so leave PV alone.

No product source changed. No Cargo, PTX generation/assembly, SSH, GPU, git, service commands, or installs ran. This note is the only new artifact. `kb: none`: this bounded proposal references existing knowledge without changing product behavior.

## Evidence actually read

Rust paths below are relative to `crates/mesh-specialize/`. NInfer reference is the supplied local copy `/tmp/ninfer-2c94555b-mxfp8_tiled_mma.cuh`, identified by the caller as pin `2c94555b8a74c3feff25df8a50b767c22961e559`. The file was read in full; provenance was not independently checked against an upstream checkout.

- `.omo/notes/prefill-attn.md`: historical 87 MOV / 41 IADD versus NInfer 22 / 22, equal 64 QMMA / 40 LDSM in QK, and equal occupancy. Those are retained historical claims, not fresh SASS measurements. The underlying remote SASS/profiler artifacts were not accessible within this read-only assignment and were not revalidated. Instruction counts alone do not establish a critical-path bottleneck.
- `KNOWLEDGE/findings/prompt-q-bank-conflicts-20261031.md`: rejected STS.64 prologue candidate, paired median 0.9992 at 8K and about 1.000 at 32K. Do not retry it. Its reported timings and conflict attribution are historical, not rerun here.
- `KNOWLEDGE/findings/prefill-8k-attribution-20261101.md`: the 79.7 versus 76.1 ms attention comparison is **BF16 KV**, not a measurement of this FP8 candidate. It cannot establish this candidate's budget.
- `kernels/nvptx/attention_prompt_fp8_mma_v2_ops.rs:92-129`: full Q/K swizzles, paired B x4 loads, two banks, next-step preloads, and unchanged score scaling.
- `kernels/nvptx/attention_prompt_fp8_mma_ops.rs:14-16`: FP8 byte swizzle definition.
- `kernels/nvptx/attention_prompt_ops.rs:159-172`: current x4 wrapper accepts one register address. `:65-67` provides the algebraic base-plus-XOR address form.
- `kernels/nvptx/attention_prompt_pipelined.rs:44-62,89-128`: existing Rust precedent for an x4 load with a const immediate and four lane bases. Its Q/K bases describe **BF16 rows of 512 bytes**, so those bases cannot be reused for FP8 Q/K rows of 256 bytes.
- `kernels/nvptx/attention_prompt_fp8_mma.rs:93-112`: PV already has a two-bank x4.trans pipeline with const offsets. Per output accumulator it contracts K=0,1,2,3 in that order.
- NInfer `:116-134,243-294`: precomputed Q/K lane terms, the same double-bank QK pipeline, eight contraction steps, four paired B loads per step, and eight MMAs per step.
- NInfer `:402-438`: flattened PV loop with 64 x4.trans loads and two MMAs per load, the same per-accumulator K order as Rust. `:114,212,296,438` contains two barriers outside and two inside the tile loop. There is no barrier-count advantage to port.

NInfer's included implementation of `common::swizzle_xor_address` was not supplied/read. The exact equivalence proof below uses the inspected Rust swizzle, not an assumption about that missing header. NInfer's inspected call sites establish its base/offset organization.

## Exact old and new pseudocode

All indices below are compile-time unrolled where the current code unrolls them. `LD4` denotes the existing non-transposed x4 instruction, with unchanged output register order. `N` in `load_step` takes 0,2,4,6. `shared` is the same dynamic shared base.

Current address and load path:

```text
qr = warp*16 + (lane&7) + ((lane>>3)&1)*8
kr = (lane&7) + (lane>>4)*8
qb = (lane>>4)*16
kb = ((lane>>3)&1)*16
swz(row,byte) = row*256 + (((byte>>4) ^ (row&7))<<4) + (byte&15)

load_step(S,bank):
    a[bank] = LD4(register_address = shared + swz(qr,32*S+qb))
    for N in [0,2,4,6]:
        pair = LD4(register_address = shared+32768+swz(kr+8*N,32*S+kb))
        b[bank][N]   = pair[0:2]
        b[bank][N+1] = pair[2:4]

load_step(0,0)
for S in [0,1,2,3,4,5,6,7]:
    if S+1 < 8: load_step(S+1,(S&1)^1)
    for N in [0,1,2,3,4,5,6,7]:
        score[N] = mma_mxf8(a[S&1],b[S&1][N],score[N])
# Existing post-QK qs/ks multiplication follows unchanged.
```

Proposed replacement changes only the address inputs to `load_step`:

```text
# Compute once per CTA thread before the visited-key-tile loop.
# Eight total u32 bases, not the BF16 LaneBases Q/K values.
for L in [0,1,2,3]:
    qbase[L] = shared + qr*256 + (((32*L)|qb) ^ ((qr&7)<<4))
    kbase[L] = shared + 32768 + kr*256 + (((32*L)|kb) ^ ((kr&7)<<4))

load_step(S,bank):
    const L = S&3
    const HI = (S>>2)*128
    a[bank] = LD4(base_register=qbase[L], immediate=HI)
    for N in [0,2,4,6]:
        pair = LD4(base_register=kbase[L], immediate=HI+N*2048)
        b[bank][N]   = pair[0:2]
        b[bank][N+1] = pair[2:4]

# Identical initial load, bank alternation, preload placement, MMA loops,
# score initialization, and qs/ks multiplication from the old pseudocode.
```

Use a const-offset x4 asm operand of the existing form `[{base} + {off}]`; passing `base + OFF` back through the current register-only wrapper would not test the intended delta. A narrow QK load wrapper and eight local bases suffice. Do not introduce a general attention layout abstraction or modify shared BF16 `LaneBases`.

### Equivalence and limits

For every S=0..7 and byte selector b in {0,16}, `byte=32*S+b` is 16-byte aligned, so `byte&15=0`. Split S as `4*H+L`. The row XOR touches only bits 4..6, and b touches bit 4; bit 7 from `128*H` is disjoint. Therefore:

```text
swz(row,32*S+b)
 = row*256 + (((32*L)|b) ^ ((row&7)<<4)) + 128*H
swz(kr+8*N,32*S+kb)
 = swz(kr,32*S+kb) + 2048*N
```

The second identity holds because adding 8*N leaves the row's low three bits unchanged. These identities cover every load address from the current initial and alternate-bank preloads. Alignment, row ownership, fragment words, and destination register order remain identical. For each `score[N]`, the MMA chain is still S=0,1,2,3,4,5,6,7. No FP32 operation or reduction is reassociated. PV retains its original four-step accumulator chain.

This is operand-address specialization, **not** moving tensor/LSU instructions earlier, changing copy policy, or reviving the caller-excluded instruction-hoist trial. It intentionally leaves the already-matching double-bank schedule alone.

The compiler may already canonicalize some or all of these expressions. Eight persistent bases can increase register pressure or introduce more MOVs, especially with 128 live PV accumulator floats. No source-only analysis proves fewer SASS instructions, and neither the historical 87/41 count nor the NInfer source proves these particular address expressions caused the excess. Reject the candidate if assembly shows no useful address-path reduction or any spills. Do not follow a failed result with an expanded optimization search under this proposal.

## Entry points and blast radius

Directly changing the shared `v2_ops::scores` signature/body reaches these inspected call sites:

| Producer entry | Source call | Consequence |
| --- | --- | --- |
| `attention_prompt_fp8_mma_v2_k_rotated` | `attention_prompt_fp8_mma_v2.rs:70` | Legacy opt-in v2 QK, with its distinct partition/softmax behavior |
| `attention_prompt_fp8_mma_v3_k_rotated` | `attention_prompt_fp8_mma_v3.rs:70` | v3 non-vector-I/O control QK |
| `attention_prompt_fp8_mma_v3_k_rotated_vio` | `attention_prompt_fp8_mma_vio.rs:159` | Vector-I/O v3 producer QK |

The callers must compute/pass FP8 Q/K bases before the tile loop if implementing the proposal literally. Keep a genuinely old-address control producer in the qualification build: changing this shared helper for both control and candidate would invalidate an exact A/B comparator. The existing vector-I/O checker compares v3 against vio in one module, so it cannot alone detect a common-helper regression after both are changed.

V1 uses its own `scores` and is outside this change. BF16 prompt, decode, verification, merge, Q quantization, cache encoding/layout, launch ABI, split policy, 256-thread block, 99,072-byte shared allocation, and the shared PV helper are outside the candidate. The inspected callers keep two barriers outside and two inside the tile loop; do not alter them. Validate each affected producer against **its own** old entry, rather than demanding v2/v3 equality across different partition/softmax rules.

## Required gates before acceptance

These are required future parent/operator actions, not executed results.

1. **Address/operator proof.** Exhaustively compare old/new address integers for all eight warps, 32 lanes, eight S values, and four paired N values, including alignment and Q/K arena bounds. Then compare non-empty work, merged BF16 output, and raw FP32 planes byte for byte against frozen old-address controls. Retain an independent FP64 oracle and intact guards. The read `src/kernels/cuda/prefill_attn_vector_io_trial.rs:26-66,108-116` already covers rows 9/64/513/2048, past 0/2047/8191/30719, splits 1/selected/8, poisoned output buffers, guards, and an oracle. Reuse that case structure but compare separate address variants, not two newly changed consumers of one helper. Add tile-edge rows 127/128/129, initialized-prefix/capacity tails, zero queries, and empty split partitions to expose stale fragments, address carries, and causal/fringe mistakes. Require exactness for each affected producer.
2. **Code-generation/resource gate.** Through the repository's authorized `just` build lane, on the qualification toolchain and SM120a, inspect generated PTX and SASS for the actual candidate entry. Confirm eight steps, 64 QK MMAs, 40 QK LDSM, unchanged fragment/register ordering, and const-offset load addresses. Inspect address arithmetic/MOV counts and dependency chains, not just total instruction count. Require zero stack/spill/local bytes, unchanged dynamic shared size and launch bounds, no occupancy regression, and clean required host checks. A register-only syntactic rewrite without a beneficial emitted address-path delta is not a successful experiment.
3. **Safety gate.** Run the operator comparison and a real multi-tile FP8 model case under memcheck, racecheck, and synccheck, scoped to candidate producer/merge as appropriate. Cover full/fringe tiles, next-tile prefetch, empty partitions, and initialized-prefix boundaries. Preserve all wait/commit/barrier placement. Record actual diagnostics and exact-output verdicts separately; a historical memcheck-only drift claim does not waive a new failure.
4. **Performance/identity gate.** Under the parent's exclusive GPU qualification controls, run alternating old/new pairs on identical 8K and 32K FP8 prompts with fixed chunk/split selection, source-bound binaries, identical noncandidate selectors, and retained generated IDs, rounds, and acceptance. Require within-arm determinism and cross-arm identity. Report producer and merge separately, target prefill, and full request timing; synthetic operator CUDA-event timing is not model prefill. Retain at least seven 8K pairs and the existing 32K comparison protocol, with paired ratios/spread and actual launch identities. Use a matched profile to confirm address/issue work fell without increasing shared stalls or reducing tensor issue density. Accept only a repeatable end-to-end benefit without regression; otherwise record rejection and stop.

## Verdict

One minimal EXACT operand-address candidate is supported by current source and explicit algebra. A speedup, current instruction-count reduction, or GPU safety pass is **not established**. No alternative scheduling candidate is justified by this comparison: both QK and PV already match the pinned NInfer preload order, and both have two in-loop and two out-of-loop barriers.
