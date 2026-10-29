# Inactive vector FC K64 candidate

Current-control follow-up, 2026-10-26: the model's default draft prompt FC is
the C8 window kernel, not the older R64T128 control used by the first vector
diagnostic. The checker now runs the same independent exact dyadic fixtures
against all three kernels and records seven alternating timing triples,
including `current_window_us` and its actual resources. Window launch geometry
is `[320,ceil(tokens/5),1]`; wide/vector geometry remains
`[80,ceil(tokens/128),1]`. A win against the older wide kernel alone cannot
justify a model trial. The already queued tool predates this added control;
its results retain their original scope. Linux check/Clippy and native tests,
both Clippy runs, and the immutable release build pass. The updated hardware
checker is queued in `fc-vector-actual-window-control`. Actual timing and
exactness remain pending. No model selector or promotion is added.

2026-10-25. Parent checkpoint: PTX compilation, native host tests, both Clippy
gates, and release diagnostic build passed. GPU operator proof is queued. The
actual new entry has no `.local`, `ld.local`, or `st.local` PTX sites; this is
not yet a measured CUDA register/spill result. Its PTX contains four vector-load
and six vector-store instruction sites. Original R64T128, K64, ordinary FP8
decode, and NVFP4 down entry bodies are unchanged after local-label normalization.
PTX SHA256 is `b6ff5218309955d69d37d4831ffebb95b900d376eeba87cdc8ddfa7f0969f6e8`.
No runtime, bit-identity, sanitizer, or performance result is claimed. The parent
owns integration and real-operator/model qualification. The only new source is
`kernels/nvptx/native_mtp_q8_fc_vector.rs`; this receipt is the other owned file.
No existing file, selector, registry, CLI, host interface, test, build manifest,
PTX artifact, service, or remote checkout is changed. No child or commit was made.

## Diagnosis and intended change

Read `native_mtp_q8_fc_r64t128.rs`, its `instructions.rs` and `staging.rs`,
`reference/native_mtp_q8_fc_r64t128.rs`, this directory's
`fc-assembly-observations.md`, and
`../../findings/mtp-fc-k64-staging-20261025.md`.

The previous K64 candidate is a real negative, not a baseline to promote. Its
paired model draft prefill ratio was 1.3758 against Window, request wall 1.0140.
The inspected historical cubin had 102 registers and no stack for K64, but
scalar byte/halfword staging and 128 static ISETP.EQ.AND sites. That cubin is
not a source-bound build of this candidate. Runtime-indexed accumulator updates
remain a hypothesis for the predicate ladders, not a proved bottleneck.

This candidate explicitly copies code and activation tiles with
`ld.global.v4.b32` / `st.shared.v4.b32`. Eight named four-component accumulator
fields replace indexed fragment traversal. Eight explicit const-generic consume
and store calls, and four explicit component FMAs/stores, remove runtime array
selection from consume/store source. Weight fragments for both K16 halves are
loaded and converted once per lane/G32 and reused for all eight token fragments.
No source loop selects an accumulator, component, or weight fragment.

The transfer schedule is synchronous. There is no cp.async, split-K, scaled-BF16
weight representation, arithmetic reassociation, or additional scratch.

## ABI and launch contract

Exported standalone symbol:

```text
native_mtp_q8_fc_vector_k64(
    codes: *const u8, scales: *const u16, input: *const u16,
    output: *mut u16, tokens: u32)
grid = [80, ceil(tokens/128), 1], block = [256, 1, 1]
K = 10240, N = 5120, tokens = 1..=2048, NVPTX64 sm80+
```

Pointer order and element layouts are unchanged. Codes are the complete row-major
signed-i8 bit plane `[5120,10240]`; scales are FP16 `[5120,320]`; input and output
are BF16 `[T,10240]` and `[T,5120]`. All planes are initialized where read, live
through completion, and disjoint; output is writable and has no competing writer.
Inputs, scales, and intermediates must be finite. Signed/zero scales are valid.

**Alignment precondition is stronger than the old entry:** codes and input bases
must be 16-byte aligned. Scales/output retain two-byte alignment. No unaligned
fallback is provided. The parent must check existing device views, including any
suballocation offsets, before launch. There is no padding or repacking requirement.

This file imports only `core::arch::asm` and owns all narrowly named helpers.
No private sibling visibility changes are needed. It is deliberately absent from
the compilation root and dispatch; no environment selector invokes it today.

## Shared memory and guards

One `.shared .align 16 .b8 fc_vector_k64[20992]` allocation holds two G32 slots
at byte offsets 0 and 10496. Each slot contains:

| Byte range | Contents |
| --- | --- |
| 0..2048 | 64 rows x 32 signed code bytes |
| 2048..10240 | 128 tokens x 32 BF16 activation words |
| 10240..10496 | 64 decoded FP32 scales |

Dynamic shared memory is zero. Static source allocation is 20992 bytes; actual
JIT function attributes and offline allocation rounding remain unmeasured.

For codes, threads 0..127 each copy one 16-byte vector: row `tid/2`, byte
column `32*g + 16*(tid%2)`. No vector crosses a row or group. Scales use one
FP16 read and one FP32 shared store per thread 0..63.

For activations, each thread handles vectors `tid` and `tid+256`. Vector v maps
to local token `v/4`, BF16 column `32*g + 8*(v%4)`, shared byte `2048+16*v`.
The token mask encloses pointer formation and vector loading. An inactive token
gets four explicit zero words in shared memory, without forming an input pointer.
Even T1 requires only its exact active allocation. Row strides 10240 bytes for
codes and 20480 bytes for input, group strides 32 and 64 bytes respectively,
and all vector offsets preserve 16-byte alignment. Slot stride 10496 also does.

Every slot byte read is initialized by a unique loader. Both slots are staged
before the uniform first barrier. All warps consume group 2p then 2p+1, and all
reach the second barrier before either slot is reused. There are 160 iterations
and 320 CTA barriers, with no early return or divergent MMA/barrier path.

The output map is unchanged. For lane l, warp w, const fragment f and component i:

```text
token = token0 + (w%2)*64 + f*8 + (l%4)*2 + i%2
row   = row0 + (w/2)*16 + l/4 + (i/2)*8
```

Each CTA covers 64 rows by 128 tokens exactly once. The component store checks
`token < T` before forming its pointer. Grid x=80 covers all 5120 rows; ceil(T/128)
windows cover all live tokens. No row or token beyond the contracted grid is valid.

## Numerical argument

This is EXACT old R64T128 arithmetic by source instruction order, pending compiled
bitwise verification. For each lane/group, `row=(warp/2)*16+lane/4` and
`column=(lane%4)*2`. The first weight tuple reads code pairs at
`row*32+column`, `(row+8)*32+column`, and those two addresses plus 8. The second
tuple uses the same four addresses plus 16. Signed extension, int32-to-FP32,
FP32-to-BF16 RNE and pair packing match the old helper literally. Every signed
i8 is exactly representable, including -128. No scale participates in conversion.

For fragment f, input token is `(warp%2)*64+f*8+lane/4`. The first MMA reads
BF16 pairs at byte offsets `2*column` and `2*column+16` within that token;
the second reads offsets `2*column+32` and `2*column+48`. These are precisely
the old half=0 and half=1 B tuples. Both use
`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, starting from FP32 zero
for the first MMA and feeding its four FP32 results into the second.

Components 0/1 then use the decoded scale for row, components 2/3 for row+8,
with one explicit `fma.rn.f32(dot, scale, accumulator)` per component/G32.
The loop consumes groups 0,1,...,319 without changing any output's order.
Only the final store applies `cvt.rn.bf16.f32`, as before. Interleaving independent
outputs and hoisting their identical code conversion does not alter that sequence.

The independent reference's scalar FP32 order is diagnostic, not a tensor-core
bitwise oracle. Preserve its fixtures and budgets. Equality to old R64T128 is the
strict arithmetic gate; equality to Window is not implied because Window reduces
sliced K differently.

## New assembly inventory sites

All sites are owned by the new file. This table is the isolated inventory receipt;
the parent owns any later central `KNOWLEDGE/asm-inventory.md` integration.
Counts below mean source `asm!` sites, not emitted static/dynamic instructions.

| Site | Instruction inventory | Contract/reference |
| --- | --- | --- |
| `widen` | `cvt.u64.u32` | Exact integer widening; old `instructions::widen` |
| `coordinates` | three `mov.u32` special-register reads | `%tid.x`, `%ctaid.x/y`; old coordinates |
| `shared_base` | `.shared .align 16 .b8 [20992]`, `mov.u64` | CTA storage; old base_k64, distinct symbol |
| `barrier` | `bar.sync 0` | Uniform CTA rendezvous; old barrier |
| `copy_vector` | `ld.global.v4.b32`, `st.shared.v4.b32` | New aligned synchronous 16-byte copy |
| `zero_vector` | `st.shared.v4.b32` with four zero immediates | New complete inactive-token vector initialization |
| `stage`, scale decode | `cvt.f32.f16` | Exact FP16 decode; old half |
| `stage`, scale write | `st.shared.f32` | Unique initialized scale; old store_f32 |
| `load_word` | `ld.shared.u32` | Aligned BF16 pair; old load_word |
| `load_scale` | `ld.shared.f32` | Initialized scale; old load_f32 |
| `signed_pair` | `ld.shared.u16`; two each `shl.b32`, `shr.s32`, `cvt.rn.f32.s32`, `cvt.rn.bf16.f32`; `mov.b32` | Unchanged exact signed pair conversion |
| `mma` | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | Unchanged full-warp A/B/C/D mapping |
| `scale_fma` | `fma.rn.f32` | Unchanged group scale accumulation |
| `store_component` | `cvt.rn.bf16.f32` | Unchanged final RNE conversion |

There are 14 inline-assembly sites. The output `.write` is Rust, not an additional
inline-assembly site. Each unsafe block/site has its local safety invariant.
ISA reference: [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/),
sections Vector Operands, Memory Instructions ld/st, cvt, fma, bar, and
Warp-level Matrix Multiply-Accumulate Instructions. Existing arithmetic/site
reference is `native_mtp_q8_fc_r64t128/instructions.rs`.

## Spill hypothesis and parent test interface

Named accumulators and literal component selection remove the source need for
runtime accumulator address calculation or equality/select ladders. They do not
guarantee register allocation. Live state includes 32 FP32 accumulators, eight
reused weight registers, two scales, MMA temporaries and addresses. Vector copies
also require four temporary words. Inlining, live-range scheduling, spills and
occupancy must be established from the new source-bound module. Synchronous
memory traffic and 20992-byte shared allocation may still lose in the real model.

Parent integration requires including this standalone module in its controlled
NVPTX compilation root, looking up the exact exported symbol, and direct-launching
the five ABI arguments above. No helper exports or host changes are requested here.
Existing FC selectors and checks do not test it until the parent explicitly adapts
the harness. No invented runnable candidate command or selector is supplied.

Before model runs, parent should:

1. Compile under the canonical pinned toolchain and record source/PTX/cubin hashes,
   architecture, JIT options, driver, registers, local bytes, and static shared bytes.
   Inspect emitted PTX/SASS for aligned vector transfers and remaining predicate
   ladders/LDL/STL. Distinguish tail masks and loop control from accumulator selection.
2. Direct-compare full BF16 outputs bitwise against old R64T128 and old K64 at
   T1/5/6/7/127/128/129/255/256/257/2047/2048, exact active-sized allocations,
   guards, two output poisons, and repeat launches. Use dense dyadic signed/scale/RNE
   fixtures, -128 codes, negative/zero scales, plus real packed weights and arbitrary
   finite stem activations. Retain the independent selected-row oracle diagnostics.
3. Run memcheck, racecheck and synccheck to successful complete summaries on the
   candidate itself. The relevant UB risks are alignment/bounds, uninitialized
   shared reads, inter-warp races, plane aliasing/lifetimes, and warp/barrier contracts.
   Miri cannot execute device assembly; no host Miri result substitutes for this.
4. Only after these gates, perform parent-owned paired real-model trials with FC
   isolated, KV fixed to Window, and legacy paired-wide override disabled. Compare
   Window and old K64 with reversed-order pairs, actual entry attribution, identical
   prompts/settings, outputs/acceptance and combined draft+teacher/request times.

No Cargo, PTX, GPU, SSH, tests, or builds were run in this lane, as instructed.
Editor auto-formatting ran on the new Rust file. Review here is source-level only;
compilation, emitted code shape, numerical identity and actual improvement remain
unverified. Durable rule: remove scalar transfer and runtime accumulator selection
at source without changing the G32 MMA/scale recurrence, then qualify the emitted
kernel and full-model behavior separately.
