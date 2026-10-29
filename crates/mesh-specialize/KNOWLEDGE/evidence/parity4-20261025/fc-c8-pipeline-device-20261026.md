# C8 two-slot FC device source, 2026-10-26

Status: source implemented, inactive and unqualified. Parent Rust PTX compilation
passed and emitted the new entry and its 33792-byte shared allocation. Host tests,
Linux checks and warning-denying Clippy passed. No measured device correctness,
safety, actual resources, overlap or performance result is claimed.

Implemented the device-only portion of
`draft-fc-next-batch-20261026.md`. The current task explicitly excludes selectors,
registrations, compilation roots, assembly inventory, checkers, builds and device
qualification. Those remain parent-owned. No default or selector was changed.

## Source and symbol changes

Paths below are relative to `crates/mesh-specialize/`.

- `kernels/nvptx/native_mtp_q8_sliced_k_fc.rs` adds a private `pipeline` module
  declaration and the exported, inactive entry
  `native_mtp_q8_sliced_k_fc_c8_pipeline`.
- New `kernels/nvptx/native_mtp_q8_sliced_k_fc/pipeline.rs` owns the two-slot
  allocation and schedule. Its inline PTX allocation uses the local shared symbol
  `fc_pipeline_tile`, with `.shared .align 16 .b8` and 33792 bytes.
- This note records the source contract and outstanding qualification. Existing
  `staging.rs` and `instructions.rs` are unchanged. Existing C4/C8 entry bodies,
  `contract`, `consume`, and `reduce_store` are unchanged. Inherited source edits
  were preserved by adding the new module and entry without rewriting those bodies.

The new entry keeps four pointer arguments followed by `tokens: u32`: signed-byte
code bits `[5120,10240]`, FP16 scales `[5120,320]`, BF16 input `[T,10240]`, and BF16
output `[T,5120]`. Its direct-launch contract admits T1..2048, including small
qualification launches, with grid `[320,ceil(T/5),1]`, block `[256,1,1]`, and zero
dynamic shared bytes. Production selection remains absent. All planes must be
live, disjoint and 16-byte aligned, with finite inputs, scales and arithmetic
results, as in the existing entry contracts. No padding is required.

## Exact schedule and ownership invariants

1. The allocation contains slots `[base,base+16896)` and
   `[base+16896,base+33792)`. Each slot contains 8192 code bytes, 8192 activation
   bytes, and 512 scale bytes. The 16896-byte stride preserves 16-byte alignment.
   The new contract calls only its own allocation, not the old `staging::base`.
2. The window offset and early return are CTA-uniform. Every participating CTA
   shifts input/output pointers by five-row windows and clamps the live count to
   five, exactly as the existing C8 contract does. No per-thread early return was
   added. All 256 threads execute the same 20-iteration schedule and barriers.
3. Prime tile 0 into slot 0 with `staging::issue::<true>`. That helper already
   commits each issuing thread's async group. Each thread then executes the
   existing `wait_group 0`, followed by the CTA barrier. The wait drains local
   copies; the barrier publishes every loader's completed data to all warps.
4. At iteration i, the ready slot is `i & 1`. For i<19, issue and commit i+1 into
   `(i+1) & 1` before calling `consume::<true>` on i. Slot 1 has no prior readers
   on its first use. Every subsequent destination reuse follows the preceding
   iteration's CTA barrier, which all prior readers had to reach after consuming
   that destination. The destination never overlaps the current ready slot.
5. After consuming i<19, every thread waits for all its own copies and reaches
   the CTA barrier before advancing the ready address. This both publishes tile
   i+1 and completes all current-slot reads before that slot is reused in the
   following iteration. There is at most one outstanding newly committed group
   per thread. No wait-depth change or producer-only barrier was introduced.
6. Iteration 18 waits for tile 19 before advancing to slot 1. Iteration 19 issues
   no copies. On exit there are no outstanding copies. Reset the shared address
   to slot 0 and call the existing `reduce_store`; its initial CTA barrier proves
   all final consumers have finished before reduction scratch writes begin.
   Scratch occupies the first 4096 bytes of slot 0, inside its allocation.
7. Existing staging owns copy addresses and masks unchanged. Code and scale
   loaders keep their original ownership and cache modifiers. RuntimeActive input
   copies address only live tokens, including partial windows; no speculative
   tail reads or padding were added. Inactive shared columns deliberately remain
   uninitialized, just as in C8. This is not a device-level uninitialized-read
   proof, and it still requires the specified sanitizer qualification.
8. Arithmetic is shared, not copied. `consume::<true>` preserves each warp's
   sequence `512*i + 64*warp + 32*group`, both K16 MMAs per G32 group, signed-code
   conversion, scale precision, fragment mapping, swizzle, and explicit FP32 FMA
   order. `reduce_store` preserves `((p0+p1)+(p2+p3))+(p4+p5)`, then `+(p6+p7)`,
   explicit FP32 adds and BF16 RNE. Warp zero retains the same exclusive live
   output ownership. Exact BF16 equivalence to current C8 remains UNRUN.

## Compile and device risks

The new inline allocation follows the existing Rust NVPTX inline-assembly pattern,
but compiler acceptance, entry emission, shared symbol scoping, PTX assembly and
JIT allocation have not been checked. Source-declared storage is 33792 bytes;
actual allocation rounding, registers, local memory, occupancy and spills remain
unknown. The larger allocation may erase any scheduling benefit.

The source enqueues the next copy before consuming the current tile. Emitted
instruction ordering and real copy/compute overlap must be inspected by the
parent; source order alone does not establish either overlap or a speedup.
Unchanged arithmetic helpers do not substitute for direct bit comparisons,
tail-shape checks or sanitizer evidence. No contradictory source mechanism was
found in the inspected staging, arithmetic, schedule or scheduled-launch code.

## Explicit UNRUN

UNRUN by task constraint: Cargo, rustfmt, compiler/LSP diagnostics that can invoke
Cargo, host checks, Clippy, Miri, builds, PTX generation/assembly, JIT, entry/resource
inspection, operator and reference tests, exact current-C8 device comparisons,
memcheck, synccheck, racecheck, performance pairs, model-path attribution and
quality qualification. No SSH, GPU, service, git staging or commit operation was
performed. Only source reading and scoped edits were used for this deliverable.

Parent integration must retain the specification's exact-only rejection gates and
default-off status. Earlier vector or C8 measurements do not qualify this entry.
