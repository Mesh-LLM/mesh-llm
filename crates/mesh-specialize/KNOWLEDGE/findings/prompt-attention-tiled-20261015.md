# Unrolled-staging prompt attention candidate

Original status, 2026-10-15: opt-in, unmeasured on GPU. See the promotion note below for current defaults.
Target: close the 32K prompt-attention gap vs NInfer d44ab584 (ours `attention_prompt_bf16_pipelined` 6058 us/launch vs
`bf16_kv_tiled_mma_kernel` 4374 us, 1.385x, 768 launches at 32767 tokens, 2048-row chunks; see
`evidence/fp16v-gap-20261014/`). FP16 V storage was already measured at about 0% (`prompt-v-operator-20261014.md`).

## Step 0: what the pipelined PTX actually does

Built with the repo recipe (`nightly-2026-09-25`, `-Ctarget-cpu=sm_120a`, `-Zbuild-std=core`, host: macOS, no ptxas).
Entry `attention_prompt_bf16_pipelined`, 7218 PTX lines, 0 `.local` references, 6 `cp.async.cg` sites.

- Staging is NOT unrolled. Q, V and K each compile to a runtime inner loop (`setp.lt.u32 ... 1920`, 16 trips, stride 128 chunks).
  Three loops, one `cp.async` site each.
- Per copy on the taken path: loop header 8-10 non-asm-marker PTX instructions (swizzle `bfe`/`and`/`xor`/`shl`/`add`, row
  guard `add`/`min`/`setp`/`bra`), body 8-9 (`and`, `mul.wide`, `add.s64`, `cvta.global`, `mul.wide`, `add.s64`, then the
  asm pair `cvta.to.global` + `cp.async`), latch 7 (five induction adds, `setp`, `bra`). About 24-26 instructions per 16-byte copy,
  of which 1 is the `cp.async`; two 64-bit address computations and a second `cvta` per copy.
- V convert is also a runtime loop (23 instructions per chunk, 4 of them `cvt.rn.f16x2.f32`).

So difference (1) is real for this kernel: staging is not already unrolled with hoisted addressing.

## Candidate: `attention_prompt_bf16_tiled`

`kernels/nvptx/attention_prompt_tiled.rs`; reuses the pipelined file's helpers (`LaneBases`, `scores`, `softmax_tile`,
`accumulate_values`, `epilogue`, `unroll!`) and `attention_prompt_ops.rs`. Same nine-argument ABI, tile, threads, shared bytes,
arithmetic order, masking and raw-null behavior.

- Staging: chunk `tid + 128 * i`, `i = 0..15`, as compile-time copies. Tile row is `warp + 4 * i`, column is `lane`; the
  swizzle's `row & 7` is `warp | 4 * (i & 1)`, so two per-thread shared offsets plus `i * 2048` immediates cover all 16.
  Global side: one `cvta.to.global` per tile, then `[reg + i * 4 * 4 * 256 * 2]` (K/V) or `[reg + i * 4 * 24 * 256 * 2]` (Q).
- One uniform full/tail branch per tile outside the copy sequence (full: 16 bare `cp.async`; tail: per-copy visibility test
  with zero-fill). Rows past the visible prefix only get a pointer built with `wrapping_add`, never dereferenced.
- V BF16->FP16 convert unrolled over the same 16 chunks.
- First transposed V fragment is loaded after softmax/rescale, just before PV (difference 2).
- Not changed: KV layout (token-major `[capacity,4,256]`), GQA, TMA, persistent scheduling, BF16->FP16 V conversion.

PTX check (this host): entry present (`.visible .entry attention_prompt_bf16_tiled`), 0 `.local`, full-tile path is 16
straight-line `cp.async.cg ... [rN + imm], [rdM + imm], 16` per staged tile, 192 `cp.async` sites in total (Q, K-prologue,
K-prefetch, V, each in full and tail form, for both loop versions of the block step). ptxas registers/spills: NOTRUN (no ptxas
here). The pipelined baseline is 236 registers, 0 spills; the tiled kernel holds 2 extra live shared offsets, so spills must be
checked on Carrack before any timing is believed.

## Selector and wiring

`MESH_SPECIALIZE_PROMPT_ATTENTION_TILED` = `off` | `on`; empty, unknown and non-Unicode values are
errors; fixed per process in a `OnceLock`. `on` requires `MESH_SPECIALIZE_PROMPT_ATTENTION=ninfer` (the default) and
`MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE=on` (the default); other combinations fail at session startup. The prompt-attention
report records resolved `tiled`, requested `tiled_env` (`null` when unset), and the resolved `kernel`. KV reader `Reader::PromptTiledBf16` is BF16-only and
bound in the continuation inventory, so FP16-V sessions reject it.

## Operator check (not yet run on a GPU)

`xtask specialize attention-prompt-tiled-check --ptx PATH --device N --output NEW_FILE [--keys K] [--rows R]`:

- Correctness, 11 shapes (partial Q tiles, partial K tiles, past 0/1/5/31/63/512/1000/1001, a 2048-row chunk over an
  unaligned 1000-key prefix, NaN-poisoned cache tail): tiled vs FP64 oracle, tiled vs pipelined bitwise (BF16 and raw FP32),
  raw plane on and off (null raw leaves the FP32 plane at its guard pattern; BF16 identical on/off), guards and inputs intact.
- Timing at keys 8192 and 32767 (or `--keys`), rows 2048 (or `--rows`), raw null: 3 rounds of 50 CUDA-event samples after 5
  warmups, with each round run as control-then-candidate and then candidate-then-control; medians reported per order and pooled.

Scope: synthetic operator evidence only; never model prefill.

Decision: pending Carrack evidence. kb: asm inventory updated; no default changes.

## Default promotion 2026-10-16

Promoted with user approval based on qualification evidence committed in `15f65bfbe`.
Unset now defaults to tiled when prompt attention resolves to `ninfer` and pipeline
resolves to `on`. `MESH_SPECIALIZE_PROMPT_ATTENTION_TILED=off` restores pipelined
attention under those prerequisites. Unset silently preserves the prior path when
either prerequisite is incompatible; explicit `on` still rejects incompatibility.
The selector remains process-fixed. This promotion adds no new GPU measurements.
