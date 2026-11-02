# PDL candidate (kernel-research item #4, sketch B), 2026-10-30

Base: HEAD f001625a15851426fe10176d58c9947f4cede576. Patch: `.omo/notes/pdl.patch`,
33 files under `crates/mesh-specialize`. Parent-only GPU recipe: `.omo/notes/pdl-run.sh`.
Gate script: `.omo/notes/pdl-gates.sh` (+ `.omo/notes/pdl-ptx.just`).
Class: EXACT candidate. Nothing has run on GPU, so there is no correctness or speed result yet.

## What it does

- `MESH_SPECIALIZE_PDL=off|draft|all`, process-fixed, default `off`. With `off`, the
  launch path is the same `cuLaunchKernel` call as before and the new `cuLaunchKernelEx`
  symbol is never loaded.
- `draft` applies only inside the recursive MTP draft graph (`native_draft_graph::Program`),
  so it needs `MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on` (HostSeedDeviceSuffix and device
  selection are already that graph's prerequisites). `all` also applies to audited
  entries launched in any other captured graph. The run script qualifies only `draft`.
- The attribute (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`=6, value 1) is
  set only when all three hold: the stream is capturing, the mode permits it, and the
  function is one of the 23 audited entries (`kernels::pdl::ENTRIES`). Eager launches
  never get it.
- When the mode is not `off`, module load requires compute capability >= 9.0 and driver
  API >= 12.3. It also rejects PTX where any audited entry lacks the wait or the trigger,
  so stale PTX cannot run early reads.
- Device side: `kernels/nvptx/grid_dependency.rs` wraps `griddepcontrol.wait` and
  `griddepcontrol.launch_dependents` as asm with the default memory clobber. Elementwise,
  norm, attention, greedy and token kernels wait before any global read. The Q8 FC and
  projection kernels issue their first weight/scale `cp.async` before waiting, and so
  does Q4 (row map, codes and scales). Activations are read only after the wait, and
  every kernel triggers after its last store.
- Check: `xtask specialize mtp-draft-graph-check` with PDL set to a non-`off` mode adds
  `pdl_rounds`. That forks two identical sessions and builds two draft graphs, PDL off
  and PDL draft, after poisoning every graph-owned buffer with 0xa5. It then runs 8
  rounds x 2 steps and compares every byte of every graph-owned buffer (BF16 and FP32
  planes, split partials, logits, greedy records, IDs, flags) plus every active cache
  region (BF16 K/V, or FP8 codes, scales and statuses). The single-launch cache
  comparison now covers every region in the layout instead of only BF16 K/V.

## Fixes made in this resume

1. Compile error: `pdl::validate_device(context.info(), ...)` needed `&context.info()`.
2. Moved the `report["pdl"]` line in `stream_forward.rs` above `prefill_chunk_head`.
   The original anchor collided with gdn.patch's `gdn_verify_prepare` insertion.
3. `cargo fmt` normalized the hand-written partial patch.

The review findings in checkpoint step 1 hold against the emitted PTX:
- The cache comparison uses `layout().regions` and scales `region.length / capacity * past`.
  This is correct for both draft layouts, because every region is capacity-major
  (`mtp_draft_fp8_kv::regions`: rows = capacity * kv_heads).
- The Q4 wait comes after the `source_rows` load and the first code/scale issue. The row
  map is uploaded once at model load (`resident_native_mtp.rs:101-103`) and never written
  by the graph, so reading it early is safe.
- validate_ptx splits on `.entry `. Measured on the gate PTX, every audited entry has
  exactly one wait and one trigger (see the order check below).

## Gate results (Carrack, nightly-2026-09-25, CUDA 13.4.92, build lock held)

Sources: helper-pdl/ on Carrack, built from a fresh archive of HEAD with the patch
applied. Logs: `RT/helper-pdl-gates/*.log`. Target dir: `RT/tmp/target-pdl`.

| Gate | Result |
| --- | --- |
| `just with-lld cargo fmt --all --check` | PASS |
| `just with-lld cargo test -p mesh-specialize --lib` | PASS: 1831 passed, 0 failed, 1 ignored (3 new `kernels::pdl::tests`) |
| `just with-lld cargo check -p mesh-specialize` | PASS |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS |
| `just with-lld cargo build --release -p xtask` | PASS; xtask sha256 241a2e10...15be |
| PTX (headbundle2.sh rules: sm_120a, build-std core, maxnreg 168/80 rewrites) | PASS; probes.ptx sha256 6f8eabe1...01b1; 31 waits / 30 triggers in total |
| `ptxas -arch=sm_120a -v --warn-on-spills` | PASS; probes.cubin sha256 0e4ff9b7...0be2; no new stack/spill (below) |
| `just no-console-print` | NOT RUN in final gates. It fails on pre-existing archived evidence `KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs:78,266,284` (the same blocker mtpfc.md records); the first gate run confirmed it is unrelated to this patch. |

Resource comparison with HEAD: `RT/tmp/pdl-head-baseline/` is the HEAD PTX and ptxas
built the same way; the result is in `RT/helper-pdl-gates/pdl-resource-compare.txt`.
- Both builds have 306 entries, and no entry was added or removed.
- No new stack frame or spill anywhere. The 5 spilling functions
  (`fp8_kv_grouped_mma_kernel{,_position}` 248/268, `fp8_a16_shared_tokens_r80` 48/48,
  `attention_prompt_fp8_mma_k_rotated` 64/56, `attention_prompt_bf16_tiled` 4/4) spill
  the same bytes at HEAD. `native_mtp_q4_head_gemv` has the same 40-byte stack frame,
  0 spill, at HEAD.
- Register changes: `attention_qk_prepare_position` 34->38 and `fp8_embedding_gather`
  18->17. Every other entry is unchanged, including all Q8 c4 (46/47 regs) and
  `fp8_kv_grouped_mma_decode_position` (166).

PTX order check (`RT/helper-pdl-gates/pdl-order.txt`, a script over the emitted PTX):
- Every audited entry has exactly one wait and one trigger, and the trigger comes after
  the last global store.
- Global memory ops before the wait: none, except Q8 c4 (weight/scale
  `cp.async.cg.shared.global` only) and Q4 head (row-map `ld.global.b32` and the first
  code/scale `cp.async`).
- Non-audited entries that also carry the instructions because they share bodies:
  Q8 c8 and kv variants, plus `native_mtp_q8_sliced_k_fc_c8_pipeline`, which has a wait
  and no trigger. They never get the attribute. Without it the wait is a no-op and an
  exiting grid triggers implicitly.

## Patch application

- `git apply --check` on a clean HEAD archive: PASS. Applying it reproduces the gated
  tree byte for byte (`diff -r` empty).
- On HEAD + mtpops + mtpfc + gdn (all three base patches apply cleanly in that order),
  only `KNOWLEDGE/asm-inventory.md` conflicts, because every patch prepends a section
  at the top. `git apply --check --exclude=crates/mesh-specialize/KNOWLEDGE/asm-inventory.md`
  PASS. When stacking, merge that file's section by hand.
- The C4 Q8 projection, FC, and Q4 entries are edited here; if mtpops/mtpfc change them
  or the draft graph's kernel list, the per-entry audit must be redone on the stacked PTX
  (rerun `pdl_order.py`; the driver's validate_ptx refuses an entry without both instructions).

## Parent run (`.omo/notes/pdl-run.sh`)

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/pdl-<stamp> bash .omo/notes/pdl-run.sh`
takes `/tmp/mesh-specialize-gpu0.lock` and uses `RUNTIME_BUNDLE`, default
`RT/helper-pdl-gates`. In order:
1. `mtp-draft-graph-check` with `PDL=draft`, BF16 and FP8 draft KV. It requires eager
   == graph, the single-launch pass, and the off-vs-draft byte identity over all 16
   round/step reports.
2. compute-sanitizer synccheck and then racecheck, restricted to the audited kernels,
   for both KV modes, with zero hazards/errors required. Sanitizers serialize kernels,
   so the inter-grid race is covered by the byte check in step 1, not by step 2.
3. Seven alternating off/draft pairs per KV mode: `qwen-model-bench` MTP4,
   pg19-8k, 256 outputs, capacity 40960. Each pair must match exactly on IDs, rounds
   and per-round acceptance. The run writes per-run `*-summary.json` files (verify, draft,
   teacher and decode ms/round) and a `summary.json` with median draft and decode
   ms/round per arm.
Bash -n and shellcheck: clean.

Expected gain if it works: span minus kernel union is 0.344 ms/round here against
NInfer's 0.249. The draft chain is ~23 nodes x 2 steps, so the realistic draft-only
ceiling is well under the fable's -0.10 to -0.20 ms for all nodes. Verify-graph PDL
(`all`) is the larger lever and is not qualified by this script.

Local copies of gate logs: `.omo/notes/pdl-gate-logs/`. The summary line from
`pdl-gates.sh` on the final tree is `PDL_GATES_PASS`.
