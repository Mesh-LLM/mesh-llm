# PDL checkpoint, 2026-10-30

Stopped on the quota request. Partial implementation is UNBUILT.

## Saved work

Base HEAD: f001625a15851426fe10176d58c9947f4cede576.
Local archive: /Users/ndizazzo/dev/worktrees/ninfer-direct-runtime/.omo/tmp/pdl-head/.
Partial patch: .omo/notes/pdl-partial.patch, git diff --no-index against a
second archive of that exact HEAD. No index operations, commits, or shared source edits.
Carrack: NO files or directories changed. No builds, GPU workloads, or GPU lock.
Planned remote source: /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-pdl/.
Planned output: sibling helper-pdl-gates/; target: tmp/target-pdl.

Implemented locally: off/draft/all selector and execution report; optional
cuLaunchKernelEx with capture-only PDL attribute, per-entry wait eligibility,
stale-PTX and version checks; BF16/FP8 draft wait/trigger instrumentation with
Q8/Q4 weight prefetch before wait; all-buffer bytewise off/draft checker;
assembly inventory and knowledge finding. All remain uncompiled/unqualified.
Driver LSP returned no diagnostics once; other LSP requests were cancelled.

Unrun scripts outside patch: .omo/notes/pdl-gates.sh and .omo/notes/pdl-ptx.just.
Retrieved references: .omo/tmp/pdl-headbundle2.sh and .omo/tmp/pdl-cuda.h.

## Compatibility findings

Read-only nvidia-smi: RTX 5090, compute capability 12.0, driver 615.78.08.
ptxas/nvcc: CUDA 13.4, V13.4.92. /usr/local/cuda -> /opt/cuda; no version files
matched. Initial zsh glob failed; bash follow-up and compiler probes succeeded.

Supported by documented capture semantics and installed versions, not yet GPU-tested.
[PDL guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html#use-in-cuda-graphs)
explicitly maps stream-captured programmatic serialization to programmatic edges.
[Graph guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
dates edge data to CUDA 12.3; PDL overlap requires compute capability >=9.0.
[Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html)
defines cuLaunchKernelEx and attribute ID 6. Retrieved CUDA 13.4 cuda.h confirms
the attribute/config layouts used. No runtime or performance evidence exists.

## Exact archive-relative changed paths

- `crates/mesh-specialize/KNOWLEDGE/asm-inventory.md`
- `crates/mesh-specialize/KNOWLEDGE/findings/pdl-draft-20261030.md`
- `crates/mesh-specialize/kernels/nvptx/attention_split.rs`
- `crates/mesh-specialize/kernels/nvptx/attention_split_reduce.rs`
- `crates/mesh-specialize/kernels/nvptx/embedding_norm.rs`
- `crates/mesh-specialize/kernels/nvptx/fp8_embedding_gather.rs`
- `crates/mesh-specialize/kernels/nvptx/graph_position.rs`
- `crates/mesh-specialize/kernels/nvptx/greedy_bf16.rs`
- `crates/mesh-specialize/kernels/nvptx/grid_dependency.rs`
- `crates/mesh-specialize/kernels/nvptx/kv_fp8_append_hadamard.rs`
- `crates/mesh-specialize/kernels/nvptx/kv_fp8_grouped_mma.rs`
- `crates/mesh-specialize/kernels/nvptx/mtp_source_ops.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_proposal_token.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q4.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q4_schedule.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_projection/staging.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_projection.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_sliced_k_fc/staging.rs`
- `crates/mesh-specialize/kernels/nvptx/native_mtp_q8_sliced_k_fc.rs`
- `crates/mesh-specialize/kernels/nvptx/probes.rs`
- `crates/mesh-specialize/kernels/nvptx/residual_add.rs`
- `crates/mesh-specialize/kernels/nvptx/residual_norm.rs`
- `crates/mesh-specialize/src/kernels/cuda/driver.rs`
- `crates/mesh-specialize/src/kernels/cuda/driver_graph.rs`
- `crates/mesh-specialize/src/kernels/cuda/driver_pdl.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_draft_graph/check/pdl.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_draft_graph/check/single_launch.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_draft_graph/check.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_draft_graph/mod.rs`
- `crates/mesh-specialize/src/kernels/cuda/native_draft_graph/program.rs`
- `crates/mesh-specialize/src/kernels/cuda/stream_forward.rs`
- `crates/mesh-specialize/src/kernels/pdl.rs`
- `crates/mesh-specialize/src/kernels.rs`

## Remaining work

1. Review the uncompiled patch, especially cache-region comparison against actual
   draft layouts, deferred Q4 wait with immutable row maps, and entry-body parsing
   in validate_ptx. Confirm emitted waits dominate every dependent read.
2. Confirm graph launch count and host-seed-device-suffix prerequisites. Set
   MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on. Current all covers audited entries in all
   captures, not every graph node.
3. Copy archive and scripts to RT/helper-pdl. Format and run pdl-gates.sh only
   under /tmp/mesh-specialize-build.lock with own target. Gates are fmt, lib tests,
   check, clippy -D warnings, no-console, release xtask, PTX and ptxas. None ran.
4. Inspect emitted instructions and compare affected entries with HEAD for
   stack/spill/register changes. Known FP8 decode baseline spills must be
   unchanged, not falsely reported as zero.
5. git apply --check on HEAD and HEAD+vattn/mtpfc/gdn. Read vattn.patch directly;
   its diff headers did not appear in the filename search. mtpops includes vattn.
6. Write parent-only pdl-run.sh: GPU0 flock, required fresh EVIDENCE_ROOT, exact
   identity check, short racecheck/synccheck, seven alternating BF16/FP8 pairs
   off/draft and off/all, pg19-8k/256 outputs, rounds/IDs/draft/verify summaries
   following mtpdec-run.sh. Do not execute GPU work from the helper.
7. Deliver final pdl.patch, pdl.md, runner and gate logs. No final patch, runner,
   build logs, or GPU qualification exists yet. This partial patch is not ready.

