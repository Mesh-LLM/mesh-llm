# MTP Graph and Fused Verify MLP Deferral — 2026-10-15

## Item 15: Persistent MTP draft/teacher/accept graph — DEFERRED

- No source exists anywhere; `MESH_SPECIALIZE_MTP_DRAFT_GRAPH` appears only in `KNOWLEDGE/optimization-continuation-20261013.md` (~line 298), with no code reading it.
- `decode_graph_exec.rs` and `verify_graph_exec.rs` cover only the target.
- Draft+teacher preliminary measures ~10.06→9.48 ms/round; launch-overhead share is unmeasured.
- Estimated 1,000+ lines and high risk; depends on the teacher seed, which is default-off.
- Reopen only if a measured launch-overhead share of the MTP round exceeds ~5%.

## Item 16: Fused verify FP8 MLP — DEFERRED

- Source is staged only: `kernels/nvptx/fp8_mlp_verify_fused*.rs` and `reference/fp8_mlp_verify_fused*`.
- It is unregistered in `lib.rs`/`probes.rs`, has no flag or callers, and its tests are uncompiled.
- `findings/fp8-mlp-verify-fused-first-batch.md:12-13` shows separate `fp8_a16_decode::mainloop` calls for gate and up: activation-level fusion only, with no shared-input load reuse.
- Verify share is unmeasured.
- Reopen only with a shared-load design plus a measured verify MLP share.

Source removed in this change (refactor(mesh-specialize): drop unregistered device candidate sources); see git history.
