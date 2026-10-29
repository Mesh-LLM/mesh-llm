# Target MTP non-final chunk head skip, 2026-10-25

The user subsequently approved default promotion. Unset now selects `skip`;
`MESH_SPECIALIZE_MTP_PREFILL_CHUNK_HEAD=run` restores every chunk's head.
The FC K64 and reciprocal quantizer candidates remain opt-in. This promotion
changes selection only; the earlier explicit-skip model evidence applies to
the same execution path, with its bounded qualification limits below.

Promotion validation: workspace formatting, host/Linux Cargo check and
warning-denying Clippy passed. All nine focused Linux head-schedule/export tests
passed, including unset skip, explicit run and final-chunk selection. No new GPU
benchmark was run for the selector-only promotion. `just no-console-print` still
fails on the three unchanged archived print sites documented in the checkpoint;
its xtask build also emitted a macOS deployment-target linker warning.

Parent checkpoint: host/Linux check and warning-denying Clippy pass. The Linux
head/plan/export tests pass. Both 8K/16-output pairs retained all selected IDs and
final cursor under skip; target prefill ratio is 0.9969 and request wall 0.9975.
This two-pair signal is not a confidence-qualified speedup. This is not
hidden-state or full scenario qualification. See `../evidence/followup-20261025/`.

Source-only implementation in the shared `ninfer-direct-runtime` checkout.
Baseline context is the follow-up plan's ours `621842d01c`; this worker did not
resolve a new revision, commit, build, run Cargo, use a GPU, or change a service.

`MESH_SPECIALIZE_MTP_PREFILL_CHUNK_HEAD=run|skip` is process-fixed through
`OnceLock`. Unset means `skip`; explicit `run` preserves the original target MTP forwards.
Unknown, empty, boolean, and non-Unicode values fail rather than enabling the
optimization. The independent ordinary `MESH_SPECIALIZE_PREFILL_CHUNK_HEAD`
selector still defaults to `skip`.

`forward_mtp_prompt_chunk` is the single target MTP dispatch helper for fresh,
reused, and fused/interleaved prefill. With `skip`, non-final chunks execute
`Head::Discarded` and return `None`, never a fabricated token. Final chunks use
the original `forward_prompt_chunk` and return the actual selected output.
This includes one-chunk prompts and partial one-row tails.

The discarded route marks the layer body as prefill, as `Head::Prefill` does.
Promoted small kernels, fused attention prep, and prefill residual norm keep
their choices. When those handles are all absent, the original prompt forward
delegates to generic forward, but its prefill-only hooks also have no handles;
the discarded route introduces no replacement arithmetic. No generic
prefill-false path is used to skip the head.

The existing execute transaction synchronizes the target stream, checks encode
status, marks completed rows, and commits the cursor even without a selection
read. All three loops still export every chunk before the next target forward.
`export_hidden_into` completes the legacy-stream copy with a context synchronize
before the nonblocking target stream can overwrite the arena. The head only
writes head temporaries, not the final residual, recurrent state, or KV state.
Fused draft append remains after that export; its completion guard, final drain,
and draft cursor check are unchanged. Reuse retains the existing ownership and
cursor-reset rules. No new allocations, device pointers, or unsafe code exist.

Pure tests in `head_schedule::tests` exercise parsing and planning with both
modes at 1, 2047, 2048, 2049, 4096, and 32767 rows. They require contiguous
export coverage, a final head, only one head under skip, and every head under
run. The nearest decode export test also includes 4096 rows. These tests do not
claim CUDA execution or token identity.

Local validation on macOS arm64: standalone `rustfmt --edition 2024 --check`
over the six changed Rust files exited 0. The first five-file check exited 1
on import ordering in `prefill_small.rs`; separating the imports corrected it.
Cargo, unit tests, type checking, Clippy, and GPU execution were not run.

Parent validation commands, not run by this worker:

```text
cargo test -p mesh-specialize --lib head_schedule
cargo test -p mesh-specialize --lib chunk_exports_tile_the_prompt_at_boundaries
cargo check -p mesh-specialize
cargo clippy -p mesh-specialize --all-targets -- -D warnings
```

Use the parent's serial Cargo slot and Linux target checks. GPU validation must
compare run/skip selected IDs and all hidden rows, plus cursor and sanitizer
behavior, for fresh/reused/fused placement, one chunk, full chunks, and partial
tails. No exactness or speedup measurement has been made here.

`Speculator::report` includes `mtp_prefill_chunk_head` with the exact key, selected
mode, default, non-final/final head decisions, and hidden-export scope. It has no
prompt input or per-request counters, so it does not invent an actual skipped-head
count. Adding such a counter would require changes outside the authorized report
method. Parent-owned integration remains the selector registry/startup validation,
plus knowledge index and backlog links. Runtime MTP dispatch already parses it,
including one-chunk fresh requests; this worker did not edit broad registries or
indexes.
