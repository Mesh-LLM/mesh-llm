# Device-side MTP round decision (2026-10-11)

Status: Measured, no gain. MTP_DEVICE_ROUND=on/check is token-identical (b6696b46/2ccc9624) and within noise of pool-only (122.07 vs 121.86 tok/s). Stays opt-in.

Evidence: KNOWLEDGE/evidence/wave-defaults-20261011/ (Carrack RTX 5090, OUT=256 decode/MTP4, 2 reps prefill/chunked, commit 5bb1bad95).

## What changed

`MESH_SPECIALIZE_MTP_DEVICE_ROUND=off|on|check` (default `off`, any other value is an
error, read once per process).

- `kernels/nvptx/mtp_round_control.rs::mtp_round_control` (new, one thread, no asm, no
  floating point). It reads the pending token and proposals from the arena `tokens` slot and
  the verify forward's `rows` greedy records from the arena `greedy.result` slot, then
  writes a 16-byte block `[accepted, correction, rollback_rows, stop_index]`.
  `rollback_rows` is 0 on full acceptance, else `accepted + 1` (the GDN fold width).
  `stop_index` is the first emitted index holding a stop token (table of 16 words).
  A record that is not a finite in-vocabulary selection writes `[u32::MAX, row, 0,
  u32::MAX]` and the host re-reads the records to raise the existing `parse_selection` error.
- `resident_speculation/device_round.rs`: switch, control-block parser/validator, host
  oracle `decide` (same semantics as the kernel), unit tests.
- `stream_forward/verify_schedule/round_control.rs`: owns the control and stop buffers,
  launches the kernel from `enqueue_verify_export` (verify.rs), so it is part of both the
  eager enqueue and the captured verify graph. `forward_verify_decided` replaces
  `forward_verify_recorded` + `longest_accepted_prefix` in `speculation/decode.rs::round`
  when the switch is on. `check` also downloads the records and fails the round if the host
  oracle disagrees with the device, which keeps `verify_argmax_chain_equal` independent.
- `asm-inventory.md`: one row (no inline asm; listed so the new kernel is not unaccounted).

Existing kernels, arguments and arithmetic are untouched. Enabling the device round
drains the stream and destroys the verify executables once (they were captured without
the control launch); later row counts re-capture once each and then replay.

## Host loop map (before, `speculation/decode.rs`, line numbers after this change)

Per round (`round`, 245-318):

| Step | Where | Sync / transfer / host decision |
| --- | --- | --- |
| propose (count-1 M=1 draft forwards) | decode.rs:323-343 -> draft_adapter.rs:59-64 | per forward: ~11 `context.synchronize` (draft-async note), `cuMemAlloc`/`cuMemFree` per op (implicit device drain), 16 B proposal DtoH; host `u32` token fed back as the next input |
| draft cursor rewind | decode.rs:342 | host |
| verify | decode.rs:259-280; stream_forward.rs:460 (`token_bytes`), 497-509, verify_graph_exec.rs:124-129 | 1 pageable HtoD ingress (24 B), 1 `cuGraphLaunch` (or eager enqueue), 1 stream sync, `rows*16` B DtoH (verify.rs:165-175) |
| accept / correction | decode.rs:275-277 (`longest_accepted_prefix`) | host decision |
| rollback decision + fold | decode.rs:286-303 | host branch on `accepted == count`; fold enqueued, no sync |
| teacher | decode.rs:348-372 -> `verify_hidden` (no copy), `target_hidden` (allocs + syncs), `draft.forward` (~11 syncs, 16 B DtoH), `last_row` -> `copy_hidden_rows` (resident_speculation.rs:640-665: `Buffer::new` + synchronous DtoD) | host `u32` token cached for next round |
| stop / output limit | decode.rs:206-220, accounting.rs:14 `kept_until_stop` | host |

## Sync / transfer count per round (by inspection)

Verify only, rows = k+1: before 1 HtoD + 1 launch + 1 stream sync + 1 DtoH of `16*(k+1)` B
(64-80 B at depth 3-4); after (`on`) the same counts with a 16 B DtoH. `check` adds the old
download. The host scan, the `Vec` of tokens and the accept/correction branch are gone from
the host, but the count of syncs and transfers per round does not drop: the draft and teacher
(~11 syncs per forward, k-1 draft forwards plus one teacher forward, per-op alloc/free) are
unchanged. The ~26 -> ~16 ms target is not expected from this change alone; the expected
saving is the small DtoH and host scan only (tens of microseconds), which is below noise.

## Whole-round graph capture: blocked

Verify forward + selection + control is capturable and is now captured. The draft and teacher
cannot join the graph; blockers (all in files this task does not own, or needing their
changes):

1. Draft ops allocate and free per op (`cuMemAlloc`/`cuMemFree` are illegal in capture and
   drain the device) and synchronize: resident_native_mtp_forward* (other agent), measured in
   stream-mtp-draft-async-20261010.md.
2. The draft's proposal is a host `u32`: draft_adapter.rs:16 (`Output.token`), :59-64, :69-73;
   decode.rs:331-339 feeds it back as `&[token]` uploaded from host. A graph needs the
   proposal selected on device (the `resident_greedy::Selector` record) and consumed by an
   embedding gather from a device pointer.
3. The verify input tokens come from a host-built ingress (verify_graph.rs:110-121,
   stream_forward.rs:460); the proposals would have to be written into the ingress/token slot
   on device.
4. Teacher/`teach`: `target_hidden` and the row copies allocate (draft_adapter.rs:37-45, 86,
   96-102; resident_speculation.rs:640-665). The accepted-row count is a device value, so the
   teacher forward needs a fixed max-row (5) graph with a device row count masking attention
   and KV append, or per-accepted-length graphs selected by a host read, which brings the
   host read back.
5. Fold/rollback width is device-decided but `fold_gdn_with` (gdn_record.rs:438-469) takes a
   host `rows`, rewinds the host cursor, and `plan_fold` validates it on the host. A device
   fold needs the GDN replay kernel to read `rollback_rows` from the control block, and the
   cursor stored on device (`past` already is read from the ingress buffer by the position
   kernels).
6. Bindings: executables are per (rows, recording) and bound to one session state address;
   graph reuse across sessions needs the state-pointer update path already in
   `verify_graph_exec` (`decode_graph::action`), which applies unchanged.
7. `driver_graph*.rs` was not touched; no new driver entry point was needed.

## Zero-readback variant (not implemented)

The 16-byte control block can live in pinned mapped host memory (cuMemHostAlloc with
`DEVICEMAP`) so the host reads it after a stream sync with no DtoH. The driver module (driver.rs
at its line cap) has no mapped allocation wrapper; it needs a new file under cuda/ plus a
driver function binding. The saving is one DtoH of 16 B; not worth it until the draft is
on device too.

## Parent test plan

Build the NVPTX module and host crate (serial), then on Carrack GPU0 with BF16 KV, MTP4:

1. Unit: `device_round` tests and `round_control::tests` (host).
2. `MESH_SPECIALIZE_MTP_DEVICE_ROUND=check`, pg19-512 and story-128, 256 output tokens: no
   round errors, `verify_argmax_chain_equal` true, tokens md5 equal to `off`
   (b6696b46 / 2ccc9624), acceptance equal (0.545 / 0.365).
3. `on` for the same prompts: same tokens and cursors; compare `phase_seconds.verify` against
   `off`.
4. Rejection at every draft position: force the first round with `forced_first_round`
   style prompts, or run depths 1-4 across enough prompts that `accepted_per_round` shows
   0..=k at every position, and a hand-built case where only proposal j mismatches.
5. EOS: `stop` modes with a stop token in the accepted prefix (stop_index < accepted), as the
   correction, and past the rejected rows; `speculative_discarded_after_stop` and cursors match
   `off`.
6. Output limit: `output_tokens` where `proposal_count` shrinks to 1-3 and 0 (`final_step`
   path, which bypasses the device decision); also tokens = 2.
7. Repeated rejection: 20+ consecutive rounds with accepted = 0 (low-acceptance prompt).
8. Graph replay: `MESH_SPECIALIZE_VERIFY_GRAPH` auto and on; check `verify_graph.captures`
   equals one per (row count, recording) after enabling, `replays` grows, no re-capture across
   positions; run two sessions back to back (second reuses executables with the
   state-address update); rows 2..=5 all exercised (depth 1-4, plus shrinking at the end).
9. `MESH_SPECIALIZE_VERIFY_GRAPH=off` (eager) with the device round on.
10. Sanitizers (memcheck/racecheck/synccheck) on the single-thread kernel; no shared memory
    or barriers.
11. A stop table of 17 entries must fail with the `MAX_STOPS` error.
