# Fused GDN record and batched MTP draft prefill, 2026-10-11

Status: Opt-in, blocked. GDN_FUSED_RECORD=on raises MTP4 to 137.50/110.84 tok/s (+12.8%/+16.8%) but changes tokens (dd17734a/11ae3b06 vs b6696b46/2ccc9624) and acceptance (0.5274/0.3778). chain_equal stays true, so the divergence is arithmetic, not a verify bug. Must be explained before it qualifies.

Evidence: KNOWLEDGE/evidence/wave-defaults-20261011/ (Carrack RTX 5090, OUT=256 decode/MTP4, 2 reps prefill/chunked, commit 5bb1bad95).

## Fused GDN record (`MESH_SPECIALIZE_GDN_FUSED_RECORD=on|off`, default off)

Before: every recorded verify forward, per GDN layer, copied the recurrent
state to `pre_state`, copied it again to a scratch state, ran the serial
`gdn_recurrent_record` over the scratch to produce deltas, then ran the live
`gdn_recurrent_ninfer`. The fold replayed with `gdn_replay_state`.

With `on`, when the live recurrence is `gdn_recurrent_ninfer` (decode schedule
`ninfer`, width 128, rows 1..=15, prefill schedule not admitted), the live
launch becomes `gdn_recurrent_ninfer_record`: identical arithmetic and outputs,
plus a store of the loaded state tile to `pre_state` and a store of each row's
delta. The scratch copy, the scratch recurrence and the `pre_state` copy are
gone. K, decay, QKV and history are still copied (the fold needs them).

The fold uses `gdn_replay_state_fma`: `fma.rn(decay, state, mul.rn(delta, k))`,
the exact live update, so the folded state equals the live kernel's state
after `a` rows bit for bit. The old scratch path folded the separate
multiply/add recurrence, i.e. it already differed from the live ninfer state
on a partial accept; the fused path makes fold and live state agree. Tokens
after a partial accept can therefore differ from the `off` run. Full accepts
and every verify output are unchanged.

By inspection, per verify round and per GDN layer (48 layers): three fewer
launches (two 3 MiB D2D copies and one serial 48x128-thread recurrence that
reads and writes the state twice per row), so 144 fewer launches and about
48 x (12 MiB of copy traffic + a 5-row serial recurrence) less work per
round. Estimate 1-2.5 ms of the ~19 ms verify forward; not measured.

## Batched MTP draft prefill (`MESH_SPECIALIZE_MTP_DRAFT_PREFILL=serial|batched`, default serial)

`serial` keeps the adapter route: prompts longer than five rows run one native
draft forward (and one target-hidden norm) per row. `batched` (stream
speculation only, native draft only) splits the shifted prompt into five-row
chunks and runs each as one direct native forward, so a P-row prompt takes
ceil(P / 5) forwards instead of P (pg19-512: 103 instead of 512 forwards plus
103 instead of 512 norm calls). Native forwards larger than five rows are not
admitted by `resident_native_mtp_forward` (owned elsewhere), so the stream
prefill max-rows kernels cannot run the draft without changes there.

Arithmetic: whether a five-row native forward rounds identically to five
single-row forwards is not established by inspection (projection kernels may
tile rows differently). Target tokens are unaffected; only draft proposals and
acceptance can change.

## Parent checks

- Build the NVPTX module and host; `gdn_recurrent_ninfer_record` and
  `gdn_replay_state_fma` must resolve when `on`.
- Defaults (both off/serial): MTP4 md5 b6696b46 / 2ccc9624 unchanged,
  `verify_argmax_chain_equal` true.
- `MESH_SPECIALIZE_GDN_FUSED_RECORD=on`: chain_equal true; tokens may differ
  from the default after partial accepts (see above); time the verify phase.
- `MESH_SPECIALIZE_MTP_DRAFT_PREFILL=batched`: report acceptance and tokens
  against serial; draft_prefill_seconds.
- compute-sanitizer memcheck/racecheck/synccheck on both switches.

## Serial-greedy check (2026-10-11, HEAD ef4e1c622)

MTP4 output is not serial greedy at baseline, so the reference md5s
b6696b46 / 2ccc9624 are speculative-path references, not serial ones.
Compared with plain decode (SPEC=off, same prompt, 256 tokens):

| Arm | pg19-512 first diff | story-128 first diff |
| --- | --- | --- |
| default record (pool) | token 118 | token 154 |
| fused record | token 118 | token 196 |

`verify_argmax_chain_equal` is true in every arm because it only compares the
verify argmax chain with itself. The fused fold reproduces the live
recurrence update (`fma.rn(decay, state, delta*k)`), so its later divergence
is expected. The shared divergence at 118 must come from multi-row verify
kernels rounding differently from single-row decode, which is a second cause.

Consequence: the section-8 rule "speculative output equals serial greedy"
fails at baseline. Fused record moves output closer to serial and should
become the default once the remaining verify divergence is found. It is not
an arithmetic regression to be gated.

## Verify-vs-decode state check (2026-10-11, HEAD 5b49ad1b2)

`xtask specialize qwen-stream-verify-check --depth 4` on story-128 and pg19-512 at current defaults
(Carrack `target/specialize/vchk-20261011`): per-row tokens equal in every case, but GDN and KV state
bytes differ from M=1 decode for 2-5 row verifies, starting at layer 0 `gdn.recurrent`. A 1-row
verify is byte-equal. Cause: rows==1-only paths in `stream_forward/layers.rs` (fused GDN
norm+gating at L101, fused conv+projection, paired A/B at L128, staged/warp attention at L292/L301),
the rows==1 NVFP4/FP8 decode schedules in `ops.rs`, and the rows==1 MMA head. Verify rows take
different kernels with different rounding, so MTP4 output drifts from serial greedy (first diff at
tokens 118 and 154). Fix: multi-row variants of the rows==1 fused kernels with the same arithmetic,
then make fused record the default. Not done.
