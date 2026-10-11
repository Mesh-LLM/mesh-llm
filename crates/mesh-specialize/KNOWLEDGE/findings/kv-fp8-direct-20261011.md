# Direct FP8 KV attention (2026-10-11)

Status: Default when KV_DTYPE=fp8. Direct is bit-identical to stage-1 FP8 (md5 a177edc4/d71fad7d) and faster: 64.33/64.45 vs 63.33/63.75 tok/s. Native MTP with FP8 KV still fails at ensure_bf16 (resident_native_mtp_forward.rs:96). Long-window quality rows not run.

Evidence: KNOWLEDGE/evidence/wave-defaults-20261011/ (Carrack RTX 5090, OUT=256 decode/MTP4, 2 reps prefill/chunked, commit 5bb1bad95).

## Why

Stage 1 (`opt-in-stream-wirings-20261003.md`: +2.3% decode at 512) re-decodes the whole
prefix `[0, past+rows)` of every attention layer into a BF16 scratch before each attention,
which is O(past) extra traffic per token per layer and forces the eager path (no graph).
The matched MTP4 comparison against NInfer (FP8 KV) needs the compressed cache read in
place, and decode/verify graphs enabled.

## What changed

Format is unchanged: E4M3FN codes `[capacity, kv_heads, 256]`, one FP16 scale and one u32
encode status per (token, kv head) row, same state region names and sizes.

| Piece | File | Role |
| --- | --- | --- |
| `attention_kv_append_fp8[_position]` | `kernels/nvptx/kv_fp8_append.rs` | One CTA per K or V cache row; runs `kv_fp8::encode_row` straight from the prepared BF16 rows into the code/scale/status planes. `_position` reads `past` from the device u32 used by the BF16 graph path. |
| `attention_split_{decode,,fine}_fp8[_position]` | `kernels/nvptx/attention_split_fp8.rs` | Copy of the BF16 split partial. Staging loads E4M3 code pairs plus the row's FP16 scale and writes BF16 (`code * scale` in FP32, RN to BF16) into the existing 16 KiB shared tile. Everything after staging is the BF16 kernel's arithmetic. |
| `attention_split_reduce_bf16` | unchanged | Merges the partials; same record layout and workspace. |
| `encode_row`, helper visibility | `kernels/nvptx/kv_fp8.rs` | Body of the existing encode entry moved verbatim into `pub(super) encode_row`; four helpers made `pub(super)`. Entry behavior unchanged. |
| `Direct` | `stream_forward/kv_fp8/direct.rs` | Host dispatch: resolves the 2+6 handles, owns the split workspace, plans like `SplitAttention`, enqueues append (1 launch) and attend (2 launches). |
| `layers::attention` | `stream_forward/layers.rs` | When `Direct` admits `rows` (1..=8) it replaces the BF16 append, stage-1 `kv_fp8_store` and the split/staged/prompt branch. Otherwise the stage-1 path runs. |
| admission | `kv_dtype.rs` | `MESH_SPECIALIZE_KV_FP8_DIRECT`, `direct_active`, `ensure_graph_kv`; decode/verify graph `admit` and the verify forward gates call them. |

## Switches

- `MESH_SPECIALIZE_KV_DTYPE=bf16` (default): untouched; BF16 stays the qualified control.
- `MESH_SPECIALIZE_KV_DTYPE=fp8` + `MESH_SPECIALIZE_KV_FP8_DIRECT=on` (default): direct path
  for 1..=8-row forwards under the default `split-decode` attention profile.
- `...DIRECT=off`: stage 1 exactly as before (graphs rejected for FP8 as before).
- Any other attention profile with FP8: stage 1, graphs rejected. Junk values fail closed.
- Rows above 8 (prompt chunks) still take stage 1 inside the same session: they append BF16 to
  scratch, encode, and decode the prefix. The state format is shared, so the two paths mix.

## Numerics

Written codes, scales and status are produced by the same `encode_row` code as stage 1, so
the persistent state is bit-identical to stage 1. A read dequantizes each element with the
stage-1 decode formula (`cvt.rn.bf16.f32(mul.rn.f32(e4m3(code), f16_to_f32(scale)))`) into BF16
before the BF16 dot product, so Q.K, softmax partials and the reduce see the same BF16 values
stage 1 sees. The partition (64-key splits for M=1, 16-key `fine` tiles for verify) matches
the stage-1 split kernels. Expected result: logits and tokens bit-identical to stage-1 FP8,
not merely close. Differences from BF16 KV remain the FP8 quantization error that stage 1 has.

Decode-side checks differ: stage 1 flagged a NaN code or an invalid scale per row in a
discarded status buffer and zero-filled the row. The direct kernel does not validate on
read; it relies on the encode status check that already fails the forward after synchronize
(`check_encode_status`). A row corrupted after a clean encode is not detected.

## Graph compatibility

Append and attend take no host-baked position under capture: `past` comes from the device u32
(`Position::past`, uploaded by the existing graph path), grid and workspace are fixed for every
past (inactive splits write neutral records). `Position` and the graph executors are unchanged;
they bind `p.past` and call `layers::attention`. The decode/verify graph builders already call
`enqueue_layers`, so direct kernels are captured with no edit to `driver_graph*.rs` or
`verify_schedule.rs`. `check_encode_status` runs after the replay synchronizes.

## Limits and known costs

- Geometry 24 query / 4 KV heads / width 256 only (same as split attention).
- `KvFp8::new` still allocates the two BF16 scratch buffers for rows over 8; no memory saving
  until that is made lazy or chunked.
- `SplitAttention` and `Direct` each own a split workspace; they could share one.
- K/V code planes are read as aligned u16 pairs; this needs the state region base 2-byte
  aligned (resident regions are allocation-aligned).
- No Hadamard rotation, no per-block scales; per-row scale only.

## Parent checks (not run)

1. Build (host + device), clippy, unit tests: `kv_dtype`, `kv_fp8::direct`, `decode_graph`,
   `verify_graph`.
2. Quality gate long-window rows (`quality-gates.md`: ctx 4,096 stride 2,048 and ctx 8,192
   stride 4,096) for FP8 direct vs BF16 control. Short rows alone do not qualify FP8 KV.
3. md5 of generated tokens and verify logits: direct vs stage-1 FP8 (`...DIRECT=off`). Expect equal.
4. `MESH_SPECIALIZE_DECODE_GRAPH=auto` and verify graph report enabled with FP8 KV; capture once,
   replay across past values spanning split-count boundaries (63/64/65, 8191/8192).
5. compute-sanitizer memcheck, racecheck (`--kernel-name regex=attention_split.*fp8|kv_fp8_append`,
   one kernel group at a time as in `race-eos-20261006-e`), synccheck on decode and verify.
6. Matched MTP4 timing only after 2 to 4 pass; never report kernel timing as model decode.

## Not done (outside owned files)

The native MTP draft model rejects FP8 (`resident_native_mtp_forward.rs:96`
`ensure_bf16("the native MTP forward")`), and `speculation.rs` / `verify_check.rs` require
BF16 and print a hardcoded `"kv_dtype": "bf16"`. The MTP head keeps its own BF16
`mtp.attention.{k,v}` regions (`resident_mtp.rs:219`), so the gate looks relaxable, but that
needs the parent: relax the `ensure_bf16` to apply only to the target KV state it reads, then
let `speculation.rs` and `verify_check.rs` accept `kv == Bf16 || direct_active(..)` and report the
real dtype. Without this, MTP4 with FP8 KV cannot run even though the verify forward now admits it.
