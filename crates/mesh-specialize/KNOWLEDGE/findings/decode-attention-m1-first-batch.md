# BF16 M=1 decode attention host plan

## Default promotion 2026-10-16

Promoted with user approval: unset `MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL`
selects v2 for BF16 KV and silently falls back to v1 for FP8 KV. Explicit `v1`
restores the prior kernel; explicit `v2` still rejects FP8 KV. Geometry, replay,
and 16-byte input-alignment checks remain unchanged. Verify selection is unchanged.

Teacher-forced decode NLL was v1 2.611667 versus v2 2.603935, mean Δ −0.00773
nats/token, paired 95% CI [−0.02176, +0.00629] over 8 inputs at 512-32K.
Top-1 agreement on identical histories was 93.9-97.1%, not token identity.
The two 32K inputs overlap, and the interval includes zero. Recorded decode
speed changes were +2.4/+2.9/+10.2% at 512/8K/32K; these do not establish
full-request speedups. See the [decode quality evidence](../evidence/decode-attn-v2-quality-20261016/).
The dated qualification and original implementation notes below are historical.

Status, 2026-10-14: candidate integrated and qualified, but not promoted; the v1
default remains in place. See the qualification below. Earlier host-plan notes
retain their original scope.

## Qualification 2026-10-14

`MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL=v2` was qualified against v1 on Carrack
(RTX 5090), BF16 KV, MTP off, capacity 40960. Selection passed (OFF=v1, ON=v2).
Output diverged in all five cases despite identical prompt IDs: first divergence
at 512@28, 2048@21, 8192@64, 32767@28, and eager 8192@64. Therefore v2 changes
arithmetic and is not promoted; the flag remains opt-in with v1 default. Decode-path
quality measurement is required before considering a default.

Graph and eager synccheck reported zero errors. Graph racecheck with the
`attention_split` regex reported zero hazards. Eager racecheck was not run because
the 50 GiB MemAvailable preflight failed (UNQUALIFIED). Timing used seven AB/BA
pairs with 42 valid samples: decode ON/OFF ratios were 1.0237 (512), 1.0287
(8192), and 1.1023 (32767); full-request ratios were 0.977, 0.976, and 0.952,
with prefill parity. The complete gate was parity (exit 0): 512 PASS, 8192 parity,
32767 parity. The sample label was corrected from `mtp0` to `off`; raw data was
unchanged. Timing is not a claimable default gain. This remains the most promising
remaining decode lead. Receipts are in
[`evidence/decode-attn-v2-20261014/`](../evidence/decode-attn-v2-20261014/).

## Implementation and evidence boundary

`src/kernels/decode_attention_plan.rs` owns an independent
`MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL=v1|v2` selector. Absence selects v1.
Empty, whitespace, case variants, other values, and non-Unicode values fail.
`from_env()` uses `var_os` and caches either success or failure on first access.
It never reads `MESH_SPECIALIZE_VERIFY_ATTENTION_KERNEL`, the verification
schedule, or the verification split-cap override. Set controls before startup
and compare variants in fresh processes.

The immutable decode wrapper always calls `attention_v2_plan::Plan::new` with
rows=1. Its capacity, overflow, and replay upper-bound checks remain authoritative.
`ReplayInterval` has `past`, `capacity`, and `max_length`. Valid replay positions
are `past..max_length`, with length equal to position plus one. `active_splits`
rejects replay outside those bounds before enqueue. It does not read device memory.

v1 retains the existing 64-key `split_count(max_length)`, dimensions, workspace,
grids, and eager/device-position symbols. v2 freezes
`min(85, ceil(max_length/16))` slots. This respects the existing v2 entry's
documented minimum, even though its active partition count is
`min(ceil(length/32), slots)`. Do not shrink workspace to the active count.

Tests were added before implementation. They encode selector rejection and
cached-result behavior, unchanged v1 planning, both v2 symbols, prompt and length
boundaries 1/16/17/31/32/33/106/512/2048/8192/32768, capacity 40960, the maximum
capacity 262144, and overflow/out-of-capacity/replay rejection. They check stable
stride and the inactive-slot count at short lengths. They do not certify device
neutral writes or arithmetic. There is no new arithmetic oracle.

Local checks actually run:

- `rustfmt --edition 2024 --check` on both new Rust files: exit 0 after formatting
  corrections. The initial check reported formatting differences only.
- `lsp_diagnostics` on both Rust files: final results contain only `unlinked-file`
  hints. Registration is intentionally absent, so this is not a type-check pass.
- Nonblank/noncomment source counts: plan 120, tests 186.

Host tests, Cargo build/check/Clippy, and manual execution: NOT RUN, parent-owned.
GPU correctness, memcheck, synccheck, racecheck, model identity/quality,
long-window quality, and seven-pair timings: NOT RUN. GPU architecture, driver,
clocks, model recipe, and runtime resource measurements: not applicable to this
host-only delivery. Actual revision/toolchain identity: not captured; no Git or
GPU commands were used. The existing PLAN checkpoint names
`20315d79ba8bc74f1f7d35049638247335ff9e03`; that is documentary context, not a
verified identity for this new uncommitted work.

## Exact parent integration contract

1. Register `pub(crate) mod decode_attention_plan;` beside `attention_v2_plan`
   in `src/kernels.rs`, without a Linux-only gate. Its tests are already attached
   by the private module's `#[cfg(test)]` declaration. Run focused host tests via
   the repository's serial Just/Cargo lane, filtering `decode_attention_plan`.
   Compile/check/Clippy after registration; unused integration APIs are expected
   until the parent connects consumers. Do not silence those warnings.
2. During BF16 split-attention setup, call `from_env()?` once and retain the
   selected `Kernel`. Report `kernel.name()` independently of verify settings.
   Propagate invalid configuration before any KV append. This selector applies
   only where the existing BF16 split-decode path is already selected. Leave
   exact/other attention profiles, FP8 KV, prefill, and every M>1 verify path alone.
3. Build `Plan::new(kernel, ReplayInterval { past, capacity, max_length })` for
   M=1 only. For the existing capacity-wide stream/graph behavior, use
   `max_length=capacity`, preserving v1 allocation and replay semantics. For a
   narrower capture interval, freeze its largest initialized length and retain
   that plan for all replays. Reject capacity changes and call `active_splits`
   for the host-known replay position before position upload or KV mutation.
   A backwards reset outside the interval requires a new plan/capture.
4. Resolve and retain both `partial_kernel(Position::Eager)` and
   `partial_kernel(Position::Device)` at setup, never during enqueue. v1 names
   are `attention_split_decode_bf16` and
   `attention_split_decode_bf16_position`. v2 names are
   `attention_split_fine_bf16_v2` and
   `attention_split_fine_bf16_v2_position`. Existing device entries suffice;
   this deliverable adds no PTX or device source.
5. Allocate at least `plan.launch_plan().workspace_bytes` for decode. If sharing
   the persistent workspace with verify, allocate the maximum of this requirement
   and the unchanged verify requirement. Never replace the verify slots with the
   decode slots. At capacity 40960 both decode variants require 2,105,280 bytes,
   but shorter capacities can require more v2 slots than v1.
6. Partial launch uses grid `[4,slots,1]`, block `[192,1,1]`, dynamic shared 0,
   and scale `attention_v2_plan::SCALE=0.0625`. v2 uses 49,152 bytes static shared.
   Eager argument order is `q,k,v,partial` pointers, followed by seven u32 values
   `[1,24,4,256,past,capacity,slots]`, then the f32 scale. Device-position order is
   `q,k,v,partial,position` pointers, followed by six u32 values
   `[1,24,4,256,capacity,slots]`, then scale. Existing
   `graph_position::split_dimensions(args, plan.dimensions(), position)` implements
   exactly this order. Do not replace `past` in place in the seven-value vector.
7. Q is BF16 `[1,24,256]`; K/V are token-major BF16 `[capacity,4,256]`, initialized
   through `past+1`. For v2, Q/K/V must be 16-byte aligned; reject misalignment
   before enqueue because the device entry returns without writing on bad inputs.
   Inputs and scaled scores must be finite, buffers live and disjoint, and KV
   append/RoPE ordered earlier on the same stream. Position is a live aligned
   initialized device u32, updated earlier on that stream.
8. Workspace is FP32 `[1,24,slots,258]`. Each record holds maximum, denominator,
   and 256 unnormalized accumulators. All launched inactive slots must overwrite
   the complete record with `[-inf,0,0..]` every replay. Existing v1/v2 entries do
   this; parent GPU tests must poison prior records and exercise short/long replay
   transitions. Keep fixed slots in both partial and reducer arguments.
9. Reuse `attention_split_reduce_bf16`: arguments are `partial,bf16_out,fp32_out`
   pointers then u32 rows=1 and slots. Grid `[24,1,1]`, block `[256,1,1]`, dynamic
   shared 0. It skips denominator-zero records. Preserve the same workspace
   lifetime and stream ordering through reduction.

Before any admission, use existing independent `reference/attention_v2.rs`
`run` and `compare` gates for identical inputs. Do not duplicate device arithmetic
as an oracle. Parent must cover causal tails, long past, poisoned inactive slots,
eager/graph replay, MTP target single-row consumers, unchanged multi-row verify,
sanitizers, fixed40960 long quality, and seven-pair full-request timings. Historical
verify v2 qualification cannot qualify M=1 decode automatically.

STOP WHEN receipt: private code, tests, findings, and the ABI/workspace handoff are
complete. No registry, shared index, CUDA integration, Cargo/GPU/SSH execution,
Git mutation, or default change was performed.
