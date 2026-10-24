# GDN verify v2, 2026-10-24

Opt-in `MESH_SPECIALIZE_GDN_VERIFY_V2=on` (class EXACT). Unset or `off` leaves every
launch, argument, kernel name, grid and ordering unchanged; other values fail startup.
Read once (OnceLock). GPU NOT RUN: no GPU in this lane; only compile, clippy and host
unit tests were run.

## Where the 0.87 vs 0.62 ms/round gap comes from

Evidence: `evidence/stage3-20261024/round-attribution.md` and `round-8k-raw.txt`.
NInfer per round: `recurrent_record_kernel` 0.332 ms (48), `recurrent_fold_kernel` 0.164
(1.0), `gdn_projected_conv_kernel` 0.119 (48). Ours 0.873 (8K), of which the record kernel
is 0.381 and the fold 0.170 at 0.8 per round.

The per-layer record and fold kernels are within 0.05 ms of NInfer's, so they are not the
gap. The remainder, about 0.32 ms, is our separate conv path. For a Fused verify layer,
`layers.rs::gdn` enqueues (all inside the verify graph):

1. `save_pre` history copy (`gdn_record.rs:338-358`, 61440 B x 3 rows)
2. `record_layer` copies of `k`, `decay`, raw QKV (`gdn_record.rs:430-434`)
3. `causal_conv4_bf16_ninfer_silu` (`layers.rs:173-181`; one 256-thread thread per
   element, three global tap re-reads, plus two FP32 diagnostic stores per element)
4. a history copy back (`layers.rs:182`)
5. `gdn_recurrent_ninfer_record`

NInfer's `gdn_projected_conv_parallel_kernel` (input_conv/kernels/projected_conv_parallel.cuh:15-107)
produces the conv output and history in one launch, and NInfer's record kernel
(replay/record_io.cuh:97-132) stores the key, value and gate records itself, so it has no
copies. Our five copies per layer are 240 extra graph memcpy nodes per round that have no
NInfer counterpart; the copies and the diagnostic FP32 stores in the legacy conv are the
single largest part of the gap. The copies are not kernels, so the attribution table
(kernel busy only) does not list them; their cost shows in the launch gap and in the
conv/elementwise rows. I could not measure them separately here.

## Design

Two Rust NVPTX entries replace seven launches per GDN layer when the layer would take the
Fused path and has 2..=5 rows:

| Entry | Launch | Replaces |
| --- | --- | --- |
| `gdn_verify_conv_v2` | `[channels/64]` x 64 | pre-history copy, raw-QKV copy, `causal_conv4_bf16_ninfer_silu`, history copy back |
| `gdn_recurrent_ninfer_record_v2` | `[48,1,8]` x `[32,4]` (same as old) | `k` copy, `decay` copy, `gdn_recurrent_ninfer_record` |

The conv entry keeps the old arithmetic (tap-ordered `mul.rn`/`add.rn`, BF16 rounding,
NInfer SiLU) and drops only the FP32 diagnostics. It owns one channel per thread; all
reads of that channel's history precede its writes, so in-place history rebuild is safe.
The record entry is `gdn_recurrent_ninfer_record` plus a `k` store by the first value head
of each key group and a lane-0 `decay` store. Its state, out, unrounded, pre-state and
delta are bit-identical to the old kernel because the arithmetic path is shared code.
The fold (`gdn_fold_batched_fma`) is unchanged and consumes the same records.

Admission (`gdn_verify_v2::admits`): rows 2..=5, channels multiple of 64, width 128,
Fused mode, no recovery capture, `MESH_SPECIALIZE_DECODE_SILU=ninfer` (default, checked at
startup). One-row forwards keep the legacy path because they may run the fused projection
conv. Grids are fixed per graph shape and nothing syncs or allocates.

## Expected effect and limits

Removes 5 copy nodes and 1 launch per GDN layer (240 nodes and 48 launches per round)
and the diagnostic stores. Expected saving is a fraction of the 0.26 ms (8K) / 0.13 ms
(32K) gap; unmeasured. The fold launch (0.8/round) is not changed. Recovery capture
(`recovery_capture`) keeps the legacy path, so capture runs are unaffected but also
unqualified for v2.

## Operator check

`xtask specialize gdn-verify-v2-check --ptx PATH --device 0 --output NEW_FILE` runs rows
1..5 with random BF16/FP32 inputs and random state, comparing new against the existing
kernels (and host copies for the pure-copy outputs): conv output, rebuilt history,
pre-history, raw QKV record, state, out, unrounded, pre_state, delta, `k` and `decay`
records. Every region has a 64-byte poisoned trailing guard. It reports max abs diff, bit
mismatch counts, finiteness, guards and CUDA local/register/shared bytes per new kernel.
Host unit tests cover the selector, admission and the history mapping.

## NInfer references (design only, no code copied)

- `ops/linear_attention/gated_delta_net/replay/record_io.cuh:97-132` record stores
- `replay/rtx5090/record.cu:11-40` record launch
- `input_conv/kernels/projected_conv_parallel.cuh:15-107` fused conv/history
- `replay/rtx5090/fold.cu:19-42` fold launch
