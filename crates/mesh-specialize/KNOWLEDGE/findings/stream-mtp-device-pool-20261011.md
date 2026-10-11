# MTP round: pooled device allocations and no per-op syncs (2026-10-11)

Status: Opt-in (`MESH_SPECIALIZE_DEVICE_POOL=on`), token-identical.

- Model: Qwen3.8-27B NVFP4 (`qwen3_8_27b_nvfp4.ninfer`), BF16 KV, native MTP4.
- GPU: RTX 5090 (Carrack GPU0, SM120a).
- Base commit: a957d4237 plus this change.

## Change

`Buffer::drop` called `cuMemFree_v2`, which synchronizes the device. The draft
and teacher modules allocate outputs and diagnostic scratch per op, so every
op paid a free-sync on top of its explicit `context.synchronize()`.

`driver_pool.rs` adds an exact-size free list on `Context` (1 GiB cap).
`Buffer::new` takes a parked pointer before calling `cuMemAlloc_v2`;
`Buffer::drop` parks it instead of freeing. `Context::drop` frees everything
parked before destroying the context.

With the pool on, the success-path syncs in resident norm, attention
prepare/core/gate, native MTP q4/q8 launches and the MTP activation drain
become `synchronize_unless_pooled()`. Error paths still synchronize.

Why this is safe: all of these modules launch on the legacy default stream
(`Function::launch` passes a null stream), so a recycled buffer is reused only
by later work on the same stream. The pool stays opt-in because graph replay
and explicit non-blocking streams do not order against the legacy stream; a
default needs an audit of those paths.

## Measurement

`ORDER="on=MESH_SPECIALIZE_DEVICE_POOL=on off= on2=... off2=" OUT=256 bash spec.sh`,
MTP4, 256 output tokens, alternated order.

| Prompt | off (tok/s) | on (tok/s) | Change |
| --- | --- | --- | --- |
| pg19-512 | 115.67 / 115.99 | 119.99 / 119.89 | +3.6% |
| story-128 | 90.21 / 89.97 | 93.35 / 93.23 | +3.5% |

Pool alone (syncs kept): +2.2–2.4% (`pool-ab-20261011`).

Acceptance unchanged (0.5455, 0.3647), `verify_argmax_chain_equal` true,
token md5 b6696b46 (pg19-512) and 2ccc9624 (story-128) on every run.

Evidence: `KNOWLEDGE/evidence/device-pool-20261011/`.

## Rule

The remaining MTP gap (~120 vs 196.9 tok/s) is not allocation cost. It is
verify-forward launch count (~940 per round) and the draft/teacher op chain.
